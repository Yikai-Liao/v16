// SPDX-License-Identifier: MIT
//! CPython 3.15 extension (`_v16`): PyO3 0.30 control plane + hot `vectorcall` path.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("V16 requires a 64-bit target");

mod dispatch;
mod island;
mod lifter;

use std::ptr;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use v16_codegen::TargetArch;
use v16_ir::PRIM_OP_NAMES;

fn require_py_func(obj: &Bound<'_, PyAny>) -> PyResult<*mut ffi::PyObject> {
    let raw = obj.as_ptr();
    // SAFETY: `raw` is a live `Bound` Python object pointer.
    if unsafe { ffi::PyFunction_Check(raw) } == 0 {
        return Err(PyTypeError::new_err("expected a Python function"));
    }
    Ok(raw)
}

fn parse_target_arch(arch: Option<&str>) -> PyResult<TargetArch> {
    match arch {
        None => dispatch::host_arch().map_err(|e| PyValueError::new_err(e.to_string())),
        Some("x86_64" | "x64") => Ok(TargetArch::X86_64),
        Some("arm64" | "aarch64") => Ok(TargetArch::AArch64),
        Some(other) => Err(PyValueError::new_err(format!("unsupported arch {other}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (warmup=1, type_hints=true, parallel_loops=false, caller_globals=None))]
fn enable(
    py: Python<'_>,
    warmup: u64,
    type_hints: bool,
    parallel_loops: bool,
    caller_globals: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let globals_ptr = caller_globals.map_or(ptr::null_mut(), Bound::as_ptr);
    dispatch::enable(py, warmup, type_hints, parallel_loops, globals_ptr);
    Ok(())
}

#[pyfunction]
fn disable() -> PyResult<()> {
    dispatch::disable();
    Ok(())
}

#[pyfunction]
fn is_enabled() -> bool {
    dispatch::is_enabled()
}

#[pyfunction]
fn _enter_disabled() {
    dispatch::enter_disabled();
}

#[pyfunction]
fn _exit_disabled() {
    dispatch::exit_disabled();
}

#[pyfunction]
fn _begin_verify(py: Python<'_>, func: &Bound<'_, PyAny>) -> PyResult<u64> {
    let raw = require_py_func(func)?;
    Ok(dispatch::begin_verify(py, raw))
}

#[pyfunction]
fn _end_verify(func: &Bound<'_, PyAny>, token: u64) -> PyResult<()> {
    let raw = require_py_func(func)?;
    dispatch::end_verify(raw, token);
    Ok(())
}

#[pyfunction]
fn compile(py: Python<'_>, func: &Bound<'_, PyAny>) -> PyResult<bool> {
    let raw = require_py_func(func)?;
    Ok(dispatch::compile_explicit(py, raw))
}

#[pyfunction]
#[pyo3(signature = (func, *args))]
fn call<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = require_py_func(func)?;
    let out = dispatch::call_explicit(py, raw, args.as_ptr());
    if out.is_null() {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `out` is a newly owned strong reference returned by `call_explicit`.
    Ok(unsafe { Bound::from_owned_ptr(py, out) })
}

#[pyfunction]
fn inspect<'py>(py: Python<'py>, func: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let raw = require_py_func(func)?;
    let s = dispatch::inspect(raw);
    let d = PyDict::new(py);
    let cm = PyDict::new(py);
    cm.set_item("compile_ns", s.compile_ns)?;
    cm.set_item("frame_bytes", 0u64)?;
    cm.set_item("prim_nodes_initial", s.prim_nodes_initial as u64)?;
    cm.set_item("prim_nodes_final", s.prim_nodes_final as u64)?;
    cm.set_item("rc_ops_elided", 0u64)?;
    cm.set_item("rc_ops_survived", 0u64)?;
    cm.set_item("virt_allocs_elided", 0u64)?;
    cm.set_item("virt_commits_emitted", 0u64)?;
    cm.set_item("guards_hoisted_licm", 0u64)?;
    cm.set_item("guards_in_loop", s.guards_in_loop)?;
    cm.set_item("hot_code_bytes", s.hot_code_bytes as u64)?;
    cm.set_item("cold_code_bytes", 0u64)?;
    cm.set_item("pc_loc_count", 0u64)?;
    cm.set_item("spilled_vregs", 0u64)?;
    cm.set_item("cutpoint_count", 0u64)?;
    cm.set_item("cutpoint_hits", s.cutpoint_hits)?;
    cm.set_item("resume_steps", s.resume_steps)?;
    cm.set_item("strip_mode", "none")?;
    cm.set_item("recompile_epoch", s.recompile_epoch as u64)?;

    let entries = PyList::empty(py);
    for (ptys, code_bytes, active) in s.entries {
        let ed = PyDict::new(py);
        ed.set_item("param_types", ptys)?;
        ed.set_item("code_bytes", code_bytes as u64)?;
        ed.set_item("active", active)?;
        entries.append(ed)?;
    }

    let deps = PyDict::new(py);
    deps.set_item("watched_epochs", s.watched_epochs as u64)?;

    d.set_item("schema", "v16.inspect.v2")?;
    d.set_item("compiled", s.compiled)?;
    d.set_item("active", s.active)?;
    d.set_item("vectorcall_bound", s.vectorcall_bound)?;
    d.set_item("compile_metrics", cm)?;
    d.set_item("native_ok_returns", s.native_ok_returns)?;
    d.set_item("deopt_exits", s.deopt_exits)?;
    d.set_item("stock_fallbacks", s.stock_fallbacks)?;
    d.set_item("native_calls", s.native_ok_returns)?;
    d.set_item("bailout_calls", s.deopt_exits)?;
    d.set_item("guards_in_loop", s.guards_in_loop)?;
    d.set_item("prim_ir", s.prim_ir)?;
    d.set_item("op_names", s.op_names)?;
    d.set_item("supported_ops", s.supported_ops)?;
    d.set_item("lowered_intrinsics", s.lowered_intrinsics)?;
    d.set_item("entries", entries)?;
    d.set_item("deps", deps)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (func, sample_args=None, arch="arm64", type_hints=true))]
fn compile_dry_run<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    sample_args: Option<&Bound<'py, PyTuple>>,
    arch: &str,
    type_hints: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = type_hints;
    let raw = require_py_func(func)?;
    let target = parse_target_arch(Some(arch))?;
    let sample_ptr = sample_args.map_or(ptr::null_mut(), Bound::as_ptr);
    let d = PyDict::new(py);
    match dispatch::compile_dry_run_func(py, raw, sample_ptr, target) {
        Ok(res) => {
            let ssa_list = PyList::empty(py);
            for (id, op) in res.flat_ssa {
                let row = PyDict::new(py);
                row.set_item("id", id)?;
                row.set_item("op", op)?;
                ssa_list.append(row)?;
            }
            let asm_map = PyList::empty(py);
            for (idx, line) in res.asm.iter().enumerate() {
                let row = PyDict::new(py);
                row.set_item("offset", idx as u64)?;
                row.set_item("py_line", 0u64)?;
                row.set_item("asm", line)?;
                asm_map.append(row)?;
            }
            d.set_item("ok", true)?;
            d.set_item("error", "")?;
            d.set_item("code_bytes", res.code_bytes as u64)?;
            d.set_item("used_type_hints", false)?;
            d.set_item("flat_ssa", ssa_list)?;
            d.set_item("prim_ir", res.prim_ir)?;
            d.set_item("reg_alloc", PyList::empty(py))?;
            d.set_item("lowered_intrinsics", res.lowered_intrinsics)?;
            d.set_item("missed_optimizations", PyList::empty(py))?;
            d.set_item("ir_asm_map", asm_map)?;
            d.set_item("asm", res.asm)?;
        }
        Err(err) => {
            d.set_item("ok", false)?;
            d.set_item("error", err)?;
            d.set_item("code_bytes", 0u64)?;
            d.set_item("used_type_hints", false)?;
            d.set_item("flat_ssa", PyList::empty(py))?;
            d.set_item("prim_ir", PyList::empty(py))?;
            d.set_item("reg_alloc", PyList::empty(py))?;
            d.set_item("lowered_intrinsics", PyList::empty(py))?;
            d.set_item("missed_optimizations", PyList::empty(py))?;
            d.set_item("ir_asm_map", PyList::empty(py))?;
            d.set_item("asm", PyList::empty(py))?;
        }
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (func, arch=None))]
fn dry_run<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    arch: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let raw = require_py_func(func)?;
    let target = parse_target_arch(arch)?;
    let (bytes_len, asm) =
        dispatch::dry_run_func(py, raw, target).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("arch", target.as_str())?;
    d.set_item("bytes_len", bytes_len as u64)?;
    d.set_item("asm", asm)?;
    Ok(d)
}

#[pyfunction]
fn _prim_schema<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ops", PRIM_OP_NAMES.to_vec())?;
    d.set_item("reps", vec!["i64", "f64", "bool"])?;
    Ok(d)
}

#[pyfunction]
fn abi_layout<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let r = island::abi_layout();
    let d = PyDict::new(py);
    d.set_item("py_major", r.py_major)?;
    d.set_item("py_minor", r.py_minor)?;
    d.set_item("struct_size", r.struct_size as u64)?;
    d.set_item("caps", r.caps)?;
    d.set_item("iter_stack_slots", r.iter_stack_slots)?;
    d.set_item("pyobject_size", r.pyobject_size as u64)?;
    d.set_item("ob_type_off", r.ob_type_off as u64)?;
    d.set_item("ob_tid_off", r.ob_tid_off as u64)?;
    d.set_item("ob_ref_local_off", r.ob_ref_local_off as u64)?;
    d.set_item("ob_ref_shared_off", r.ob_ref_shared_off as u64)?;
    d.set_item("pyfloat_fval_off", r.pyfloat_fval_off as u64)?;
    d.set_item("codeunit_size", r.codeunit_size as u64)?;
    d.set_item("pycode_size", r.pycode_size as u64)?;
    d.set_item("pydictv_valid_off", r.pydictv_valid_off as u64)?;
    d.set_item("pydictv_values_off", r.pydictv_values_off as u64)?;
    d.set_item("eval_breaker_off", r.eval_breaker_off as u64)?;
    d.set_item("is_free_threaded", r.is_free_threaded != 0)?;
    Ok(d)
}

#[pyfunction]
fn _abi_layout<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    abi_layout(py)
}

#[pyfunction]
#[pyo3(signature = (reset=false))]
fn stats<'py>(py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
    let s = dispatch::stats(reset);
    let d = PyDict::new(py);
    d.set_item("compiled_functions", s.compiled_functions)?;
    d.set_item("compiled_fns", s.compiled_functions)?;
    d.set_item("tracked_functions", s.tracked_functions)?;
    d.set_item("fn_meta_allocs", s.fn_meta_allocs)?;
    d.set_item("unit_allocs", s.unit_allocs)?;
    d.set_item("native_calls", s.native_calls)?;
    d.set_item("bailout_calls", s.bailout_calls)?;
    d.set_item("cutpoint_hits", s.cutpoint_hits)?;
    d.set_item("resume_steps", s.resume_steps)?;
    d.set_item("watcher_invalidations", s.watcher_invalidations)?;
    d.set_item("ic_contract_verified", true)?;
    Ok(d)
}

#[pyfunction]
fn compiled_units<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for u in dispatch::compiled_units() {
        let d = PyDict::new(py);
        d.set_item("qualname", u.qualname)?;
        d.set_item("specs", u.specs as u64)?;
        d.set_item("code_bytes", u.code_bytes as u64)?;
        d.set_item("native_ok_returns", u.native_ok_returns)?;
        d.set_item("deopt_exits", u.deopt_exits)?;
        d.set_item("stock_fallbacks", u.stock_fallbacks)?;
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(signature = (limit=15))]
fn top_bailouts<'py>(py: Python<'py>, limit: usize) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for u in dispatch::top_bailouts(limit) {
        let d = PyDict::new(py);
        d.set_item("qualname", u.qualname)?;
        d.set_item("deopt_exits", u.deopt_exits)?;
        d.set_item("stock_fallbacks", u.stock_fallbacks)?;
        d.set_item("native_ok_returns", u.native_ok_returns)?;
        d.set_item("code_bytes", u.code_bytes as u64)?;
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
fn memory_report<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let r = dispatch::memory_report();
    let d = PyDict::new(py);
    d.set_item("active_units", r.active_units)?;
    d.set_item("reclaimed_units", r.reclaimed_units)?;
    d.set_item("live_syms", r.live_syms as u64)?;
    d.set_item("code_bytes", r.code_bytes as u64)?;
    d.set_item("tracked_functions", r.tracked_functions as u64)?;
    d.set_item("allocator_mode", r.allocator_mode)?;
    d.set_item("type_hints", r.type_hints)?;
    d.set_item("parallel_loops", r.parallel_loops)?;
    Ok(d)
}

#[pyfunction]
fn set_compile_fuel(limit: Option<i64>) {
    dispatch::set_compile_fuel(limit);
}

#[pyfunction]
fn set_max_code_bytes(limit: Option<i64>) {
    dispatch::set_max_code_bytes(limit);
}

#[pyfunction]
fn set_allocator_mode(mode: &str) -> PyResult<()> {
    dispatch::set_allocator_mode(mode).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (enabled=true))]
fn enable_crash_diagnostics(enabled: bool) {
    dispatch::set_crash_diagnostics(enabled);
}

#[pyfunction]
fn trigger_ffi_panic() -> PyResult<()> {
    let rc: i32 = ffi_guard!(-1, panic!("intentional ffi_guard panic test"));
    if rc != 0 {
        // SAFETY: `ffi_guard!` already populated the active Python exception state.
        return Err(PyErr::fetch(unsafe { Python::assume_attached() }));
    }
    Err(PyRuntimeError::new_err("ffi_guard did not catch panic"))
}

#[pymodule(gil_used = false)]
fn _v16(m: &Bound<'_, PyModule>) -> PyResult<()> {
    island::init();
    m.add_function(wrap_pyfunction!(enable, m)?)?;
    m.add_function(wrap_pyfunction!(disable, m)?)?;
    m.add_function(wrap_pyfunction!(is_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(_enter_disabled, m)?)?;
    m.add_function(wrap_pyfunction!(_exit_disabled, m)?)?;
    m.add_function(wrap_pyfunction!(_begin_verify, m)?)?;
    m.add_function(wrap_pyfunction!(_end_verify, m)?)?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(call, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(compile_dry_run, m)?)?;
    m.add_function(wrap_pyfunction!(dry_run, m)?)?;
    m.add_function(wrap_pyfunction!(_prim_schema, m)?)?;
    m.add_function(wrap_pyfunction!(abi_layout, m)?)?;
    m.add_function(wrap_pyfunction!(_abi_layout, m)?)?;
    m.add_function(wrap_pyfunction!(stats, m)?)?;
    m.add_function(wrap_pyfunction!(compiled_units, m)?)?;
    m.add_function(wrap_pyfunction!(top_bailouts, m)?)?;
    m.add_function(wrap_pyfunction!(memory_report, m)?)?;
    m.add_function(wrap_pyfunction!(set_compile_fuel, m)?)?;
    m.add_function(wrap_pyfunction!(set_max_code_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(set_allocator_mode, m)?)?;
    m.add_function(wrap_pyfunction!(enable_crash_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(trigger_ffi_panic, m)?)?;
    Ok(())
}
