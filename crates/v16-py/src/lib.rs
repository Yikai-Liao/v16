// SPDX-License-Identifier: MIT
//! Slice-1B CPython 3.15 extension (`_v16_rs`): PyO3 0.30 control plane + hot `vectorcall` path.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("V16 requires a 64-bit target");

mod dispatch;
mod island;
mod lifter;

use std::ptr;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use v16_codegen::TargetArch;

fn require_py_func(obj: &Bound<'_, PyAny>) -> PyResult<*mut ffi::PyObject> {
    let raw = obj.as_ptr();
    // SAFETY: `raw` is a live `Bound` Python object pointer.
    if unsafe { ffi::PyFunction_Check(raw) } == 0 {
        return Err(PyTypeError::new_err("expected a Python function"));
    }
    Ok(raw)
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
    let _ = (type_hints, parallel_loops);
    let globals_ptr = caller_globals.map_or(ptr::null_mut(), |g| g.as_ptr());
    dispatch::enable(py, warmup, globals_ptr);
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
    d.set_item("compiled", s.compiled)?;
    d.set_item("native_ok_returns", s.native_ok_returns)?;
    d.set_item("deopt_exits", s.deopt_exits)?;
    d.set_item("stock_fallbacks", s.stock_fallbacks)?;
    d.set_item("guards_in_loop", s.guards_in_loop)?;
    d.set_item("prim_ir", s.prim_ir)?;
    d.set_item("op_names", s.op_names)?;
    d.set_item("supported_ops", s.supported_ops)?;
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
    let target = match arch {
        None => dispatch::host_arch().map_err(|e| PyValueError::new_err(e.to_string()))?,
        Some("x86_64" | "x64") => TargetArch::X86_64,
        Some("arm64" | "aarch64") => TargetArch::AArch64,
        Some(other) => return Err(PyValueError::new_err(format!("unsupported arch {other}"))),
    };
    let (bytes_len, asm) = dispatch::dry_run_func(py, raw, target)
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("arch", target.as_str())?;
    d.set_item("bytes_len", bytes_len as u64)?;
    d.set_item("asm", asm)?;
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
#[pyo3(signature = (reset=false))]
fn stats<'py>(py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
    let s = dispatch::stats(reset);
    let d = PyDict::new(py);
    d.set_item("compiled_functions", s.compiled_functions)?;
    d.set_item("native_calls", s.native_calls)?;
    d.set_item("bailout_calls", s.bailout_calls)?;
    d.set_item("watcher_invalidations", s.watcher_invalidations)?;
    Ok(d)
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
fn _v16_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    island::init();
    m.add_function(wrap_pyfunction!(enable, m)?)?;
    m.add_function(wrap_pyfunction!(disable, m)?)?;
    m.add_function(wrap_pyfunction!(is_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(call, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(dry_run, m)?)?;
    m.add_function(wrap_pyfunction!(abi_layout, m)?)?;
    m.add_function(wrap_pyfunction!(stats, m)?)?;
    m.add_function(wrap_pyfunction!(trigger_ffi_panic, m)?)?;
    Ok(())
}
