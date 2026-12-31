// SPDX-License-Identifier: MIT
//! CPython 3.15 extension (`_v16`): PyO3 0.30 control plane + hot `vectorcall` path.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("V16 requires a 64-bit target");

mod dispatch;
mod island;
mod lifter;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use v16_ir::PRIM_OP_NAMES;

type ResumeSlotInput<'py> = (u8, i64, i64, i64, Option<Bound<'py, PyAny>>);

#[pyfunction]
fn _test_resume_frame<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    pc_codeunits: u32,
    locals: Vec<ResumeSlotInput<'py>>,
    stack: Vec<ResumeSlotInput<'py>>,
) -> PyResult<Bound<'py, PyAny>> {
    let code = func.getattr("__code__")?;
    let convert = |items: &[ResumeSlotInput<'py>]| {
        items
            .iter()
            .map(|(tag, a, b, c, obj)| island::DeoptSlot {
                tag: *tag,
                a: if *tag == island::DEOPT_BORROWED_OBJ {
                    obj.as_ref().map_or(0, |o| o.as_ptr() as u64)
                } else {
                    *a as u64
                },
                b: *b as u64,
                c: *c as u64,
            })
            .collect::<Vec<_>>()
    };
    let local_slots = convert(&locals);
    let stack_slots = convert(&stack);
    // SAFETY: `func` and `code` are live `Bound` objects and `locals`/`stack` keep every
    // `DEOPT_BORROWED_OBJ` referent alive across this synchronous call; `v16_resume_frame`
    // validates bytecode boundaries, stack shape, and initialized locals before resuming.
    unsafe { island::resume_frame(py, &func, &code, pc_codeunits, &local_slots, &stack_slots) }
}

#[pyfunction]
fn _test_set_verifier_oom_nth(nth: u32) {
    island::set_verifier_oom_nth(nth);
}

#[pyfunction]
fn _test_last_verifier_bytes() -> usize {
    island::last_verifier_bytes()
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
    island::abi_layout().to_pydict(py)
}

#[pyfunction]
#[pyo3(signature = (enabled=true))]
fn enable_crash_diagnostics(enabled: bool) {
    let _ = enabled;
}

#[pyfunction]
fn trigger_ffi_panic(py: Python<'_>) -> PyResult<()> {
    let rc: i32 = ffi_guard!(-1, panic!("intentional ffi_guard panic test"));
    if rc != 0 {
        return Err(PyErr::fetch(py));
    }
    Err(PyRuntimeError::new_err("ffi_guard did not catch panic"))
}

macro_rules! register_pyfns {
    ($m:expr; $($f:path),* $(,)?) => {
        $($m.add_function(wrap_pyfunction!($f, $m)?)?;)*
    };
}

#[pymodule(gil_used = false)]
fn _v16(m: &Bound<'_, PyModule>) -> PyResult<()> {
    island::init();
    dispatch::init();
    register_pyfns!(
        m;
        dispatch::enable, dispatch::disable, dispatch::is_enabled, dispatch::_enter_disabled,
        dispatch::_exit_disabled, dispatch::_begin_verify, dispatch::_end_verify,
        dispatch::compile, dispatch::call, dispatch::inspect, dispatch::compile_dry_run,
        dispatch::dry_run, _prim_schema, abi_layout, dispatch::stats,
        dispatch::compiled_units, dispatch::top_bailouts, dispatch::memory_report,
        dispatch::set_compile_fuel, dispatch::set_max_code_bytes, dispatch::set_allocator_mode,
        dispatch::set_deopt_every,
        enable_crash_diagnostics, trigger_ffi_panic, _test_resume_frame,
        _test_set_verifier_oom_nth, _test_last_verifier_bytes,
    );
    m.add("DEOPT_NULL", island::DEOPT_NULL)?;
    m.add("DEOPT_I64", island::DEOPT_I64)?;
    m.add("DEOPT_F64", island::DEOPT_F64)?;
    m.add("DEOPT_BOOL", island::DEOPT_BOOL)?;
    m.add("DEOPT_BORROWED_OBJ", island::DEOPT_BORROWED_OBJ)?;
    m.add("DEOPT_RANGE_ITER", island::DEOPT_RANGE_ITER)?;
    m.add("_abi_layout", m.getattr("abi_layout")?)?;
    Ok(())
}
