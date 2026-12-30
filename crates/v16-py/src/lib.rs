// SPDX-License-Identifier: MIT
//! Slice-0 CPython 3.15 extension (`_v16_rs`) bridging `v16-ir`, `v16-codegen`, and `v16-codepool`.

use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use pyo3_ffi as ffi;
use stria::FlatMap;
use v16_codegen::{JitRuntime, LibmTable, STATUS_OK, TargetArch, compile_graph};
use v16_codepool::{CodePool, CodeUnit};
use v16_ir::{PRIM_OP_NAMES, PrimGraph, PrimOp, PyFieldVal, Terminator, ToPyDictFields, verify_graph};
use v16_macros::ToPyDict;

#[repr(C)]
#[derive(Default)]
struct V16AbiLayout {
    pyobject_size: usize, ob_type_off: usize, ob_tid_off: usize, ob_ref_local_off: usize,
    ob_ref_shared_off: usize, pyfloat_fval_off: usize, codeunit_size: usize, pycode_size: usize,
    pydictv_valid_off: usize, pydictv_values_off: usize, eval_breaker_off: usize, is_free_threaded: u32,
}

unsafe extern "C" {
    fn v16_init_island_state() -> c_int;
    fn v16_base_opcode(op: u8) -> u8;
    fn v16_inline_cache_units(op: u8) -> u8;
    fn v16_code_units(code: *mut ffi::PyObject, out_len: *mut usize) -> *const u16;
    fn v16_get_abi_layout(out: *mut V16AbiLayout);
    fn v16_module_set_nogil(mod_obj: *mut ffi::PyObject) -> c_int;
    fn v16_unbox_i64_exact(obj: *mut ffi::PyObject, out: *mut i64) -> c_int;
}

thread_local! { static V16_LOCK_DEPTH: Cell<usize> = const { Cell::new(0) }; }
struct V16Mutex<T>(Mutex<T>);
struct V16Guard<'a, T>(MutexGuard<'a, T>);
impl<T> V16Mutex<T> {
    fn new(v: T) -> Self { Self(Mutex::new(v)) }
    fn lock(&self) -> V16Guard<'_, T> {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        V16_LOCK_DEPTH.with(|d| d.set(d.get() + 1));
        V16Guard(g)
    }
}
impl<T> Deref for V16Guard<'_, T> { type Target = T; fn deref(&self) -> &T { &self.0 } }
impl<T> DerefMut for V16Guard<'_, T> { fn deref_mut(&mut self) -> &mut T { &mut self.0 } }
impl<T> Drop for V16Guard<'_, T> { fn drop(&mut self) { V16_LOCK_DEPTH.with(|d| d.set(d.get() - 1)); } }

#[inline]
fn assert_unlocked() {
    debug_assert_eq!(V16_LOCK_DEPTH.with(Cell::get), 0, "CPython C-API called while holding V16Mutex");
}

struct OwnedPy(*mut ffi::PyObject);
impl Drop for OwnedPy {
    fn drop(&mut self) {
        if !self.0.is_null() {
            assert_unlocked();
            // SAFETY: `OwnedPy` exclusively owns one strong reference and drops outside locks.
            unsafe { ffi::Py_DECREF(self.0) };
        }
    }
}

enum PyErrKind { Runtime, Type, Value }

macro_rules! ffi_guard {
    ($fallback:expr, $body:expr) => {
        match catch_unwind(AssertUnwindSafe(|| $body)) {
            Ok(v) => v,
            Err(payload) => {
                let msg = payload.downcast_ref::<&str>().copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("Rust panic across FFI boundary");
                set_py_err(PyErrKind::Runtime, msg);
                $fallback
            }
        }
    };
}

fn set_py_err(kind: PyErrKind, msg: &str) {
    assert_unlocked();
    let cmsg = CString::new(msg).unwrap_or_else(|_| CString::new("Rust error").expect("static"));
    // SAFETY: Invoked outside any `V16Mutex` with active CPython thread state.
    unsafe {
        let exc = match kind {
            PyErrKind::Runtime => ffi::PyExc_RuntimeError,
            PyErrKind::Type => ffi::PyExc_TypeError,
            PyErrKind::Value => ffi::PyExc_ValueError,
        };
        ffi::PyErr_SetString(exc, cmsg.as_ptr());
    }
}

fn py_err(kind: PyErrKind, msg: &str) -> *mut ffi::PyObject {
    set_py_err(kind, msg);
    ptr::null_mut()
}

fn py_str_list<'a>(items: impl ExactSizeIterator<Item = &'a str>) -> *mut ffi::PyObject {
    // SAFETY: Caller verified `assert_unlocked()` and holds active Python thread state.
    unsafe {
        let list = ffi::PyList_New(items.len() as isize);
        if list.is_null() { return ptr::null_mut(); }
        for (i, s) in items.enumerate() {
            let obj = ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as isize);
            if obj.is_null() { ffi::Py_DECREF(list); return ptr::null_mut(); }
            ffi::PyList_SetItem(list, i as isize, obj);
        }
        list
    }
}

fn py_val_to_obj(val: PyFieldVal) -> *mut ffi::PyObject {
    assert_unlocked();
    // SAFETY: Invoked outside locks with active Python thread state.
    unsafe {
        match val {
            PyFieldVal::Int(v) => ffi::PyLong_FromLongLong(v),
            PyFieldVal::UInt(v) => ffi::PyLong_FromUnsignedLongLong(v),
            PyFieldVal::Bool(v) => ffi::PyBool_FromLong(std::ffi::c_long::from(v)),
            PyFieldVal::Str(s) => ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as isize),
            PyFieldVal::String(s) => ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as isize),
            PyFieldVal::StrList(xs) => py_str_list(xs.into_iter()),
            PyFieldVal::StringList(xs) => py_str_list(xs.iter().map(String::as_str)),
        }
    }
}

fn to_py_dict<T: ToPyDictFields>(value: &T) -> *mut ffi::PyObject {
    assert_unlocked();
    // SAFETY: Caller holds Python thread state; `dict` starts with refcount 1.
    let dict = unsafe { ffi::PyDict_New() };
    if dict.is_null() { return ptr::null_mut(); }
    let mut failed = false;
    value.visit_py_fields(&mut |key, val| {
        if failed { return; }
        let obj = OwnedPy(py_val_to_obj(val));
        if obj.0.is_null() { failed = true; return; }
        let ckey = CString::new(key).expect("field name");
        // SAFETY: `dict` and `obj.0` are valid; `PyDict_SetItemString` borrows `obj.0`.
        if unsafe { ffi::PyDict_SetItemString(dict, ckey.as_ptr(), obj.0) } != 0 { failed = true; }
    });
    if failed { let _ = OwnedPy(dict); return ptr::null_mut(); }
    dict
}

#[derive(ToPyDict)]
struct InspectReport {
    compiled: bool, native_ok_returns: u64, deopt_exits: u64, stock_fallbacks: u64,
    prim_ir: Vec<String>, op_names: Vec<&'static str>, supported_ops: Vec<&'static str>,
}
#[derive(ToPyDict)]
struct DryRunReport { arch: &'static str, bytes_len: u64, asm: Vec<String> }
#[derive(ToPyDict)]
struct AbiReport {
    pyobject_size: u64, ob_type_off: u64, ob_tid_off: u64, ob_ref_local_off: u64,
    ob_ref_shared_off: u64, pyfloat_fval_off: u64, codeunit_size: u64, pycode_size: u64,
    pydictv_valid_off: u64, pydictv_values_off: u64, eval_breaker_off: u64, is_free_threaded: bool,
}

#[derive(Default)]
struct FnMeta {
    code_unit: Option<Arc<CodeUnit>>, param_count: u16, prim_ir: Vec<String>,
    op_names: Vec<&'static str>, native_ok_returns: u64, deopt_exits: u64, stock_fallbacks: u64,
}
struct EngineState { pool: CodePool, registry: V16Mutex<FlatMap<usize, FnMeta>> }
static STATE: OnceLock<EngineState> = OnceLock::new();
fn state() -> &'static EngineState {
    STATE.get_or_init(|| EngineState { pool: CodePool::new(), registry: V16Mutex::new(FlatMap::new()) })
}
fn host_arch() -> TargetArch {
    if cfg!(target_arch = "aarch64") { TargetArch::AArch64 } else { TargetArch::X86_64 }
}

fn unbox_i64_exact(obj: *mut ffi::PyObject, out: &mut i64) -> bool {
    // SAFETY: `obj` is live; `PyLong_CheckExact` strictly rejects `bool`.
    unsafe {
        if v16_unbox_i64_exact(obj, out) == 1 { return true; }
        if ffi::PyLong_CheckExact(obj) == 0 { return false; }
        let mut ovf = 0 as c_int;
        let val = ffi::PyLong_AsLongLongAndOverflow(obj, &mut ovf);
        if ovf != 0 { return false; }
        if val == -1 && !ffi::PyErr_Occurred().is_null() { ffi::PyErr_Clear(); return false; }
        *out = val;
        true
    }
}

fn py_attr_i64(obj: *mut ffi::PyObject, name: &CStr) -> Result<i64, String> {
    assert_unlocked();
    // SAFETY: Reads attribute into `OwnedPy` guard so it always decrefs outside locks.
    let attr = OwnedPy(unsafe { ffi::PyObject_GetAttrString(obj, name.as_ptr()) });
    if attr.0.is_null() { return Err(format!("missing attr {name:?}")); }
    let mut out = 0i64;
    if unbox_i64_exact(attr.0, &mut out) { Ok(out) } else { Err(format!("non-i64 attr {name:?}")) }
}

fn get_fn_code(func: *mut ffi::PyObject) -> Result<*mut ffi::PyObject, String> {
    assert_unlocked();
    // SAFETY: Checks `PyFunction_Check` before returning borrowed `__code__`.
    unsafe {
        if ffi::PyFunction_Check(func) == 0 { return Err("expected a Python function".into()); }
        let code = ffi::PyFunction_GetCode(func);
        if code.is_null() { Err("null __code__".into()) } else { Ok(code) }
    }
}

fn lift_code(code: *mut ffi::PyObject) -> Result<PrimGraph, String> {
    assert_unlocked();
    let (argc, kw, flags) = (py_attr_i64(code, c"co_argcount")?, py_attr_i64(code, c"co_kwonlyargcount")?, py_attr_i64(code, c"co_flags")?);
    if kw != 0 || !(0..=8).contains(&argc) || (flags & (0x04 | 0x08 | 0x20 | 0x80 | 0x200)) != 0 {
        return Err("unsupported signature or flags".into());
    }
    let param_count = argc as u16;
    let mut n_units = 0usize;
    // SAFETY: `code` is a live `PyCodeObject*`; `consts` is owned via `OwnedPy`.
    let (units, consts) = unsafe {
        let ptr = v16_code_units(code, &mut n_units);
        if ptr.is_null() { return Err("v16_code_units null".into()); }
        let c = OwnedPy(ffi::PyObject_GetAttrString(code, c"co_consts".as_ptr()));
        if c.0.is_null() || ffi::PyTuple_Check(c.0) == 0 { return Err("co_consts unavailable".into()); }
        (std::slice::from_raw_parts(ptr, n_units), c)
    };
    let (mut graph, mut stack, mut idx, mut ext) = (PrimGraph::new_i64(param_count), Vec::new(), 0usize, 0u32);
    let entry = graph.entry;
    while idx < units.len() {
        let w = units[idx];
        let raw_op = (w & 0xFF) as u8;
        // SAFETY: Pure opcode metadata table lookups with no side effects.
        let (op, cache) = unsafe { (v16_base_opcode(raw_op), v16_inline_cache_units(raw_op) as usize) };
        let arg = (ext << 8) | u32::from(w >> 8);
        ext = 0;
        idx += 1 + cache;
        match op {
            25 | 128 => {} // NOP | RESUME
            67 => ext = arg, // EXTENDED_ARG
            83 | 85 => { // LOAD_FAST | LOAD_FAST_BORROW
                if arg >= u32::from(param_count) { return Err("local outside params".into()); }
                stack.push(graph.push(entry, PrimOp::Param { index: arg as u16 }));
            }
            86 | 88 => { // LOAD_FAST(_BORROW)_LOAD_FAST(_BORROW)
                let (a, b) = ((arg >> 4) as u16, (arg & 0xF) as u16);
                if a >= param_count || b >= param_count { return Err("pair local outside params".into()); }
                stack.push(graph.push(entry, PrimOp::Param { index: a }));
                stack.push(graph.push(entry, PrimOp::Param { index: b }));
            }
            93 => stack.push(graph.push(entry, PrimOp::ConstI64 { value: i64::from(arg) })), // LOAD_SMALL_INT
            81 => { // LOAD_CONST
                let mut val = 0i64;
                // SAFETY: `consts.0` is a live `PyTupleObject` owned across this loop.
                let item = unsafe {
                    if (arg as isize) >= ffi::PyTuple_Size(consts.0) { return Err("const OOB".into()); }
                    ffi::PyTuple_GetItem(consts.0, arg as isize)
                };
                if !unbox_i64_exact(item, &mut val) { return Err("non-i64 constant".into()); }
                stack.push(graph.push(entry, PrimOp::ConstI64 { value: val }));
            }
            42 => { // BINARY_OP (+, -, *)
                let (rhs, lhs) = (stack.pop().ok_or("underflow")?, stack.pop().ok_or("underflow")?);
                let bin = match arg {
                    0 => PrimOp::AddI64Ovf { lhs, rhs },
                    10 => PrimOp::SubI64Ovf { lhs, rhs },
                    5 => PrimOp::MulI64Ovf { lhs, rhs },
                    _ => return Err(format!("unsupported BINARY_OP {arg}")),
                };
                stack.push(graph.push(entry, bin));
            }
            33 => { // RETURN_VALUE
                let val = stack.pop().ok_or("underflow")?;
                if !stack.is_empty() || idx != units.len() { return Err("non-linear return".into()); }
                graph.set_term(entry, Terminator::Return(val));
                return verify_graph(&graph).map(|()| graph).map_err(|e| format!("verify: {e:?}"));
            }
            _ => return Err(format!("unsupported opcode {op}")),
        }
    }
    Err("missing RETURN_VALUE".into())
}

fn compile_and_register(code: *mut ffi::PyObject) -> bool {
    if let Some(m) = state().registry.lock().get(&(code as usize)) { return m.code_unit.is_some(); }
    let meta = lift_code(code).and_then(|g| {
        let (prim_ir, op_names) = (g.format_ir(), g.op_names());
        let art = compile_graph(&g, host_arch()).map_err(|e| e.to_string())?;
        let unit = state().pool.allocate(art.code(), art.prologue_cfi().cloned(), None).map_err(|e| e.to_string())?;
        Ok(FnMeta { code_unit: Some(unit), param_count: g.param_types.len() as u16, prim_ir, op_names, ..FnMeta::default() })
    }).unwrap_or_default();
    let ok = meta.code_unit.is_some();
    // SAFETY: Pin `code` so its pointer address cannot be reused while indexed in `FlatMap`.
    unsafe { ffi::Py_INCREF(code) };
    state().registry.lock().insert(code as usize, meta);
    ok
}

fn fallback_call(key: usize, func: *mut ffi::PyObject, call_args: *mut ffi::PyObject, deopt: bool) -> *mut ffi::PyObject {
    assert_unlocked();
    if let Some(m) = state().registry.lock().get_mut(&key) {
        if deopt { m.deopt_exits += 1; } else { m.stock_fallbacks += 1; }
    }
    // SAFETY: `func` and `call_args` are live borrowed Python objects; lock is released.
    unsafe { ffi::PyObject_CallObject(func, call_args) }
}

extern "C" fn py_compile(_: *mut ffi::PyObject, arg: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), match get_fn_code(arg) {
        Ok(c) => py_val_to_obj(PyFieldVal::Bool(compile_and_register(c))),
        Err(e) => py_err(PyErrKind::Type, &e),
    })
}

extern "C" fn py_call(_: *mut ffi::PyObject, args: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        // SAFETY: `METH_VARARGS` guarantees `args` is a live tuple.
        let n = unsafe { ffi::PyTuple_Size(args) };
        if n < 1 { return py_err(PyErrKind::Type, "call(fn, *args) requires fn"); }
        // SAFETY: `n >= 1`; `PyTuple_GetSlice` returns a fresh owned tuple guarded by `OwnedPy`.
        let (func, call_args) = unsafe { (ffi::PyTuple_GetItem(args, 0), OwnedPy(ffi::PyTuple_GetSlice(args, 1, n))) };
        if call_args.0.is_null() { return ptr::null_mut(); }
        let code = match get_fn_code(func) { Ok(c) => c, Err(e) => return py_err(PyErrKind::Type, &e) };
        let key = code as usize;
        let _ = compile_and_register(code);
        let entry = state().registry.lock().get(&key).and_then(|m| m.code_unit.clone().map(|u| (u, m.param_count)));
        let Some((unit, pcount)) = entry else { return fallback_call(key, func, call_args.0, false); };
        let mut raw = [0u64; 8];
        let nargs = (n - 1) as usize;
        let ok_args = nargs == usize::from(pcount) && (0..nargs).all(|i| {
            let mut v = 0i64;
            // SAFETY: `call_args.0` has length `nargs`.
            let ok = unbox_i64_exact(unsafe { ffi::PyTuple_GetItem(call_args.0, i as isize) }, &mut v);
            raw[i] = v as u64;
            ok
        });
        if !ok_args { return fallback_call(key, func, call_args.0, false); }
        let (clean_eb, tbl) = (0usize, LibmTable::default());
        let rt = JitRuntime { eval_breaker_ptr: &clean_eb, clean_eval_breaker: clean_eb, libm_table: &tbl };
        let mut out_bits = 0u64;
        let guard = unit.guard();
        // SAFETY: `unit` stays pinned by `Arc`; emitted code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 = unsafe { std::mem::transmute(guard.rx_ptr()) };
        if f(raw.as_ptr(), &rt, &mut out_bits) != STATUS_OK { return fallback_call(key, func, call_args.0, true); }
        if let Some(m) = state().registry.lock().get_mut(&key) { m.native_ok_returns += 1; }
        // SAFETY: Invoked outside locks with active Python thread state.
        unsafe { ffi::PyLong_FromLongLong(out_bits as i64) }
    })
}

extern "C" fn py_inspect(_: *mut ffi::PyObject, arg: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        let code = match get_fn_code(arg) { Ok(c) => c, Err(e) => return py_err(PyErrKind::Type, &e) };
        let mut supported_ops = PRIM_OP_NAMES.to_vec();
        supported_ops.push("Return");
        let rep = match state().registry.lock().get(&(code as usize)) {
            Some(m) => InspectReport {
                compiled: m.code_unit.is_some(), native_ok_returns: m.native_ok_returns,
                deopt_exits: m.deopt_exits, stock_fallbacks: m.stock_fallbacks,
                prim_ir: m.prim_ir.clone(), op_names: m.op_names.clone(), supported_ops,
            },
            None => InspectReport {
                compiled: false, native_ok_returns: 0, deopt_exits: 0, stock_fallbacks: 0,
                prim_ir: Vec::new(), op_names: Vec::new(), supported_ops,
            },
        };
        to_py_dict(&rep)
    })
}

extern "C" fn py_dry_run(_: *mut ffi::PyObject, args: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        // SAFETY: `METH_VARARGS` guarantees `args` is a live tuple.
        let n = unsafe { ffi::PyTuple_Size(args) };
        if !(1..=2).contains(&n) { return py_err(PyErrKind::Type, "dry_run(fn, arch='x86_64')"); }
        // SAFETY: Reads borrowed tuple items `args[0]` and optional UTF-8 `args[1]`.
        let (func, arch) = unsafe {
            let f = ffi::PyTuple_GetItem(args, 0);
            if n == 1 { (f, host_arch()) } else {
                let s = ffi::PyUnicode_AsUTF8(ffi::PyTuple_GetItem(args, 1));
                if s.is_null() { return ptr::null_mut(); }
                let a = match CStr::from_ptr(s).to_str().unwrap_or("") {
                    "x86_64" | "x64" => TargetArch::X86_64,
                    "arm64" | "aarch64" => TargetArch::AArch64,
                    other => return py_err(PyErrKind::Value, &format!("unsupported arch {other}")),
                };
                (f, a)
            }
        };
        let code = match get_fn_code(func) { Ok(c) => c, Err(e) => return py_err(PyErrKind::Type, &e) };
        match lift_code(code).and_then(|g| compile_graph(&g, arch).map_err(|e| e.to_string())) {
            Ok(a) => to_py_dict(&DryRunReport { arch: a.arch().as_str(), bytes_len: a.code().len() as u64, asm: a.disasm().to_vec() }),
            Err(e) => py_err(PyErrKind::Value, &e),
        }
    })
}

extern "C" fn py_abi_layout(_: *mut ffi::PyObject, _: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        let mut r = V16AbiLayout::default();
        // SAFETY: `r` is a valid writable `#[repr(C)] V16AbiLayout`.
        unsafe { v16_get_abi_layout(&mut r) };
        to_py_dict(&AbiReport {
            pyobject_size: r.pyobject_size as u64, ob_type_off: r.ob_type_off as u64,
            ob_tid_off: r.ob_tid_off as u64, ob_ref_local_off: r.ob_ref_local_off as u64,
            ob_ref_shared_off: r.ob_ref_shared_off as u64, pyfloat_fval_off: r.pyfloat_fval_off as u64,
            codeunit_size: r.codeunit_size as u64, pycode_size: r.pycode_size as u64,
            pydictv_valid_off: r.pydictv_valid_off as u64, pydictv_values_off: r.pydictv_values_off as u64,
            eval_breaker_off: r.eval_breaker_off as u64, is_free_threaded: r.is_free_threaded != 0,
        })
    })
}

extern "C" fn py_trigger_ffi_panic(_: *mut ffi::PyObject, _: *mut ffi::PyObject) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), panic!("intentional ffi_guard panic test"))
}

macro_rules! mdef {
    ($name:literal, $f:ident, $flags:expr, $doc:literal) => {
        ffi::PyMethodDef {
            ml_name: $name.as_ptr().cast::<c_char>(),
            ml_meth: ffi::PyMethodDefPointer { PyCFunction: $f },
            ml_flags: $flags,
            ml_doc: $doc.as_ptr().cast::<c_char>(),
        }
    };
}

/// CPython extension module initializer for `_v16_rs`.
///
/// # Safety
/// Must be called by CPython during module import with an active Python interpreter state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit__v16_rs() -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        static DEF: OnceLock<usize> = OnceLock::new();
        let def_ptr = *DEF.get_or_init(|| {
            let methods = Box::into_raw(Box::new([
                mdef!(c"compile", py_compile, ffi::METH_O, c"Compile fn to native Slice-0 code."),
                mdef!(c"call", py_call, ffi::METH_VARARGS, c"Call fn natively with clean fallback."),
                mdef!(c"inspect", py_inspect, ffi::METH_O, c"Inspect per-function execution counters."),
                mdef!(c"dry_run", py_dry_run, ffi::METH_VARARGS, c"Disassemble fn for x86_64/arm64."),
                mdef!(c"abi_layout", py_abi_layout, ffi::METH_NOARGS, c"Return CPython 3.15 ABI layout."),
                mdef!(c"trigger_ffi_panic", py_trigger_ffi_panic, ffi::METH_NOARGS, c"Test ffi_guard! panic trap."),
                ffi::PyMethodDef::zeroed(),
            ]));
            Box::into_raw(Box::new(ffi::PyModuleDef {
                m_base: ffi::PyModuleDef_HEAD_INIT,
                m_name: c"_v16_rs".as_ptr().cast::<c_char>(),
                m_doc: c"V16 Slice-0 Rust walking skeleton.".as_ptr().cast::<c_char>(),
                m_size: -1, m_methods: methods.cast(), m_slots: ptr::null_mut(),
                m_traverse: None, m_clear: None, m_free: None,
            })) as usize
        });
        // SAFETY: Initializes lock-free C island singleton, creates module, and configures nogil.
        unsafe {
            let _ = v16_init_island_state();
            let m = ffi::PyModule_Create(def_ptr as *mut ffi::PyModuleDef);
            if !m.is_null() && v16_module_set_nogil(m) != 0 { ffi::Py_DECREF(m); return ptr::null_mut(); }
            m
        }
    })
}
