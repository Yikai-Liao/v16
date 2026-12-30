// SPDX-License-Identifier: MIT
//! Hot `vectorcall` auto-dispatch, CPython function/dict watchers, and per-function telemetry.

use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::Python;
use stria::FlatMap;
use v16_codegen::{
    JitRuntime, LibmTable, STATUS_OK, STATUS_SAFEPOINT, TargetArch, compile_graph,
};
use v16_codepool::{CodePool, CodeUnit};
use v16_ir::{PRIM_OP_NAMES, ValType};

use crate::island::{self, V16Mutex, VectorcallFn, assert_unlocked};
use crate::lifter::{CanonicalBuiltins, RetKind, lift_function};
use crate::ffi_guard;

const PY_VECTORCALL_ARGUMENTS_OFFSET: usize = 1usize << (usize::BITS - 1);

pub struct CompiledFn {
    pub unit: Arc<CodeUnit>,
    pub param_types: Vec<ValType>,
    pub ret_kind: RetKind,
    pub epoch_checks: Vec<(Arc<AtomicU64>, u64)>,
    pub guards_in_loop: u64,
    pub prim_ir: Vec<String>,
    pub op_names: Vec<&'static str>,
}

#[derive(Default)]
pub struct FnRecord {
    pub orig_vc: VectorcallFn,
    pub compiled: Option<Arc<CompiledFn>>,
    pub vetoed: bool,
    pub hits: u64,
    pub native_ok_returns: u64,
    pub deopt_exits: u64,
    pub stock_fallbacks: u64,
}

pub struct InspectSnapshot {
    pub compiled: bool,
    pub native_ok_returns: u64,
    pub deopt_exits: u64,
    pub stock_fallbacks: u64,
    pub guards_in_loop: u64,
    pub prim_ir: Vec<String>,
    pub op_names: Vec<&'static str>,
    pub supported_ops: Vec<&'static str>,
}

pub struct StatsSnapshot {
    pub compiled_functions: u64,
    pub native_calls: u64,
    pub bailout_calls: u64,
    pub watcher_invalidations: u64,
}

struct Engine {
    pool: CodePool,
    libm_table: LibmTable,
    registry: V16Mutex<FlatMap<usize, FnRecord>>,
    dict_epochs: V16Mutex<FlatMap<usize, Arc<AtomicU64>>>,
    canon: OnceLock<CanonicalBuiltins>,
    enabled: AtomicBool,
    warmup: AtomicU64,
    func_watcher_id: AtomicI32,
    dict_watcher_id: AtomicI32,
    stat_compiled: AtomicU64,
    stat_native: AtomicU64,
    stat_bailout: AtomicU64,
    stat_invalidations: AtomicU64,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();

fn engine() -> &'static Engine {
    ENGINE.get_or_init(|| Engine {
        pool: CodePool::new(),
        libm_table: LibmTable::default(),
        registry: V16Mutex::new(FlatMap::new()),
        dict_epochs: V16Mutex::new(FlatMap::new()),
        canon: OnceLock::new(),
        enabled: AtomicBool::new(false),
        warmup: AtomicU64::new(1),
        func_watcher_id: AtomicI32::new(-1),
        dict_watcher_id: AtomicI32::new(-1),
        stat_compiled: AtomicU64::new(0),
        stat_native: AtomicU64::new(0),
        stat_bailout: AtomicU64::new(0),
        stat_invalidations: AtomicU64::new(0),
    })
}

pub fn host_arch() -> TargetArch {
    if cfg!(target_arch = "aarch64") { TargetArch::AArch64 } else { TargetArch::X86_64 }
}

fn ensure_canon(py: Python<'_>) -> &'static CanonicalBuiltins {
    let eng = engine();
    if let Some(c) = eng.canon.get() { return c; }
    assert_unlocked();
    let mut cb = CanonicalBuiltins::default();
    if let Ok(builtins) = py.import("builtins")
        && let Ok(abs_obj) = builtins.getattr("abs")
    {
        cb.abs_fn = abs_obj.as_ptr() as usize;
    }
    if let Ok(math_mod) = py.import("math") {
        cb.math_mod = math_mod.as_ptr() as usize;
        if let Ok(d) = math_mod.getattr("__dict__") {
            cb.math_dict = d.as_ptr() as usize;
        }
        for (i, name) in ["sqrt", "sin", "cos", "fabs", "floor", "ceil", "hypot"].iter().enumerate() {
            if let Ok(f) = math_mod.getattr(*name) {
                cb.math_funcs[i] = f.as_ptr() as usize;
            }
        }
    }
    eng.canon.get_or_init(|| cb)
}

fn ensure_watchers() {
    let eng = engine();
    if eng.dict_watcher_id.load(Ordering::Acquire) < 0 {
        let id = island::register_dict_watcher(dict_watcher_cb);
        if id >= 0 { eng.dict_watcher_id.store(id, Ordering::Release); }
    }
    if eng.func_watcher_id.load(Ordering::Acquire) < 0 {
        let id = island::register_func_watcher(func_watcher_cb);
        if id >= 0 { eng.func_watcher_id.store(id, Ordering::Release); }
    }
}

fn watch_dict(dict_ptr: *mut ffi::PyObject) -> Option<(Arc<AtomicU64>, u64)> {
    if dict_ptr.is_null() { return None; }
    let wid = engine().dict_watcher_id.load(Ordering::Acquire);
    if wid < 0 { return None; }
    let key = dict_ptr as usize;
    let (epoch, is_new) = {
        let mut map = engine().dict_epochs.lock();
        if let Some(ep) = map.get(&key) {
            (Arc::clone(ep), false)
        } else {
            let ep = Arc::new(AtomicU64::new(0));
            map.insert(key, Arc::clone(&ep));
            (ep, true)
        }
    };
    if is_new && !island::watch_dict(wid, dict_ptr) {
        engine().dict_epochs.lock().remove(&key);
        return None;
    }
    let snap = epoch.load(Ordering::Acquire);
    Some((epoch, snap))
}

fn unbox_arg(obj: *mut ffi::PyObject, ty: ValType) -> Option<u64> {
    match ty {
        ValType::I64 => island::unbox_i64_exact(obj).map(|v| v as u64),
        ValType::F64 => island::unbox_f64_exact(obj).map(f64::to_bits),
        ValType::Bool => None,
    }
}

fn infer_arg_types(args: *const *mut ffi::PyObject, nargs: usize) -> Option<Vec<ValType>> {
    if nargs > 8 { return None; }
    let mut out = Vec::with_capacity(nargs);
    for i in 0..nargs {
        // SAFETY: Caller guarantees `args` points to `nargs` valid borrowed `PyObject*`.
        let obj = unsafe { *args.add(i) };
        if island::unbox_i64_exact(obj).is_some() {
            out.push(ValType::I64);
        } else if island::unbox_f64_exact(obj).is_some() {
            out.push(ValType::F64);
        } else {
            return None;
        }
    }
    Some(out)
}

fn box_result(out_bits: &[u64; 2], ret_kind: RetKind) -> *mut ffi::PyObject {
    assert_unlocked();
    // SAFETY: Invoked outside locks with active Python thread state; `PyTuple_SetItem` steals refs.
    unsafe {
        let mk = |bits: u64, ty: ValType| match ty {
            ValType::I64 => ffi::PyLong_FromLongLong(bits as i64),
            ValType::F64 => ffi::PyFloat_FromDouble(f64::from_bits(bits)),
            ValType::Bool => ffi::PyBool_FromLong(std::ffi::c_long::from(bits != 0)),
        };
        match ret_kind {
            RetKind::Scalar(t) => mk(out_bits[0], t),
            RetKind::Pair(ta, tb) => {
                let tup = ffi::PyTuple_New(2);
                if tup.is_null() { return ptr::null_mut(); }
                let a = mk(out_bits[0], ta);
                if a.is_null() { ffi::Py_DECREF(tup); return ptr::null_mut(); }
                let b = mk(out_bits[1], tb);
                if b.is_null() { ffi::Py_DECREF(a); ffi::Py_DECREF(tup); return ptr::null_mut(); }
                ffi::PyTuple_SetItem(tup, 0, a);
                ffi::PyTuple_SetItem(tup, 1, b);
                tup
            }
        }
    }
}

pub fn compile_func_with_types(
    py: Python<'_>,
    func: *mut ffi::PyObject,
    arg_types: &[ValType],
) -> Result<Arc<CompiledFn>, String> {
    let fi = island::fn_info(func);
    if !fi.is_plain { return Err("non-plain function".into()); }
    if fi.code.is_null() { return Err("null __code__".into()); }
    let meta = island::code_meta(py, fi.code).ok_or("code_meta failed")?;
    let canon = ensure_canon(py);
    let lifted = lift_function(
        py, &meta, fi.globals, fi.builtins, arg_types, canon,
        &island::dict_get_borrowed, &island::py_bool_val, &island::py_is_none,
    )?;
    let (prim_ir, op_names) = (lifted.graph.format_ir(), lifted.graph.op_names());
    let art = compile_graph(&lifted.graph, host_arch()).map_err(|e| e.to_string())?;
    let unit = engine()
        .pool
        .allocate(art.code(), art.prologue_cfi().cloned(), None)
        .map_err(|e| e.to_string())?;
    let mut epoch_checks = Vec::new();
    if lifted.watch_globals {
        epoch_checks.push(watch_dict(fi.globals).ok_or("failed to watch globals")?);
    }
    if lifted.watch_builtins {
        epoch_checks.push(watch_dict(fi.builtins).ok_or("failed to watch builtins")?);
    }
    if lifted.watch_math && canon.math_dict != 0 {
        epoch_checks.push(watch_dict(canon.math_dict as *mut ffi::PyObject).ok_or("failed to watch math")?);
    }
    Ok(Arc::new(CompiledFn {
        unit,
        param_types: lifted.param_types,
        ret_kind: lifted.ret_kind,
        epoch_checks,
        guards_in_loop: lifted.guards_in_loop,
        prim_ir,
        op_names,
    }))
}

pub fn dry_run_func(py: Python<'_>, func: *mut ffi::PyObject, arch: TargetArch) -> Result<(usize, Vec<String>), String> {
    let fi = island::fn_info(func);
    if !fi.is_plain { return Err("non-plain function".into()); }
    let meta = island::code_meta(py, fi.code).ok_or("code_meta failed")?;
    let arg_types = vec![ValType::I64; meta.argcount];
    let canon = ensure_canon(py);
    let lifted = lift_function(
        py, &meta, fi.globals, fi.builtins, &arg_types, canon,
        &island::dict_get_borrowed, &island::py_bool_val, &island::py_is_none,
    )?;
    let art = compile_graph(&lifted.graph, arch).map_err(|e| e.to_string())?;
    Ok((art.code().len(), art.disasm().to_vec()))
}

fn call_orig(vc: VectorcallFn, func: *mut ffi::PyObject, args: *const *mut ffi::PyObject, nargsf: usize, kwnames: *mut ffi::PyObject) -> *mut ffi::PyObject {
    assert_unlocked();
    let target = vc.or_else(island::fn_stock_vectorcall);
    if let Some(f) = target {
        // SAFETY: Passes borrowed args/nargsf/kwnames untouched with no extra INCREF.
        unsafe { f(func, args, nargsf, kwnames) }
    } else {
        ptr::null_mut()
    }
}

fn run_native(py: Python<'_>, key: usize, comp: &Arc<CompiledFn>, raw: &[u64; 8]) -> Result<*mut ffi::PyObject, bool> {
    if island::has_active_observation(py) { return Err(false); }
    let Some(eb) = island::current_eval_breaker(py) else { return Err(false); };
    let rt = JitRuntime {
        eval_breaker_ptr: eb.ptr,
        clean_eval_breaker: eb.clean_val,
        libm_table: &engine().libm_table,
    };
    let mut out_bits = [0u64; 2];
    let guard = comp.unit.guard();
    // SAFETY: `comp.unit` is pinned by `Arc` for the full call and matches the `JitRuntime` ABI.
    let entry: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(guard.rx_ptr()) };
    let status = entry(raw.as_ptr(), &rt, out_bits.as_mut_ptr());
    let _ = guard;
    if status == STATUS_OK {
        if let Some(r) = engine().registry.lock().get_mut(&key) { r.native_ok_returns += 1; }
        engine().stat_native.fetch_add(1, Ordering::Relaxed);
        return Ok(box_result(&out_bits, comp.ret_kind));
    }
    if status == STATUS_SAFEPOINT {
        engine().stat_bailout.fetch_add(1, Ordering::Relaxed);
        if island::handle_pending_eval(py) != 0 {
            return Ok(ptr::null_mut());
        }
        return Err(false);
    }
    if let Some(r) = engine().registry.lock().get_mut(&key) { r.deopt_exits += 1; }
    engine().stat_bailout.fetch_add(1, Ordering::Relaxed);
    Err(true)
}

extern "C" fn vectorcall_entry(
    func: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargsf: usize,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    ffi_guard!(ptr::null_mut(), {
        let key = func as usize;
        // SAFETY: CPython guarantees an active Python thread state on vectorcall entry.
        let py = unsafe { Python::assume_attached() };
        let (enabled, orig_vc, compiled, vetoed, should_compile) = {
            let mut reg = engine().registry.lock();
            let Some(rec) = reg.get_mut(&key) else {
                drop(reg);
                return call_orig(island::fn_stock_vectorcall(), func, args, nargsf, kwnames);
            };
            let en = engine().enabled.load(Ordering::Acquire);
            if !en {
                (false, rec.orig_vc, None, false, false)
            } else if rec.vetoed {
                (true, rec.orig_vc, None, true, false)
            } else if let Some(c) = rec.compiled.clone() {
                (true, rec.orig_vc, Some(c), false, false)
            } else {
                rec.hits += 1;
                let trigger = rec.hits >= engine().warmup.load(Ordering::Acquire);
                (true, rec.orig_vc, None, false, trigger)
            }
        };
        if !enabled || vetoed {
            island::fn_set_vectorcall(func, orig_vc);
            return call_orig(orig_vc, func, args, nargsf, kwnames);
        }
        let nargs = nargsf & !PY_VECTORCALL_ARGUMENTS_OFFSET;
        let active = if let Some(c) = compiled {
            if !c.epoch_checks.iter().all(|(e, s)| e.load(Ordering::Acquire) == *s) {
                if let Some(r) = engine().registry.lock().get_mut(&key) {
                    r.compiled = None;
                    r.stock_fallbacks += 1;
                }
                engine().stat_invalidations.fetch_add(1, Ordering::Relaxed);
                island::fn_set_vectorcall(func, orig_vc);
                return call_orig(orig_vc, func, args, nargsf, kwnames);
            }
            Some(c)
        } else if should_compile && kwnames.is_null() && island::fn_is_plain(func) {
            if let Some(arg_types) = infer_arg_types(args, nargs) {
                match compile_func_with_types(py, func, &arg_types) {
                    Ok(new_c) => {
                        let mut installed = false;
                        let chosen = {
                            let mut reg = engine().registry.lock();
                            if let Some(r) = reg.get_mut(&key) {
                                if let Some(existing) = r.compiled.clone() {
                                    existing
                                } else {
                                    r.compiled = Some(Arc::clone(&new_c));
                                    installed = true;
                                    new_c
                                }
                            } else {
                                new_c
                            }
                        };
                        if installed { engine().stat_compiled.fetch_add(1, Ordering::Relaxed); }
                        Some(chosen)
                    }
                    Err(_) => {
                        if let Some(r) = engine().registry.lock().get_mut(&key) { r.vetoed = true; }
                        island::fn_set_vectorcall(func, orig_vc);
                        return call_orig(orig_vc, func, args, nargsf, kwnames);
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let Some(comp) = active else {
            if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
            return call_orig(orig_vc, func, args, nargsf, kwnames);
        };
        if !kwnames.is_null() || nargs != comp.param_types.len() {
            if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
            return call_orig(orig_vc, func, args, nargsf, kwnames);
        }
        let mut raw = [0u64; 8];
        for (i, &ty) in comp.param_types.iter().enumerate() {
            // SAFETY: `args` has length `nargs == comp.param_types.len()`.
            let obj = unsafe { *args.add(i) };
            match unbox_arg(obj, ty) {
                Some(bits) => raw[i] = bits,
                None => {
                    if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
                    return call_orig(orig_vc, func, args, nargsf, kwnames);
                }
            }
        }
        match run_native(py, key, &comp, &raw) {
            Ok(obj) => obj,
            Err(deopt) => {
                if !deopt && let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
                call_orig(orig_vc, func, args, nargsf, kwnames)
            }
        }
    })
}

fn attach_function(py: Python<'_>, func: *mut ffi::PyObject) {
    let fi = island::fn_info(func);
    if !fi.is_plain || fi.code.is_null() { return; }
    let Some(meta) = island::code_meta(py, fi.code) else { return; };
    if !crate::lifter::is_scalar_candidate(&meta) { return; }
    let cur = island::fn_get_vectorcall(func);
    let hook: VectorcallFn = Some(vectorcall_entry);
    if cur.map(|p| p as usize) == hook.map(|p| p as usize) { return; }
    let orig = cur.or_else(island::fn_stock_vectorcall);
    let key = func as usize;
    {
        let mut reg = engine().registry.lock();
        if reg.contains_key(&key) { return; }
        reg.insert(key, FnRecord { orig_vc: orig, ..FnRecord::default() });
    }
    island::fn_set_vectorcall(func, hook);
}

extern "C" fn func_watcher_cb(event: u32, fptr: *mut ffi::PyObject) {
    ffi_guard!((), {
        let key = fptr as usize;
        match event {
            island::FUNC_EV_CREATE => {
                if engine().enabled.load(Ordering::Acquire) {
                    // SAFETY: CPython invokes function watcher while attached to the thread state.
                    let py = unsafe { Python::assume_attached() };
                    attach_function(py, fptr);
                }
            }
            island::FUNC_EV_DESTROY => {
                let removed = engine().registry.lock().remove(&key);
                drop(removed);
            }
            island::FUNC_EV_INVALIDATE => {
                let restore = {
                    let mut reg = engine().registry.lock();
                    reg.get_mut(&key).map(|r| {
                        let had_compiled = r.compiled.take().is_some();
                        r.vetoed = true;
                        (had_compiled, r.orig_vc)
                    })
                };
                if let Some((had_compiled, orig_vc)) = restore {
                    if had_compiled {
                        engine().stat_invalidations.fetch_add(1, Ordering::Relaxed);
                    }
                    island::fn_set_vectorcall(fptr, orig_vc);
                }
            }
            _ => {}
        }
    })
}

extern "C" fn dict_watcher_cb(event: u32, dict: *mut ffi::PyObject) {
    ffi_guard!((), {
        let key = dict as usize;
        if event == island::DICT_EV_DEALLOCATED {
            let removed = engine().dict_epochs.lock().remove(&key);
            if let Some(ep) = removed { ep.fetch_add(1, Ordering::Release); }
        } else if let Some(ep) = engine().dict_epochs.lock().get(&key) {
            ep.fetch_add(1, Ordering::Release);
        }
    })
}

pub fn enable(py: Python<'_>, warmup: u64, caller_globals: *mut ffi::PyObject) {
    ensure_canon(py);
    ensure_watchers();
    engine().warmup.store(warmup.max(1), Ordering::Release);
    engine().enabled.store(true, Ordering::Release);
    if !caller_globals.is_null() {
        let mut to_attach = Vec::new();
        // SAFETY: Walks borrowed `caller_globals` dict synchronously without mutating it.
        unsafe {
            if ffi::PyDict_Check(caller_globals) != 0 {
                let mut pos: ffi::Py_ssize_t = 0;
                let mut k: *mut ffi::PyObject = ptr::null_mut();
                let mut v: *mut ffi::PyObject = ptr::null_mut();
                while ffi::PyDict_Next(caller_globals, &mut pos, &mut k, &mut v) != 0 {
                    if ffi::PyFunction_Check(v) != 0 { to_attach.push(v); }
                }
            }
        }
        for f in to_attach { attach_function(py, f); }
    }
}

pub fn disable() {
    engine().enabled.store(false, Ordering::Release);
    if island::abi_layout().is_free_threaded == 0 {
        let restore: Vec<(usize, VectorcallFn)> = engine()
            .registry
            .lock()
            .iter()
            .map(|(&k, r)| (k, r.orig_vc))
            .collect();
        for (ptr, orig_vc) in restore {
            island::fn_set_vectorcall(ptr as *mut ffi::PyObject, orig_vc);
        }
    }
}

pub fn is_enabled() -> bool {
    engine().enabled.load(Ordering::Acquire)
}

pub fn compile_explicit(py: Python<'_>, func: *mut ffi::PyObject) -> bool {
    ensure_watchers();
    let key = func as usize;
    if let Some(c) = engine().registry.lock().get(&key).and_then(|r| r.compiled.clone()) {
        let _ = c;
        return true;
    }
    let fi = island::fn_info(func);
    let Some(meta) = island::code_meta(py, fi.code) else { return false; };
    let arg_types = vec![ValType::I64; meta.argcount];
    match compile_func_with_types(py, func, &arg_types) {
        Ok(comp) => {
            let mut installed = false;
            {
                let mut reg = engine().registry.lock();
                if !reg.contains_key(&key) {
                    reg.insert(key, FnRecord {
                        orig_vc: island::fn_get_vectorcall(func).or_else(island::fn_stock_vectorcall),
                        ..FnRecord::default()
                    });
                }
                if let Some(rec) = reg.get_mut(&key) && rec.compiled.is_none() {
                    rec.compiled = Some(comp);
                    installed = true;
                }
            }
            if installed { engine().stat_compiled.fetch_add(1, Ordering::Relaxed); }
            true
        }
        Err(_) => {
            let mut reg = engine().registry.lock();
            if !reg.contains_key(&key) {
                reg.insert(key, FnRecord {
                    orig_vc: island::fn_get_vectorcall(func).or_else(island::fn_stock_vectorcall),
                    ..FnRecord::default()
                });
            }
            if let Some(rec) = reg.get_mut(&key) { rec.vetoed = true; }
            false
        }
    }
}

pub fn call_explicit(py: Python<'_>, func: *mut ffi::PyObject, call_args: *mut ffi::PyObject) -> *mut ffi::PyObject {
    let key = func as usize;
    if !engine().registry.lock().contains_key(&key) {
        let _ = compile_explicit(py, func);
    }
    let comp = engine().registry.lock().get(&key).and_then(|r| r.compiled.clone());
    let fallback = || {
        assert_unlocked();
        // SAFETY: `func` and `call_args` are live borrowed Python objects outside locks.
        unsafe { ffi::PyObject_CallObject(func, call_args) }
    };
    let Some(comp) = comp else {
        if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
        return fallback();
    };
    // SAFETY: `call_args` is a tuple built by caller for positional invocation.
    let nargs = unsafe { ffi::PyTuple_Size(call_args) } as usize;
    if nargs != comp.param_types.len() {
        if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
        return fallback();
    }
    let mut raw = [0u64; 8];
    for (i, &ty) in comp.param_types.iter().enumerate() {
        // SAFETY: `i < nargs`.
        let obj = unsafe { ffi::PyTuple_GetItem(call_args, i as isize) };
        match unbox_arg(obj, ty) {
            Some(bits) => raw[i] = bits,
            None => {
                if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
                return fallback();
            }
        }
    }
    match run_native(py, key, &comp, &raw) {
        Ok(obj) => obj,
        Err(deopt) => {
            if !deopt && let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
            fallback()
        }
    }
}

pub fn inspect(func: *mut ffi::PyObject) -> InspectSnapshot {
    let mut supported_ops = PRIM_OP_NAMES.to_vec();
    supported_ops.push("Return");
    supported_ops.push("ReturnPair");
    match engine().registry.lock().get(&(func as usize)) {
        Some(r) => InspectSnapshot {
            compiled: r.compiled.is_some(),
            native_ok_returns: r.native_ok_returns,
            deopt_exits: r.deopt_exits,
            stock_fallbacks: r.stock_fallbacks,
            guards_in_loop: r.compiled.as_ref().map_or(0, |c| c.guards_in_loop),
            prim_ir: r.compiled.as_ref().map_or_else(Vec::new, |c| c.prim_ir.clone()),
            op_names: r.compiled.as_ref().map_or_else(Vec::new, |c| c.op_names.clone()),
            supported_ops,
        },
        None => InspectSnapshot {
            compiled: false, native_ok_returns: 0, deopt_exits: 0, stock_fallbacks: 0,
            guards_in_loop: 0, prim_ir: Vec::new(), op_names: Vec::new(), supported_ops,
        },
    }
}

pub fn stats(reset: bool) -> StatsSnapshot {
    let eng = engine();
    if reset {
        StatsSnapshot {
            compiled_functions: eng.stat_compiled.swap(0, Ordering::Relaxed),
            native_calls: eng.stat_native.swap(0, Ordering::Relaxed),
            bailout_calls: eng.stat_bailout.swap(0, Ordering::Relaxed),
            watcher_invalidations: eng.stat_invalidations.swap(0, Ordering::Relaxed),
        }
    } else {
        StatsSnapshot {
            compiled_functions: eng.stat_compiled.load(Ordering::Relaxed),
            native_calls: eng.stat_native.load(Ordering::Relaxed),
            bailout_calls: eng.stat_bailout.load(Ordering::Relaxed),
            watcher_invalidations: eng.stat_invalidations.load(Ordering::Relaxed),
        }
    }
}
