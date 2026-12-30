// SPDX-License-Identifier: MIT
//! Hot `vectorcall` auto-dispatch, CPython function/dict watchers, and per-function telemetry.

use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

use crate::island::{self, DictKeyKind, V16Mutex, VectorcallFn, assert_unlocked};
use crate::lifter::{CanonicalBuiltins, CompileBudget, LiftErr, RetKind, lift_function};
use crate::{ffi_guard, ffi_guard_no_err};

const PY_VECTORCALL_ARGUMENTS_OFFSET: usize = 1usize << (usize::BITS - 1);
const MAX_SPECS_PER_FN: usize = 4;
const MAX_RECOMPILES_PER_FN: u32 = 8;

/// Error returned when compiling on an unsupported target architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedArch;

impl std::fmt::Display for UnsupportedArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unsupported target architecture (V16 requires 64-bit x86_64 or aarch64)")
    }
}

pub fn host_arch() -> Result<TargetArch, UnsupportedArch> {
    #[cfg(target_arch = "x86_64")]
    { Ok(TargetArch::X86_64) }
    #[cfg(target_arch = "aarch64")]
    { Ok(TargetArch::AArch64) }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    { Err(UnsupportedArch) }
}

pub struct CompiledFn {
    pub unit: Arc<CodeUnit>,
    pub param_types: Vec<ValType>,
    pub ret_kind: RetKind,
    pub epoch_checks: Vec<(Arc<AtomicU64>, u64)>,
    pub guards_in_loop: u64,
    pub prim_ir: Vec<String>,
    pub op_names: Vec<&'static str>,
}

impl CompiledFn {
    fn epochs_valid(&self) -> bool {
        epochs_valid(&self.epoch_checks)
    }
}

fn epochs_valid(checks: &[(Arc<AtomicU64>, u64)]) -> bool {
    checks.iter().all(|(e, s)| e.load(Ordering::Acquire) == *s)
}

#[derive(Default)]
pub struct FnRecord {
    pub orig_vc: VectorcallFn,
    pub specs: Vec<Arc<CompiledFn>>,
    pub rejected_sigs: Vec<Vec<ValType>>,
    pub blocked_epochs: Vec<(Arc<AtomicU64>, u64)>,
    pub uncompilable: bool,
    pub fn_epoch: u64,
    pub recompiles: u32,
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

#[derive(Clone, Copy)]
struct WatcherIds {
    func_id: i32,
    dict_id: i32,
}

struct DictEpochEntry {
    all_epoch: Arc<AtomicU64>,
    key_epochs: FlatMap<Box<[u8]>, Arc<AtomicU64>>,
}

impl DictEpochEntry {
    fn new() -> Self {
        Self { all_epoch: Arc::new(AtomicU64::new(0)), key_epochs: FlatMap::new() }
    }

    fn bump_all(&self) {
        self.all_epoch.fetch_add(1, Ordering::Release);
        for (_, ep) in self.key_epochs.iter() {
            ep.fetch_add(1, Ordering::Release);
        }
    }
}

struct Engine {
    pool: CodePool,
    libm_table: LibmTable,
    registry: V16Mutex<FlatMap<usize, FnRecord>>,
    dict_epochs: V16Mutex<FlatMap<usize, DictEpochEntry>>,
    canon: OnceLock<CanonicalBuiltins>,
    watchers: OnceLock<Result<WatcherIds, i32>>,
    enabled: AtomicBool,
    warmup: AtomicU64,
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
        watchers: OnceLock::new(),
        enabled: AtomicBool::new(false),
        warmup: AtomicU64::new(1),
        stat_compiled: AtomicU64::new(0),
        stat_native: AtomicU64::new(0),
        stat_bailout: AtomicU64::new(0),
        stat_invalidations: AtomicU64::new(0),
    })
}

fn ensure_canon(py: Python<'_>) -> &'static CanonicalBuiltins {
    let eng = engine();
    if let Some(c) = eng.canon.get() { return c; }
    assert_unlocked();
    let mut cb = CanonicalBuiltins::default();
    if let Ok(builtins) = py.import("builtins")
        && let Ok(abs_obj) = builtins.getattr("abs")
    {
        cb.abs_fn = Some(abs_obj.unbind());
    }
    if let Ok(math_mod) = py.import("math") {
        if let Ok(d) = math_mod.getattr("__dict__") {
            cb.math_dict = Some(d.unbind());
        }
        for (i, name) in ["sqrt", "sin", "cos", "fabs", "floor", "ceil", "hypot"].iter().enumerate() {
            if let Ok(f) = math_mod.getattr(*name) {
                cb.math_funcs[i] = Some(f.unbind());
            }
        }
        cb.math_mod = Some(math_mod.unbind().into_any());
    }
    eng.canon.get_or_init(|| cb)
}

fn ensure_watchers() -> Option<WatcherIds> {
    assert_unlocked();
    let wids = engine()
        .watchers
        .get_or_init(|| {
            island::register_watchers(func_watcher_cb, dict_watcher_cb)
                .map(|(func_id, dict_id)| WatcherIds { func_id, dict_id })
        })
        .ok()?;
    (wids.func_id >= 0 && wids.dict_id >= 0).then_some(wids)
}

/// Ensure `dict_ptr` is watched BEFORE the caller reads `key_ptr` and return a pre-lookup epoch snapshot.
fn watch_dict_key(
    dict_ptr: *mut ffi::PyObject,
    key_ptr: *mut ffi::PyObject,
) -> Result<(Arc<AtomicU64>, u64), String> {
    if dict_ptr.is_null() {
        return Err("null dict to watch".into());
    }
    let wids = ensure_watchers().ok_or("watchers unavailable")?;
    let dkey = dict_ptr as usize;
    let already_watched = engine().dict_epochs.lock().contains_key(&dkey);
    if !already_watched && !island::watch_dict(wids.dict_id, dict_ptr) {
        return Err("failed to watch dict".into());
    }
    let key_kind = island::classify_dict_key(key_ptr);
    let mut map = engine().dict_epochs.lock();
    if !map.contains_key(&dkey) {
        map.insert(dkey, DictEpochEntry::new());
    }
    let entry = map.get_mut(&dkey).expect("inserted dict entry");
    let ep = match key_kind {
        DictKeyKind::Ascii(bytes) => {
            if let Some(existing) = entry.key_epochs.get(bytes) {
                Arc::clone(existing)
            } else {
                let ep = Arc::new(AtomicU64::new(0));
                entry.key_epochs.insert(bytes.to_vec().into_boxed_slice(), Arc::clone(&ep));
                ep
            }
        }
        DictKeyKind::Wildcard | DictKeyKind::NonAsciiExact => Arc::clone(&entry.all_epoch),
    };
    let snap = ep.load(Ordering::Acquire);
    Ok((ep, snap))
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
) -> Result<Arc<CompiledFn>, LiftErr> {
    let arch = host_arch().map_err(|e| LiftErr::Structural(e.to_string()))?;
    let fi = island::fn_info(py, func);
    if !fi.is_plain {
        return Err(LiftErr::Structural("non-plain function".into()));
    }
    let code_obj = fi.code.as_ref().ok_or_else(|| LiftErr::Structural("null __code__".into()))?;
    let globals_ptr = fi.globals.as_ref().map_or(ptr::null_mut(), Bound::as_ptr);
    let builtins_ptr = fi.builtins.as_ref().map_or(ptr::null_mut(), Bound::as_ptr);
    let meta = island::code_meta(py, code_obj.as_ptr())
        .ok_or_else(|| LiftErr::Structural("code_meta failed".into()))?;
    let canon = ensure_canon(py);
    let _ = ensure_watchers();
    let mut watch_hook = watch_dict_key;
    let lifted = lift_function(
        py,
        &meta,
        globals_ptr,
        builtins_ptr,
        arg_types,
        canon,
        CompileBudget::default(),
        &island::dict_get_borrowed,
        &mut watch_hook,
        &island::py_bool_val,
        &island::py_is_none,
    )?;
    let (prim_ir, op_names) = (lifted.graph.format_ir(), lifted.graph.op_names());
    let art = compile_graph(&lifted.graph, arch).map_err(|e| LiftErr::Structural(e.to_string()))?;
    let unit = engine()
        .pool
        .allocate(art.code(), art.prologue_cfi().cloned(), None)
        .map_err(|e| LiftErr::Structural(e.to_string()))?;
    Ok(Arc::new(CompiledFn {
        unit,
        param_types: lifted.param_types,
        ret_kind: lifted.ret_kind,
        epoch_checks: lifted.epoch_checks,
        guards_in_loop: lifted.guards_in_loop,
        prim_ir,
        op_names,
    }))
}

pub fn dry_run_func(py: Python<'_>, func: *mut ffi::PyObject, arch: TargetArch) -> Result<(usize, Vec<String>), String> {
    let fi = island::fn_info(py, func);
    if !fi.is_plain { return Err("non-plain function".into()); }
    let code_obj = fi.code.as_ref().ok_or("null __code__")?;
    let globals_ptr = fi.globals.as_ref().map_or(ptr::null_mut(), Bound::as_ptr);
    let builtins_ptr = fi.builtins.as_ref().map_or(ptr::null_mut(), Bound::as_ptr);
    let meta = island::code_meta(py, code_obj.as_ptr()).ok_or("code_meta failed")?;
    let arg_types = vec![ValType::I64; meta.argcount];
    let canon = ensure_canon(py);
    let mut noop_watch = |_d: *mut ffi::PyObject, _k: *mut ffi::PyObject| {
        Ok((Arc::new(AtomicU64::new(0)), 0u64))
    };
    let lifted = lift_function(
        py,
        &meta,
        globals_ptr,
        builtins_ptr,
        &arg_types,
        canon,
        CompileBudget::default(),
        &island::dict_get_borrowed,
        &mut noop_watch,
        &island::py_bool_val,
        &island::py_is_none,
    )
    .map_err(|e| e.message().to_owned())?;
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

fn retire_stale_specs(rec: &mut FnRecord) -> usize {
    let before = rec.specs.len();
    rec.specs.retain(|s| s.epochs_valid());
    before - rec.specs.len()
}

fn install_compiled(key: usize, start_fn_epoch: u64, new_c: Arc<CompiledFn>) -> Option<Arc<CompiledFn>> {
    if !new_c.epochs_valid() {
        engine().stat_invalidations.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let mut installed = false;
    let chosen = {
        let mut reg = engine().registry.lock();
        let r = reg.get_mut(&key)?;
        if r.uncompilable || r.fn_epoch != start_fn_epoch {
            return None;
        }
        let dropped = retire_stale_specs(r);
        if dropped > 0 {
            engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
        }
        if let Some(existing) = r.specs.iter().find(|s| s.param_types == new_c.param_types) {
            Arc::clone(existing)
        } else if r.specs.len() < MAX_SPECS_PER_FN {
            r.blocked_epochs.clear();
            r.rejected_sigs.retain(|s| s != &new_c.param_types);
            r.specs.push(Arc::clone(&new_c));
            installed = true;
            new_c
        } else {
            return None;
        }
    };
    if installed {
        engine().stat_compiled.fetch_add(1, Ordering::Relaxed);
    }
    Some(chosen)
}

fn record_compile_failure(key: usize, start_fn_epoch: u64, arg_types: &[ValType], err: LiftErr) -> bool {
    let mut reg = engine().registry.lock();
    let Some(r) = reg.get_mut(&key) else { return false; };
    if r.fn_epoch != start_fn_epoch {
        return false;
    }
    match err {
        LiftErr::Structural(_) | LiftErr::BudgetExhausted(_) => {
            r.uncompilable = true;
            r.specs.clear();
            true
        }
        LiftErr::UnsupportedArgTypes(_) => {
            if !r.rejected_sigs.iter().any(|s| s == arg_types) && r.rejected_sigs.len() < MAX_SPECS_PER_FN {
                r.rejected_sigs.push(arg_types.to_vec());
            }
            false
        }
        LiftErr::UnsupportedGlobal { watched_epochs, .. } => {
            r.recompiles = r.recompiles.saturating_add(1);
            if r.recompiles >= MAX_RECOMPILES_PER_FN || watched_epochs.is_empty() {
                r.uncompilable = true;
                true
            } else {
                r.blocked_epochs = watched_epochs;
                false
            }
        }
    }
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
        let nargs = nargsf & !PY_VECTORCALL_ARGUMENTS_OFFSET;
        let arg_types = if kwnames.is_null() && island::fn_is_plain(func) {
            infer_arg_types(args, nargs)
        } else {
            None
        };

        enum Decision {
            Bypass(VectorcallFn, bool), // (orig_vc, restore_hook)
            Run(Arc<CompiledFn>, VectorcallFn),
            Compile(Vec<ValType>, u64, VectorcallFn),
            Fallback(VectorcallFn),
        }

        let is_ft = island::abi_layout().is_free_threaded != 0;
        let decision = {
            let mut reg = engine().registry.lock();
            let Some(rec) = reg.get_mut(&key) else {
                drop(reg);
                return call_orig(island::fn_stock_vectorcall(), func, args, nargsf, kwnames);
            };
            if !engine().enabled.load(Ordering::Acquire) {
                Decision::Bypass(rec.orig_vc, !is_ft)
            } else if rec.uncompilable {
                Decision::Bypass(rec.orig_vc, true)
            } else if let Some(ref at) = arg_types {
                if let Some(pos) = rec.specs.iter().position(|s| &s.param_types == at) {
                    if rec.specs[pos].epochs_valid() {
                        Decision::Run(Arc::clone(&rec.specs[pos]), rec.orig_vc)
                    } else {
                        let dropped = retire_stale_specs(rec);
                        engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
                        rec.stock_fallbacks += 1;
                        Decision::Fallback(rec.orig_vc)
                    }
                } else {
                    let dropped = retire_stale_specs(rec);
                    if dropped > 0 {
                        engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
                    }
                    rec.hits += 1;
                    let blocked = !rec.blocked_epochs.is_empty() && epochs_valid(&rec.blocked_epochs);
                    let rejected = rec.rejected_sigs.iter().any(|s| s == at);
                    let warm = rec.hits >= engine().warmup.load(Ordering::Acquire) || !rec.specs.is_empty();
                    if warm && !blocked && !rejected && rec.specs.len() < MAX_SPECS_PER_FN && rec.recompiles < MAX_RECOMPILES_PER_FN {
                        if !rec.blocked_epochs.is_empty() {
                            rec.blocked_epochs.clear();
                        }
                        Decision::Compile(at.clone(), rec.fn_epoch, rec.orig_vc)
                    } else {
                        rec.stock_fallbacks += 1;
                        Decision::Fallback(rec.orig_vc)
                    }
                }
            } else {
                rec.stock_fallbacks += 1;
                Decision::Fallback(rec.orig_vc)
            }
        };

        let (comp, orig_vc) = match decision {
            Decision::Bypass(orig_vc, restore) => {
                if restore { island::fn_set_vectorcall(func, orig_vc); }
                return call_orig(orig_vc, func, args, nargsf, kwnames);
            }
            Decision::Fallback(orig_vc) => return call_orig(orig_vc, func, args, nargsf, kwnames),
            Decision::Run(comp, orig_vc) => (comp, orig_vc),
            Decision::Compile(at, start_epoch, orig_vc) => match compile_func_with_types(py, func, &at) {
                Ok(new_c) => match install_compiled(key, start_epoch, new_c) {
                    Some(chosen) => (chosen, orig_vc),
                    None => {
                        if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
                        return call_orig(orig_vc, func, args, nargsf, kwnames);
                    }
                },
                Err(err) => {
                    let veto = record_compile_failure(key, start_epoch, &at, err);
                    if let Some(r) = engine().registry.lock().get_mut(&key) { r.stock_fallbacks += 1; }
                    if veto { island::fn_set_vectorcall(func, orig_vc); }
                    return call_orig(orig_vc, func, args, nargsf, kwnames);
                }
            },
        };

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
    let fi = island::fn_info(py, func);
    if !fi.is_plain { return; }
    let Some(code_obj) = fi.code.as_ref() else { return; };
    let Some(meta) = island::code_meta(py, code_obj.as_ptr()) else { return; };
    if !crate::lifter::is_scalar_candidate(&meta) { return; }
    let cur = island::fn_get_vectorcall(func);
    let hook: VectorcallFn = Some(vectorcall_entry);
    if cur.map(|p| p as usize) == hook.map(|p| p as usize) { return; }
    let orig = cur.or_else(island::fn_stock_vectorcall);
    let key = func as usize;
    let should_hook = {
        let mut reg = engine().registry.lock();
        if let Some(r) = reg.get_mut(&key) {
            !r.uncompilable
        } else {
            reg.insert(key, FnRecord { orig_vc: orig, ..FnRecord::default() });
            true
        }
    };
    if should_hook {
        island::fn_set_vectorcall(func, hook);
    }
}

extern "C" fn func_watcher_cb(event: u32, fptr: *mut ffi::PyObject) {
    ffi_guard_no_err!((), {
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
                        r.fn_epoch = r.fn_epoch.wrapping_add(1);
                        let dropped = r.specs.len();
                        r.specs.clear();
                        r.blocked_epochs.clear();
                        r.rejected_sigs.clear();
                        r.uncompilable = true;
                        (dropped, r.orig_vc)
                    })
                };
                if let Some((dropped, orig_vc)) = restore {
                    if dropped > 0 {
                        engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
                    }
                    island::fn_set_vectorcall(fptr, orig_vc);
                }
            }
            _ => {}
        }
    })
}

extern "C" fn dict_watcher_cb(event: u32, dict: *mut ffi::PyObject, key_obj: *mut ffi::PyObject) {
    ffi_guard_no_err!((), {
        let dkey = dict as usize;
        if event == island::DICT_EV_DEALLOCATED {
            let removed = engine().dict_epochs.lock().remove(&dkey);
            if let Some(entry) = removed {
                entry.bump_all();
            }
            return;
        }
        let kind = island::classify_dict_key(key_obj);
        let map = engine().dict_epochs.lock();
        let Some(entry) = map.get(&dkey) else { return; };
        match kind {
            DictKeyKind::Ascii(bytes) => {
                if let Some(ep) = entry.key_epochs.get(bytes) {
                    ep.fetch_add(1, Ordering::Release);
                }
            }
            DictKeyKind::Wildcard => entry.bump_all(),
            DictKeyKind::NonAsciiExact => {}
        }
    })
}

fn collect_dict_functions(py: Python<'_>, dict: *mut ffi::PyObject, out: &mut Vec<Py<PyAny>>) {
    if dict.is_null() { return; }
    // SAFETY: Walks `dict` synchronously without mutating it and retains strong refs in `out`.
    unsafe {
        if ffi::PyDict_Check(dict) == 0 { return; }
        let mut pos: ffi::Py_ssize_t = 0;
        let mut k: *mut ffi::PyObject = ptr::null_mut();
        let mut v: *mut ffi::PyObject = ptr::null_mut();
        while ffi::PyDict_Next(dict, &mut pos, &mut k, &mut v) != 0 {
            if ffi::PyFunction_Check(v) != 0 {
                out.push(Bound::from_borrowed_ptr(py, v).unbind());
            }
        }
    }
}

pub fn enable(py: Python<'_>, warmup: u64, caller_globals: *mut ffi::PyObject) {
    ensure_canon(py);
    let _ = ensure_watchers();
    engine().warmup.store(warmup.max(1), Ordering::Release);
    engine().enabled.store(true, Ordering::Release);

    // On GIL builds `disable()` restored `orig_vc`; re-hook live non-uncompilable entries.
    if island::abi_layout().is_free_threaded == 0 {
        let rehook: Vec<usize> = engine()
            .registry
            .lock()
            .iter()
            .filter(|(_, r)| !r.uncompilable)
            .map(|(&k, _)| k)
            .collect();
        let hook: VectorcallFn = Some(vectorcall_entry);
        for ptr_key in rehook {
            island::fn_set_vectorcall(ptr_key as *mut ffi::PyObject, hook);
        }
    }

    let mut to_attach: Vec<Py<PyAny>> = Vec::new();
    collect_dict_functions(py, caller_globals, &mut to_attach);

    let mut modules: Vec<Py<PyAny>> = Vec::new();
    // SAFETY: `PyImport_GetModuleDict` returns the borrowed `sys.modules` dict; we retain strong
    // module refs before walking each module's `__dict__` outside any `V16Mutex`.
    unsafe {
        let mod_dict = ffi::PyImport_GetModuleDict();
        if !mod_dict.is_null() && ffi::PyDict_Check(mod_dict) != 0 {
            let mut pos: ffi::Py_ssize_t = 0;
            let mut k: *mut ffi::PyObject = ptr::null_mut();
            let mut v: *mut ffi::PyObject = ptr::null_mut();
            while ffi::PyDict_Next(mod_dict, &mut pos, &mut k, &mut v) != 0 {
                if ffi::PyModule_Check(v) != 0 {
                    modules.push(Bound::from_borrowed_ptr(py, v).unbind());
                }
            }
        }
    }
    for m in modules {
        // SAFETY: `m` is an owned strong ref verified with `PyModule_Check`.
        let md = unsafe { ffi::PyModule_GetDict(m.as_ptr()) };
        collect_dict_functions(py, md, &mut to_attach);
    }
    for f in to_attach {
        attach_function(py, f.as_ptr());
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

fn ensure_record(func: *mut ffi::PyObject) -> u64 {
    let key = func as usize;
    let orig = island::fn_get_vectorcall(func).or_else(island::fn_stock_vectorcall);
    let mut reg = engine().registry.lock();
    if let Some(rec) = reg.get(&key) {
        return rec.fn_epoch;
    }
    reg.insert(key, FnRecord { orig_vc: orig, ..FnRecord::default() });
    0
}

pub fn compile_explicit(py: Python<'_>, func: *mut ffi::PyObject) -> bool {
    let _ = ensure_watchers();
    let key = func as usize;
    let start_epoch = ensure_record(func);
    {
        let mut reg = engine().registry.lock();
        if let Some(r) = reg.get_mut(&key) {
            let dropped = retire_stale_specs(r);
            if dropped > 0 {
                engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
            }
            if !r.specs.is_empty() {
                return true;
            }
            if r.uncompilable {
                return false;
            }
        }
    }
    let fi = island::fn_info(py, func);
    let Some(code_obj) = fi.code.as_ref() else { return false; };
    let Some(meta) = island::code_meta(py, code_obj.as_ptr()) else { return false; };
    let arg_types = vec![ValType::I64; meta.argcount];
    match compile_func_with_types(py, func, &arg_types) {
        Ok(comp) => install_compiled(key, start_epoch, comp).is_some(),
        Err(err) => {
            let _ = record_compile_failure(key, start_epoch, &arg_types, err);
            false
        }
    }
}

pub fn call_explicit(py: Python<'_>, func: *mut ffi::PyObject, call_args: *mut ffi::PyObject) -> *mut ffi::PyObject {
    let key = func as usize;
    let needs_compile = engine()
        .registry
        .lock()
        .get(&key)
        .is_none_or(|r| r.specs.is_empty() && !r.uncompilable);
    if needs_compile {
        let _ = compile_explicit(py, func);
    }
    // SAFETY: `call_args` is a tuple built by caller for positional invocation.
    let nargs = unsafe { ffi::PyTuple_Size(call_args) } as usize;
    let mut inferred = Vec::with_capacity(nargs.min(8));
    if nargs <= 8 {
        for i in 0..nargs {
            // SAFETY: `i < nargs`.
            let obj = unsafe { ffi::PyTuple_GetItem(call_args, i as isize) };
            if island::unbox_i64_exact(obj).is_some() {
                inferred.push(ValType::I64);
            } else if island::unbox_f64_exact(obj).is_some() {
                inferred.push(ValType::F64);
            } else {
                inferred.clear();
                break;
            }
        }
    }
    let fallback = || {
        assert_unlocked();
        // SAFETY: `func` and `call_args` are live borrowed Python objects outside locks.
        unsafe { ffi::PyObject_CallObject(func, call_args) }
    };
    let (comp, stale_dropped) = {
        let mut reg = engine().registry.lock();
        let Some(r) = reg.get_mut(&key) else {
            drop(reg);
            return fallback();
        };
        let dropped = retire_stale_specs(r);
        if dropped > 0 {
            engine().stat_invalidations.fetch_add(dropped as u64, Ordering::Relaxed);
            r.stock_fallbacks += 1;
            (None, true)
        } else if inferred.len() == nargs {
            (r.specs.iter().find(|s| s.param_types == inferred).cloned(), false)
        } else {
            (None, false)
        }
    };
    let Some(comp) = comp else {
        if !stale_dropped
            && let Some(r) = engine().registry.lock().get_mut(&key)
        {
            r.stock_fallbacks += 1;
        }
        return fallback();
    };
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
        Some(r) => {
            let head = r.specs.first();
            InspectSnapshot {
                compiled: !r.specs.is_empty(),
                native_ok_returns: r.native_ok_returns,
                deopt_exits: r.deopt_exits,
                stock_fallbacks: r.stock_fallbacks,
                guards_in_loop: head.map_or(0, |c| c.guards_in_loop),
                prim_ir: head.map_or_else(Vec::new, |c| c.prim_ir.clone()),
                op_names: head.map_or_else(Vec::new, |c| c.op_names.clone()),
                supported_ops,
            }
        }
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
