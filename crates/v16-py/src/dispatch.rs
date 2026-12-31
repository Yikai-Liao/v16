// SPDX-License-Identifier: MIT
//! Hot `vectorcall` auto-dispatch, CPython function/dict watchers, and per-function telemetry.

use std::fs::OpenOptions;
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use stria::FlatMap;
use v16_codegen::{
    CompiledArtifact, JitRuntime, LibmTable, STATUS_OK, STATUS_SAFEPOINT, TargetArch, compile_graph,
};
use v16_codepool::{CodePool, CodeUnit};
use v16_ir::{
    BinaryOp, OptStats, PRIM_OP_NAMES, PrimGraph, PrimOp, UnaryOp, ValType, guards_in_loops,
    optimize_graph,
};

use crate::ffi_guard;
use crate::island::{self, DictKeyKind, PyScalar, V16Mutex, VectorcallFn, assert_unlocked};
use crate::lifter::{
    CanonicalBuiltins, LiftErr, LiftedFn, MATH1_OPS, MATH2_OPS, RetKind, RetSlot, WatchFn,
    WatchedEpoch, is_scalar_candidate, lift_function,
};

const PY_VECTORCALL_ARGUMENTS_OFFSET: usize = 1usize << (usize::BITS - 1);
type PyObj = ffi::PyObject;
const MAX_SPECS_PER_FN: usize = 4;
const MAX_RECOMPILES_PER_FN: u32 = 8;
const MAX_UNSUPPORTED_MISSES: u8 = 4;

const C_NATIVE: usize = 0;
const C_DEOPT: usize = 1;
const C_FALLBACK: usize = 2;
const C_CUTPOINT: usize = 3;
const C_RESUME: usize = 4;

const ZERO_METRICS: &str = "rc_ops_elided rc_ops_survived virt_allocs_elided \
    virt_commits_emitted cold_code_bytes cutpoint_count";

macro_rules! pydict {
    ($py:expr; $($k:expr => $v:expr),* $(,)?) => {{
        let d = PyDict::new($py);
        $(d.set_item($k, $v)?;)*
        d
    }};
}

fn val_type_tag(ty: ValType) -> u8 {
    match ty {
        ValType::I64 => 1,
        ValType::F64 => 2,
        ValType::Bool => 3,
    }
}

/// Length-bearing signature key with 32 inline 2-bit tags and arbitrary overflow tags.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct SigKey {
    arity: u16,
    inline_tags: u64,
    overflow: Option<Box<[ValType]>>,
}

impl SigKey {
    fn from_types(tys: &[ValType]) -> Self {
        let mut inline_tags = 0u64;
        for (i, &t) in tys.iter().take(32).enumerate() {
            let tag = u64::from(val_type_tag(t));
            inline_tags |= tag << (2 * i);
        }
        let overflow = (tys.len() > 32).then(|| tys[32..].to_vec().into_boxed_slice());
        Self {
            arity: tys.len().try_into().expect("signature arity exceeds u16"),
            inline_tags,
            overflow,
        }
    }

    fn from_tags(tags: &[u8]) -> Option<Self> {
        let arity = u16::try_from(tags.len()).ok()?;
        let mut inline_tags = 0u64;
        for (i, &tag) in tags.iter().take(32).enumerate() {
            if !(1..=3).contains(&tag) {
                return None;
            }
            inline_tags |= u64::from(tag) << (2 * i);
        }
        let overflow = if tags.len() > 32 {
            Some(
                tags[32..]
                    .iter()
                    .map(|tag| match tag {
                        1 => Some(ValType::I64),
                        2 => Some(ValType::F64),
                        3 => Some(ValType::Bool),
                        _ => None,
                    })
                    .collect::<Option<Box<[_]>>>()?,
            )
        } else {
            None
        };
        Some(Self {
            arity,
            inline_tags,
            overflow,
        })
    }

    fn to_vec(&self) -> Vec<ValType> {
        (0..usize::from(self.arity))
            .map(|i| {
                let tag = if i < 32 {
                    ((self.inline_tags >> (2 * i)) & 3) as u8
                } else {
                    match self.overflow.as_deref().and_then(|v| v.get(i - 32)) {
                        Some(ValType::I64) => 1,
                        Some(ValType::F64) => 2,
                        Some(ValType::Bool) => 3,
                        None => 0,
                    }
                };
                match tag {
                    1 => ValType::I64,
                    2 => ValType::F64,
                    3 => ValType::Bool,
                    _ => ValType::I64,
                }
            })
            .collect()
    }
}

/// Lock-free per-function runtime counters `[native, deopt, fallback, cutpoint, resume]`.
#[repr(C)]
#[derive(Default)]
pub struct FnCounters([AtomicU64; 5]);

impl FnCounters {
    #[inline]
    fn get(&self, idx: usize) -> u64 {
        self.0[idx].load(Ordering::Relaxed)
    }

    #[inline]
    fn inc(&self, idx: usize) {
        self.0[idx].fetch_add(1, Ordering::Relaxed);
    }

    fn load_all(&self) -> [u64; 5] {
        std::array::from_fn(|i| self.get(i))
    }

    fn merge_into(&self, dst: &Self) {
        for i in [C_NATIVE, C_CUTPOINT, C_RESUME] {
            dst.0[i].fetch_add(self.get(i), Ordering::Relaxed);
        }
    }
}

pub struct CompiledFn {
    pub unit: Arc<CodeUnit>,
    pub sig: SigKey,
    pub nargs: u16,
    pub ret_kind: RetKind,
    pub has_safepoint: bool,
    pub epoch_checks: Vec<(Arc<WatchedEpoch>, u64)>,
    pub guards_in_loop: u64,
    pub guards_hoisted_licm: u64,
    pub prim_nodes_initial: u64,
    pub frame_bytes: u64,
    pub spilled_vregs: u64,
    pub pc_loc_count: u64,
    pub prim_ir: Vec<&'static str>,
    pub op_names: Vec<&'static str>,
    pub lowered_intrinsics: Vec<String>,
    pub compile_ns: u64,
}

fn epochs_valid(checks: &[(Arc<WatchedEpoch>, u64)]) -> bool {
    checks.iter().all(|(e, s)| e.load() == *s)
}

fn graph_intrinsics(graph: &PrimGraph) -> Vec<String> {
    let mut intr = Vec::new();
    for inst in graph.insts.values() {
        let m = if let PrimOp::Unary {
            op: UnaryOp::Math(m),
            ..
        } = inst.op
        {
            m.name()
        } else if let PrimOp::Binary {
            op: BinaryOp::Math(m),
            ..
        } = inst.op
        {
            m.name()
        } else {
            continue;
        };
        let full = format!("math.{m}");
        if !intr.contains(&full) {
            intr.push(full);
        }
    }
    intr
}

static HOOK_VC_CELL: OnceLock<VectorcallFn> = OnceLock::new();

#[inline]
fn hook_vc() -> VectorcallFn {
    *HOOK_VC_CELL
        .get_or_init(|| island::hot_init(vectorcall_slow, (&raw const engine().libm_table).cast()))
}

#[inline]
fn is_gil() -> bool {
    island::abi_layout().is_free_threaded == 0
}

#[inline]
fn apply_vectorcalls(updates: impl IntoIterator<Item = (usize, VectorcallFn)>) {
    for (fk, vc) in updates {
        island::fn_set_vectorcall(fk as *mut PyObj, vc);
    }
}

pub fn init() {
    const {
        assert!(
            std::mem::size_of::<JitRuntime>() == 24
                && std::mem::offset_of!(JitRuntime, eval_breaker_ptr) == 0
                && std::mem::offset_of!(JitRuntime, clean_eval_breaker) == 8
                && std::mem::offset_of!(JitRuntime, libm_table) == 16
                && std::mem::size_of::<AtomicU64>() == 8
        );
    }
    let _ = hook_vc();
}

struct VerifyToken(usize, VectorcallFn, bool, bool);

#[derive(Default)]
pub struct FnRecord {
    pub fn_id: u64,
    pub orig_vc: VectorcallFn,
    pub counters: Arc<FnCounters>,
    pub specs: Vec<Arc<CompiledFn>>,
    pub rejected_sigs: Vec<SigKey>,
    pub blocked_epochs: Vec<(Arc<WatchedEpoch>, u64)>,
    pub uncompilable: bool,
    pub unsupported_misses: u8,
    pub verify_depth: u32,
    pub fn_epoch: u64,
    pub recompiles: u32,
    pub hits: u64,
    pub qualname: Option<String>,
}

impl FnRecord {
    fn is_blocked(&self) -> bool {
        !self.blocked_epochs.is_empty() && epochs_valid(&self.blocked_epochs)
    }

    fn bump_unsupported_miss(&mut self, explicit: bool) -> bool {
        if explicit || !self.specs.is_empty() || self.verify_depth > 0 {
            return false;
        }
        self.unsupported_misses = self.unsupported_misses.saturating_add(1);
        self.unsupported_misses >= MAX_UNSUPPORTED_MISSES
    }

    fn can_hook(&self) -> bool {
        !self.uncompilable && !self.is_blocked() && self.unsupported_misses < MAX_UNSUPPORTED_MISSES
    }

    fn code_bytes(&self) -> usize {
        self.specs.iter().map(|s| s.unit.len()).sum()
    }
}

#[derive(Default)]
struct DictEpochEntry {
    all_epoch: Arc<WatchedEpoch>,
    key_epochs: FlatMap<Box<[u8]>, Arc<WatchedEpoch>>,
}

impl DictEpochEntry {
    fn bump_all(&self, out: &mut Vec<(usize, u64)>) {
        out.extend(self.all_epoch.bump());
        for (_, ep) in self.key_epochs.iter() {
            out.extend(ep.bump());
        }
    }
}

type ClosureCacheKey = (usize, usize, usize, SigKey);

#[derive(Default)]
struct Engine {
    pool: CodePool,
    libm_table: LibmTable,
    registry: V16Mutex<FlatMap<usize, FnRecord>>,
    code_status: V16Mutex<FlatMap<usize, bool>>,
    closure_code_cache: V16Mutex<FlatMap<ClosureCacheKey, Arc<CompiledFn>>>,
    closure_cache_len: AtomicUsize,
    dict_epochs: V16Mutex<FlatMap<usize, DictEpochEntry>>,
    verify_tokens: V16Mutex<FlatMap<u64, VerifyToken>>,
    canon: OnceLock<CanonicalBuiltins>,
    watchers: Mutex<Option<(i32, i32, i32)>>,
    watcher_fn_id: AtomicI32,
    watcher_dict_id: AtomicI32,
    enabled: AtomicBool,
    disable_depth: AtomicU64,
    warmup: AtomicU64,
    type_hints: AtomicBool,
    parallel_loops: AtomicBool,
    compile_fuel: AtomicUsize,
    max_code_bytes: AtomicUsize,
    allocator_mode: AtomicU8,
    next_id: AtomicU64,
    trace_compiles: Option<String>,
    trace_lock: Mutex<()>,
    debug_log: bool,
    retired: FnCounters,
    reset_base: [AtomicU64; 3],
    stat_compiled: AtomicU64,
    stat_fn_meta_allocs: AtomicU64,
    stat_unit_allocs: AtomicU64,
    stat_invalidations: AtomicU64,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();

fn engine() -> &'static Engine {
    ENGINE.get_or_init(|| {
        let env = |k| std::env::var(k).ok();
        let fuel = env("V16_MAX_COMPILES")
            .and_then(|s| s.parse().ok())
            .unwrap_or(usize::MAX);
        let debug_log =
            env("V16_DEBUG").is_some_and(|s| !matches!(s.as_str(), "" | "0" | "false" | "False"));
        Engine {
            libm_table: island::system_libm_table(),
            watcher_fn_id: AtomicI32::new(-1),
            watcher_dict_id: AtomicI32::new(-1),
            warmup: AtomicU64::new(1),
            type_hints: AtomicBool::new(true),
            compile_fuel: AtomicUsize::new(fuel),
            max_code_bytes: AtomicUsize::new(usize::MAX),
            next_id: AtomicU64::new(1),
            trace_compiles: env("V16_TRACE_COMPILES").filter(|s| !s.is_empty()),
            debug_log,
            ..Engine::default()
        }
    })
}

fn try_consume_compile_fuel() -> bool {
    let f = &engine().compile_fuel;
    f.load(Ordering::Acquire) == usize::MAX
        || f.try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            (v == usize::MAX).then_some(v).or_else(|| v.checked_sub(1))
        })
        .is_ok()
}

fn pin_live_func<'py>(py: Python<'py>, func: *mut PyObj) -> Bound<'py, PyAny> {
    // SAFETY: `func` is a live Python function object while attached to `py` (`Py_INCREF` only).
    unsafe { Bound::from_borrowed_ptr(py, func) }
}

fn fn_qualname(py: Python<'_>, func: *mut PyObj) -> String {
    assert_unlocked();
    pin_live_func(py, func)
        .getattr("__qualname__")
        .ok()
        .and_then(|o| o.extract::<String>().ok())
        .unwrap_or_else(|| "<fn>".to_owned())
}

fn ensure_canon(py: Python<'_>) -> &'static CanonicalBuiltins {
    let eng = engine();
    if let Some(c) = eng.canon.get() {
        return c;
    }
    assert_unlocked();
    let mut cb = CanonicalBuiltins::default();
    if let Ok(b) = py.import("builtins") {
        cb.abs_fn = b.getattr("abs").ok().map(Bound::unbind);
        if let Ok(fl) = b.getattr("float") {
            if let Ok(fd) = fl.getattr("__dict__") {
                cb.float_fromhex_desc = fd.get_item("fromhex").ok().map(Bound::unbind);
                cb.float_dict = b
                    .getattr("dict")
                    .and_then(|d| d.call1((&fd,)))
                    .ok()
                    .map(Bound::unbind);
            }
            cb.float_fromhex_fn = fl.getattr("fromhex").ok().map(Bound::unbind);
            cb.float_type = Some(fl.unbind());
        }
    }
    if let Ok(m) = py.import("math") {
        cb.math_dict = m.getattr("__dict__").ok().map(Bound::unbind);
        for (i, op) in MATH1_OPS.iter().enumerate() {
            cb.math1_funcs[i] = m.getattr(op.name()).ok().map(Bound::unbind);
        }
        for (i, op) in MATH2_OPS.iter().enumerate() {
            cb.math2_funcs[i] = m.getattr(op.name()).ok().map(Bound::unbind);
        }
        cb.math_mod = Some(m.unbind().into_any());
    }
    eng.canon.get_or_init(|| cb)
}

extern "C" fn code_watcher_cb(cptr: *mut PyObj) {
    ffi_guard!(no_err, (), {
        let ckey = cptr as usize;
        let eng = engine();
        eng.code_status.lock().remove(&ckey);
        if eng.closure_cache_len.load(Ordering::Acquire) > 0 {
            let mut cache = eng.closure_code_cache.lock();
            let stale_keys: Vec<_> = cache
                .iter()
                .filter(|(key, _)| key.0 == ckey)
                .map(|(key, _)| key.clone())
                .collect();
            for key in stale_keys {
                cache.remove(&key);
            }
            eng.closure_cache_len.store(cache.len(), Ordering::Release);
        }
    });
}

fn ensure_watchers() -> Result<(i32, i32), &'static str> {
    let eng = engine();
    let did = eng.watcher_dict_id.load(Ordering::Acquire);
    if did >= 0 {
        return Ok((eng.watcher_fn_id.load(Ordering::Relaxed), did));
    }
    assert_unlocked();
    let mut slot = eng.watchers.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((fn_id, dict_id, _code_id)) = *slot {
        return Ok((fn_id, dict_id));
    }
    match island::register_watchers(func_watcher_cb, dict_watcher_cb, code_watcher_cb) {
        Ok(ids) => {
            *slot = Some(ids);
            eng.watcher_fn_id.store(ids.0, Ordering::Relaxed);
            eng.watcher_dict_id.store(ids.1, Ordering::Release);
            Ok((ids.0, ids.1))
        }
        Err(-1) => Err("failed to register CPython PyDict watcher"),
        Err(-2) => Err("failed to register CPython PyFunction watcher"),
        Err(-3) => Err("failed to register CPython PyCode watcher"),
        Err(_) => Err("failed to register CPython watchers"),
    }
}

fn watch_dict_key(d: *mut PyObj, k: *mut PyObj) -> Result<(Arc<WatchedEpoch>, u64), String> {
    if d.is_null() {
        return Err("null dict to watch".into());
    }
    let (_, dict_id) = ensure_watchers().map_err(str::to_owned)?;
    let dkey = d as usize;
    if !engine().dict_epochs.lock().contains_key(&dkey) && !island::watch_dict(dict_id, d) {
        return Err("failed to watch dict".into());
    }
    let key_kind = island::classify_dict_key(k);
    let mut map = engine().dict_epochs.lock();
    if !map.contains_key(&dkey) {
        map.insert(dkey, DictEpochEntry::default());
    }
    let entry = map.get_mut(&dkey).expect("dict entry");
    let ep = match key_kind {
        DictKeyKind::Ascii(b) => match entry.key_epochs.get(b) {
            Some(ep) => Arc::clone(ep),
            None => {
                let ep = Arc::new(WatchedEpoch::default());
                entry.key_epochs.insert(b.into(), Arc::clone(&ep));
                ep
            }
        },
        DictKeyKind::Wildcard | DictKeyKind::NonAsciiExact => Arc::clone(&entry.all_epoch),
    };
    let snap = ep.load();
    Ok((ep, snap))
}

#[inline]
fn box_result(
    out_bits: &[u64],
    ret_kind: &RetKind,
    func: *mut PyObj,
    args: *const *mut PyObj,
    nargs: usize,
) -> *mut PyObj {
    assert_unlocked();
    // SAFETY: Invoked outside locks with active Python thread state; `PyTuple_SetItem` steals refs.
    unsafe {
        let mk = |bits: u64, ty: ValType| match ty {
            ValType::I64 => ffi::PyLong_FromLongLong(bits as i64),
            ValType::F64 => ffi::PyFloat_FromDouble(f64::from_bits(bits)),
            ValType::Bool => ffi::PyBool_FromLong(std::ffi::c_long::from(bits != 0)),
        };
        let fwd = |idx: usize| -> *mut PyObj {
            if idx < nargs {
                return ffi::Py_NewRef(*args.add(idx));
            }
            let closure = ffi::PyFunction_GetClosure(func);
            if !closure.is_null() && ffi::PyTuple_Check(closure) != 0 {
                let cell_idx = (idx - nargs) as ffi::Py_ssize_t;
                if cell_idx < ffi::PyTuple_Size(closure) {
                    let cell = ffi::PyTuple_GetItem(closure, cell_idx);
                    if !cell.is_null() && ffi::PyCell_Check(cell) != 0 {
                        return ffi::PyCell_Get(cell);
                    }
                }
            }
            ffi::PyErr_SetString(
                ffi::PyExc_RuntimeError,
                c"missing closure cell for forwarded return".as_ptr(),
            );
            ptr::null_mut()
        };
        match ret_kind {
            RetKind::None => ffi::Py_NewRef(ffi::Py_None()),
            RetKind::Scalar(RetSlot::Boxed(ty)) => mk(out_bits[0], *ty),
            RetKind::Scalar(RetSlot::ForwardedParam(idx)) => fwd(usize::from(*idx)),
            RetKind::Scalar(RetSlot::DynamicParam(ty, prov_idx)) => {
                let tag = out_bits[*prov_idx] as i64;
                if tag >= 0 {
                    fwd(tag as usize)
                } else {
                    mk(out_bits[0], *ty)
                }
            }
            RetKind::Scalar(RetSlot::AliasSlot(_)) => unreachable!("alias slot only in tuple"),
            RetKind::Tuple(slots) => {
                let tup = ffi::PyTuple_New(slots.len() as ffi::Py_ssize_t);
                if tup.is_null() {
                    return ptr::null_mut();
                }
                for (i, (&bits, &slot)) in out_bits.iter().zip(slots.iter()).enumerate() {
                    let item = match slot {
                        RetSlot::Boxed(ty) => mk(bits, ty),
                        RetSlot::ForwardedParam(idx) => fwd(usize::from(idx)),
                        RetSlot::DynamicParam(ty, prov_idx) => {
                            let tag = out_bits[prov_idx] as i64;
                            if tag >= 0 {
                                fwd(tag as usize)
                            } else {
                                mk(bits, ty)
                            }
                        }
                        RetSlot::AliasSlot(prev) => {
                            ffi::Py_NewRef(ffi::PyTuple_GetItem(tup, prev as ffi::Py_ssize_t))
                        }
                    };
                    if item.is_null() {
                        ffi::Py_DECREF(tup);
                        return ptr::null_mut();
                    }
                    // `PyTuple_SetItem` steals `item` even on error; decref only `tup`.
                    if ffi::PyTuple_SetItem(tup, i as ffi::Py_ssize_t, item) != 0 {
                        ffi::Py_DECREF(tup);
                        return ptr::null_mut();
                    }
                }
                tup
            }
        }
    }
}

fn compile_to_artifact(
    py: Python<'_>,
    func: *mut PyObj,
    resolve_types: impl FnOnce(usize) -> Result<Vec<ValType>, LiftErr>,
    arch: TargetArch,
    watch: Option<WatchFn>,
) -> Result<(LiftedFn, SigKey, CompiledArtifact, OptStats, bool, u16), LiftErr> {
    if !island::is_main_interpreter() {
        return Err(LiftErr::Structural("subinterpreters unsupported".into()));
    }
    let fi = island::fn_info(py, func)
        .filter(|i| i.is_plain)
        .ok_or_else(|| LiftErr::Structural("non-plain function".into()))?;
    let meta = fi
        .code
        .as_ref()
        .and_then(|c| island::code_meta(py, c.as_ptr()))
        .ok_or_else(|| LiftErr::Structural("code_meta failed".into()))?;
    let mut arg_types = resolve_types(meta.argcount())?;
    if meta.nfreevars() > 0 && arg_types.len() == meta.argcount() {
        let closure_types = island::fn_closure_tags(py, func)
            .ok_or_else(|| LiftErr::UnsupportedArgTypes("unsupported closure cell type".into()))?;
        arg_types.extend(closure_types);
    }
    let mut lifted = lift_function(py, &fi, &meta, &arg_types, ensure_canon(py), watch)?;
    let opt = optimize_graph(&mut lifted.graph);
    lifted.guards_in_loop = guards_in_loops(&lifted.graph) as u64;
    let art = compile_graph(&lifted.graph, arch).map_err(|e| LiftErr::Structural(e.to_string()))?;
    let nargs =
        u16::try_from(meta.argcount()).map_err(|_| LiftErr::Structural("arity overflow".into()))?;
    Ok((
        lifted,
        SigKey::from_types(&arg_types),
        art,
        opt,
        meta.nfreevars() > 0,
        nargs,
    ))
}

fn infer_sample_arg_types(
    sample_args: Option<&Bound<'_, PyTuple>>,
    argcount: usize,
) -> Result<Vec<ValType>, LiftErr> {
    let Some(tup) = sample_args.filter(|t| !t.is_empty()) else {
        return Ok(vec![ValType::I64; argcount]);
    };
    if tup.len() != argcount {
        return Err(LiftErr::Structural("sample_args length mismatch".into()));
    }
    tup.iter()
        .enumerate()
        .map(|(i, o)| match island::unbox_scalar(o.as_ptr()) {
            Some(PyScalar::I64(_)) => Ok(ValType::I64),
            Some(PyScalar::F64(_)) => Ok(ValType::F64),
            Some(PyScalar::Bool(_)) => Ok(ValType::Bool),
            Some(PyScalar::None) | None => Err(LiftErr::Structural(format!("bad sample arg {i}"))),
        })
        .collect()
}

fn require_py_func(obj: &Bound<'_, PyAny>) -> PyResult<*mut PyObj> {
    let raw = obj.as_ptr();
    // SAFETY: `raw` is a live `Bound` Python object pointer.
    if unsafe { ffi::PyFunction_Check(raw) } == 0 {
        return Err(PyTypeError::new_err("expected a Python function"));
    }
    Ok(raw)
}

fn parse_target_arch(arch: Option<&str>) -> PyResult<TargetArch> {
    match arch {
        None => TargetArch::host().map_err(|e| PyValueError::new_err(e.to_string())),
        Some("x86_64" | "x64") => Ok(TargetArch::X86_64),
        Some("arm64" | "aarch64") => Ok(TargetArch::AArch64),
        Some(other) => Err(PyValueError::new_err(format!("unsupported arch {other}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (func, sample_args=None, arch="arm64", type_hints=true))]
pub(crate) fn compile_dry_run<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    sample_args: Option<&Bound<'py, PyTuple>>,
    arch: &str,
    type_hints: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = type_hints;
    let (func_ptr, target) = (require_py_func(func)?, parse_target_arch(Some(arch))?);
    let (ssa, asm_map) = (PyList::empty(py), PyList::empty(py));
    let (mut ok, mut err, mut code_bytes) = (false, String::new(), 0u64);
    let (mut prim_ir, mut intr, mut asm) = (Vec::new(), Vec::new(), Vec::new());
    match compile_to_artifact(
        py,
        func_ptr,
        |n| infer_sample_arg_types(sample_args, n),
        target,
        None,
    ) {
        Err(e) => err = e.message().to_owned(),
        Ok((lifted, _, art, _, _, _)) => {
            ok = true;
            code_bytes = art.code().len() as u64;
            for (iid, inst) in lifted.graph.insts.iter() {
                let op = inst.op.name();
                prim_ir.push(op);
                ssa.append(pydict!(py; "id" => iid.as_u32(), "op" => op))?;
            }
            let spans = art.pc_spans();
            for (byte_off, line) in art.disasm_with_offsets() {
                let row = pydict!(py;
                    "offset" => u64::from(byte_off), "py_line" => 0u64, "asm" => &line
                );
                let idx = spans.partition_point(|&(start, _, _)| start <= byte_off);
                if idx > 0 {
                    let (_, end, node) = spans[idx - 1];
                    if byte_off < end {
                        row.set_item("ssa_id", node)?;
                    }
                }
                asm_map.append(row)?;
                asm.push(line);
            }
            intr = graph_intrinsics(&lifted.graph);
        }
    }
    Ok(pydict!(py;
        "ok" => ok, "error" => err, "code_bytes" => code_bytes, "used_type_hints" => false,
        "flat_ssa" => ssa, "prim_ir" => prim_ir, "reg_alloc" => PyList::empty(py),
        "lowered_intrinsics" => intr, "missed_optimizations" => PyList::empty(py),
        "ir_asm_map" => asm_map, "asm" => asm,
    ))
}

#[pyfunction]
#[pyo3(signature = (func, arch=None))]
pub(crate) fn dry_run<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    arch: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let target = parse_target_arch(arch)?;
    let (_, _, art, _, _, _) = compile_to_artifact(
        py,
        require_py_func(func)?,
        |n| Ok(vec![ValType::I64; n]),
        target,
        None,
    )
    .map_err(|e| PyValueError::new_err(e.message().to_owned()))?;
    Ok(
        pydict!(py; "arch" => target.as_str(), "bytes_len" => art.code().len() as u64, "asm" => art.disasm()),
    )
}

#[inline]
fn is_hook_vc(vc: VectorcallFn) -> bool {
    vc.map(|p| p as usize) == hook_vc().map(|p| p as usize)
}

fn non_hook_vc(vc: VectorcallFn) -> VectorcallFn {
    vc.filter(|&p| !is_hook_vc(Some(p)))
        .or_else(island::fn_stock_vectorcall)
}

#[derive(Clone, Copy)]
struct CallFrame {
    func: *mut PyObj,
    args: *const *mut PyObj,
    nargsf: usize,
    kwnames: *mut PyObj,
}

impl CallFrame {
    #[inline]
    fn call_orig(self, vc: VectorcallFn) -> *mut PyObj {
        assert_unlocked();
        if let Some(f) = vc.or_else(island::fn_stock_vectorcall) {
            // SAFETY: Passes borrowed args/nargsf/kwnames untouched with no extra INCREF.
            unsafe { f(self.func, self.args, self.nargsf, self.kwnames) }
        } else {
            ptr::null_mut()
        }
    }
}

#[cold]
#[inline(never)]
fn finish_non_ok_exit(
    py: Python<'_>,
    cf: CallFrame,
    status: i32,
    counters: Option<&FnCounters>,
    orig_vc: VectorcallFn,
) -> *mut PyObj {
    if let Some(c) = counters {
        c.inc(C_CUTPOINT);
    }
    let safepoint = status == STATUS_SAFEPOINT;
    let _pinned = safepoint.then(|| {
        assert_unlocked();
        let nargs = cf.nargsf & !PY_VECTORCALL_ARGUMENTS_OFFSET;
        let mut refs = Vec::with_capacity(1 + nargs);
        // SAFETY: On native safepoint exit (`kwnames` is null), `cf.func` and `cf.args[..nargs]`
        // are live borrowed `PyObject*` pointers; pinning strong refs prevents UAF if
        // `handle_pending_eval` drops the GIL or executes signal handlers before `call_orig`.
        unsafe {
            if !cf.func.is_null() {
                refs.push(Bound::from_borrowed_ptr(py, cf.func));
            }
            if !cf.args.is_null() {
                for i in 0..nargs {
                    let arg = *cf.args.add(i);
                    if !arg.is_null() {
                        refs.push(Bound::from_borrowed_ptr(py, arg));
                    }
                }
            }
        }
        refs
    });
    if safepoint {
        if island::handle_pending_eval(py) != 0 {
            return ptr::null_mut();
        }
        if let Some(c) = counters {
            c.inc(C_FALLBACK);
        }
    } else if let Some(c) = counters {
        c.inc(C_DEOPT);
        c.inc(C_RESUME);
    }
    let res = cf.call_orig(orig_vc);
    drop(_pinned);
    res
}

fn retire_stale_specs(rec: &mut FnRecord) -> bool {
    let before = rec.specs.len();
    rec.specs.retain(|s| epochs_valid(&s.epoch_checks));
    let dropped = before - rec.specs.len();
    if dropped > 0 {
        engine()
            .stat_invalidations
            .fetch_add(dropped as u64, Ordering::Relaxed);
        island::hot_bump();
    }
    dropped > 0
}

fn escape_json_str(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if c < '\x20' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn trace_compile_unit(seq: u64, qname: &str, code_bytes: usize) {
    let eng = engine();
    if eng.debug_log {
        eprintln!("[v16] compiled #{seq} {qname} ({code_bytes}B)");
    }
    if let Some(path) = eng.trace_compiles.as_deref() {
        let esc = escape_json_str(qname);
        let line =
            format!("{{\"seq\": {seq}, \"qualname\": \"{esc}\", \"code_bytes\": {code_bytes}}}\n");
        let _guard = eng.trace_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

fn build_compiled(
    py: Python<'_>,
    f: *mut PyObj,
    sig: Option<SigKey>,
) -> Result<(Arc<CompiledFn>, String, bool), LiftErr> {
    if !try_consume_compile_fuel() {
        return Err(LiftErr::BudgetExhausted("compile fuel exhausted"));
    }
    let (t0, eng) = (Instant::now(), engine());
    let arch = TargetArch::host().map_err(|e| LiftErr::Structural(e.to_string()))?;
    if let Err(msg) = ensure_watchers() {
        return Err(LiftErr::Structural(msg.into()));
    }
    let (lifted, sig, art, opt, is_closure, nargs) = compile_to_artifact(
        py,
        f,
        |n| Ok(sig.map_or_else(|| vec![ValType::I64; n], |s| s.to_vec())),
        arch,
        Some(watch_dict_key),
    )?;
    if art.code().len() > eng.max_code_bytes.load(Ordering::Acquire) {
        return Err(LiftErr::BudgetExhausted("code exceeds max_code_bytes"));
    }
    let unit = eng
        .pool
        .allocate(art.code(), art.prologue_cfi().cloned(), None)
        .map_err(|e| LiftErr::Structural(e.to_string()))?;
    let comp = CompiledFn {
        unit,
        sig,
        nargs,
        ret_kind: lifted.ret_kind,
        has_safepoint: lifted.has_safepoint,
        epoch_checks: lifted.epoch_checks,
        guards_in_loop: lifted.guards_in_loop,
        guards_hoisted_licm: opt.guards_hoisted_licm as u64,
        prim_nodes_initial: opt.nodes_before as u64,
        frame_bytes: u64::from(art.frame_bytes()),
        spilled_vregs: u64::from(art.spilled_vregs()),
        pc_loc_count: art.pc_locs().len() as u64,
        prim_ir: lifted.graph.insts.values().map(|i| i.op.name()).collect(),
        op_names: lifted.graph.op_names(),
        lowered_intrinsics: graph_intrinsics(&lifted.graph),
        compile_ns: u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
    };
    Ok((Arc::new(comp), fn_qualname(py, f), is_closure))
}

fn record_compile_failure(
    key: usize,
    start_epoch: u64,
    sig: Option<SigKey>,
    err: LiftErr,
    auto: bool,
) -> bool {
    let (veto, in_verify, wait) = {
        let mut reg = engine().registry.lock();
        let Some(r) = reg.get_mut(&key) else {
            return false;
        };
        r.counters.inc(C_FALLBACK);
        let in_v = r.verify_depth > 0;
        if r.fn_epoch != start_epoch {
            return false;
        }
        match err {
            LiftErr::Structural(_)
            | LiftErr::UnsupportedExceptionTable
            | LiftErr::UnsupportedOp => {
                r.uncompilable = true;
                if !r.specs.is_empty() {
                    r.specs.clear();
                    island::hot_bump();
                }
                (true, in_v, None)
            }
            LiftErr::BudgetExhausted(_) => {
                if r.specs.is_empty() {
                    r.uncompilable = true;
                    (true, in_v, None)
                } else {
                    (false, in_v, None)
                }
            }
            LiftErr::UnsupportedArgTypes(_) => {
                if let Some(s) = sig
                    && !r.rejected_sigs.contains(&s)
                    && r.rejected_sigs.len() < MAX_SPECS_PER_FN
                {
                    r.rejected_sigs.push(s);
                }
                let unhook = auto && r.bump_unsupported_miss(false);
                (unhook, in_v, None)
            }
            LiftErr::UnsupportedGlobal { watched_epochs, .. } => {
                r.recompiles = r.recompiles.saturating_add(1);
                if r.recompiles >= MAX_RECOMPILES_PER_FN || watched_epochs.is_empty() {
                    r.uncompilable = true;
                    (true, in_v, None)
                } else {
                    let wait = (is_gil() && !in_v).then(|| (r.fn_id, watched_epochs.clone()));
                    r.blocked_epochs = watched_epochs;
                    (false, in_v, wait)
                }
            }
        }
    };
    !in_verify
        && (veto
            || wait.is_some_and(|(fid, eps)| eps.iter().all(|(e, s)| e.wait_if_eq(*s, (key, fid)))))
}

fn compile_and_install(
    py: Python<'_>,
    func: *mut PyObj,
    start_epoch: u64,
    sig_opt: Option<SigKey>,
    unhook_vc: Option<VectorcallFn>,
) -> Option<(Arc<CompiledFn>, Arc<FnCounters>)> {
    let (key, eng) = (func as usize, engine());
    let (new_c, qname, is_closure) = match build_compiled(py, func, sig_opt.clone()) {
        Ok(pair) => pair,
        Err(err) => {
            if record_compile_failure(key, start_epoch, sig_opt, err, unhook_vc.is_some())
                && let Some(orig_vc) = unhook_vc
            {
                island::fn_set_vectorcall(func, orig_vc);
            }
            return None;
        }
    };
    let (mut installed, code_bytes) = (false, new_c.unit.len());
    let res = if !epochs_valid(&new_c.epoch_checks) {
        eng.stat_invalidations.fetch_add(1, Ordering::Relaxed);
        None
    } else {
        let mut reg = eng.registry.lock();
        reg.get_mut(&key).and_then(|r| {
            if r.uncompilable || r.fn_epoch != start_epoch {
                return None;
            }
            r.qualname.get_or_insert_with(|| qname.clone());
            retire_stale_specs(r);
            let chosen = if let Some(ex) = r.specs.iter().find(|s| s.sig == new_c.sig) {
                Arc::clone(ex)
            } else if r.specs.len() < MAX_SPECS_PER_FN {
                r.blocked_epochs.clear();
                r.rejected_sigs.retain(|s| *s != new_c.sig);
                r.unsupported_misses = 0;
                r.specs.push(Arc::clone(&new_c));
                installed = true;
                new_c
            } else {
                return None;
            };
            Some((chosen, Arc::clone(&r.counters)))
        })
    };
    if let Some((chosen, _)) = &res
        && is_closure
        && eng.enabled.load(Ordering::Acquire)
        && ensure_watchers().is_ok()
        && let Some((ck, gk, bk)) = island::fn_cache_key(py, func)
    {
        let mut cache = eng.closure_code_cache.lock();
        if cache.len() >= 256 {
            let stale: Vec<_> = cache
                .iter()
                .filter(|(_, v)| !epochs_valid(&v.epoch_checks))
                .map(|(k, _)| k.clone())
                .collect();
            for key in stale {
                cache.remove(&key);
            }
            eng.closure_cache_len.store(cache.len(), Ordering::Release);
        }
        if cache.len() < 256 {
            cache.insert((ck, gk, bk, chosen.sig.clone()), Arc::clone(chosen));
            eng.closure_cache_len.store(cache.len(), Ordering::Release);
        }
    }
    if installed {
        let seq = eng.stat_compiled.fetch_add(1, Ordering::Relaxed) + 1;
        eng.stat_unit_allocs.fetch_add(1, Ordering::Relaxed);
        trace_compile_unit(seq, &qname, code_bytes);
    } else if res.is_none()
        && unhook_vc.is_some()
        && let Some(r) = eng.registry.lock().get(&key)
    {
        r.counters.inc(C_FALLBACK);
    }
    res
}

#[cold]
#[inline(never)]
fn dispatch_slow(
    py: Python<'_>,
    cf: CallFrame,
    sig: Option<SigKey>,
    observed: bool,
    raw: &[u64],
    nargs: usize,
    explicit: bool,
) -> *mut PyObj {
    if !island::is_main_interpreter() {
        return cf.call_orig(island::fn_stock_vectorcall());
    }
    let (key, eng) = (cf.func as usize, engine());
    let paused = eng.disable_depth.load(Ordering::Acquire) != 0;
    let enabled = eng.enabled.load(Ordering::Acquire);
    let cached_closure = if !explicit
        && !observed
        && !paused
        && enabled
        && let Some(ref s) = sig
        && usize::from(s.arity) > nargs
        && let Some((ck, gk, bk)) = island::fn_cache_key(py, cf.func)
    {
        let mut cache = eng.closure_code_cache.lock();
        let cache_key = (ck, gk, bk, s.clone());
        match cache.get(&cache_key) {
            Some(c) if epochs_valid(&c.epoch_checks) => Some(Arc::clone(c)),
            Some(_) => {
                cache.remove(&cache_key);
                eng.closure_cache_len.store(cache.len(), Ordering::Release);
                None
            }
            None => None,
        }
    } else {
        None
    };
    let (found, compile_args, orig_vc, restore) = {
        let mut reg = eng.registry.lock();
        if let Some(rec) = reg.get_mut(&key) {
            let orig = if explicit {
                non_hook_vc(rec.orig_vc)
            } else {
                rec.orig_vc
            };
            if paused {
                (None, None, orig, false)
            } else if !explicit && !enabled && rec.verify_depth == 0 {
                (None, None, orig, is_gil())
            } else if observed {
                if !rec.specs.is_empty() {
                    rec.counters.inc(C_FALLBACK);
                }
                (None, None, orig, false)
            } else if !explicit
                && (rec.uncompilable
                    || (rec.specs.is_empty() && rec.unsupported_misses >= MAX_UNSUPPORTED_MISSES))
            {
                (None, None, orig, rec.verify_depth == 0)
            } else if let Some(s) = sig.clone().filter(|_| !retire_stale_specs(rec)) {
                if let Some(comp) = rec.specs.iter().find(|c| c.sig == s) {
                    (
                        Some((Arc::clone(comp), Arc::clone(&rec.counters))),
                        None,
                        orig,
                        false,
                    )
                } else if let Some(cached) = cached_closure.as_ref()
                    && !rec.is_blocked()
                    && rec.specs.len() < MAX_SPECS_PER_FN
                {
                    rec.specs.push(Arc::clone(cached));
                    (
                        Some((Arc::clone(cached), Arc::clone(&rec.counters))),
                        None,
                        orig,
                        false,
                    )
                } else if !explicit {
                    rec.hits += 1;
                    let warm = rec.hits >= eng.warmup.load(Ordering::Acquire)
                        || !rec.specs.is_empty()
                        || rec.verify_depth > 0;
                    if !warm {
                        (None, None, orig, false)
                    } else if !rec.is_blocked()
                        && !rec.rejected_sigs.contains(&s)
                        && rec.specs.len() < MAX_SPECS_PER_FN
                        && rec.recompiles < MAX_RECOMPILES_PER_FN
                    {
                        rec.blocked_epochs.clear();
                        (None, Some((s, rec.fn_epoch)), orig, false)
                    } else {
                        rec.counters.inc(C_FALLBACK);
                        let restore = rec.rejected_sigs.contains(&s)
                            && !rec.is_blocked()
                            && rec.bump_unsupported_miss(false);
                        (None, None, orig, restore)
                    }
                } else {
                    rec.counters.inc(C_FALLBACK);
                    (None, None, orig, false)
                }
            } else {
                rec.counters.inc(C_FALLBACK);
                let restore = sig.is_none() && rec.bump_unsupported_miss(explicit);
                (None, None, orig, restore)
            }
        } else {
            (None, None, island::fn_stock_vectorcall(), false)
        }
    };
    let (comp, counters) = match (found, compile_args) {
        (Some(pair), _) => pair,
        (None, Some((s, ep))) => {
            let Some(pair) = compile_and_install(py, cf.func, ep, Some(s), Some(orig_vc)) else {
                return cf.call_orig(orig_vc);
            };
            pair
        }
        (None, None) => {
            if restore {
                island::fn_set_vectorcall(cf.func, orig_vc);
            }
            return cf.call_orig(orig_vc);
        }
    };

    let guard = comp.unit.guard();
    let entry_addr = guard.rx_ptr() as usize;
    if !explicit && is_gil() {
        hot_put_compiled(key, &comp, entry_addr, &counters);
    }
    let (eb_ptr, clean_val) = if comp.has_safepoint {
        let Some(snap) = island::eval_breaker_snapshot(py) else {
            counters.inc(C_FALLBACK);
            return cf.call_orig(orig_vc);
        };
        snap
    } else {
        (ptr::null(), 0)
    };
    let rt = JitRuntime {
        eval_breaker_ptr: eb_ptr,
        clean_eval_breaker: clean_val,
        libm_table: &raw const eng.libm_table,
    };
    let mut stack_out = [0u64; 8];
    let mut heap_out;
    let out_len = comp.ret_kind.out_len();
    let out_slice: &mut [u64] = if out_len <= 8 {
        &mut stack_out[..out_len]
    } else {
        heap_out = vec![0u64; out_len];
        &mut heap_out
    };
    // SAFETY: `guard` pins the live sealed RX `CodeUnit` matching the `JitRuntime` C ABI.
    let entry: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(entry_addr) };
    let status = entry(raw.as_ptr(), &rt, out_slice.as_mut_ptr());
    let _ = guard;
    if status == STATUS_OK {
        counters.inc(C_NATIVE);
        box_result(out_slice, &comp.ret_kind, cf.func, cf.args, nargs)
    } else {
        finish_non_ok_exit(py, cf, status, Some(&counters), orig_vc)
    }
}

fn dispatch_closure(
    py: Python<'_>,
    cf: CallFrame,
    nargs: usize,
    explicit: bool,
) -> Option<*mut PyObj> {
    if !is_gil() {
        return None;
    }
    let (mut raw, mut tags) = ([0u64; 32], [0u8; 32]);
    let (status, total) = island::enter_closure_wide(cf.func, cf.args, nargs, &mut raw, &mut tags);
    if status == island::ENTER_NEED_BUF {
        let (mut wide_raw, mut wide_tags) = (vec![0u64; total], vec![0u8; total]);
        let (retry_status, wide_total) =
            island::enter_closure_wide(cf.func, cf.args, nargs, &mut wide_raw, &mut wide_tags);
        if retry_status != island::ENTER_OK || wide_total > wide_raw.len() {
            return None;
        }
        return Some(dispatch_slow(
            py,
            cf,
            SigKey::from_tags(&wide_tags[..wide_total]),
            false,
            &wide_raw[..wide_total],
            nargs,
            explicit,
        ));
    }
    if total > 32 {
        return None;
    }
    match status {
        island::ENTER_OK => Some(dispatch_slow(
            py,
            cf,
            SigKey::from_tags(&tags[..total]),
            false,
            &raw[..total],
            nargs,
            explicit,
        )),
        island::ENTER_OBSERVED => Some(dispatch_slow(
            py,
            cf,
            None,
            true,
            &raw[..total],
            nargs,
            explicit,
        )),
        _ => None,
    }
}

fn dispatch_wide(
    py: Python<'_>,
    cf: CallFrame,
    nargs: usize,
    explicit: bool,
    raw: &mut [u64],
    tags: &mut [u8],
) -> *mut PyObj {
    let (sig, observed) = match island::enter_wide(cf.func, cf.args, raw, tags) {
        island::ENTER_OK => (SigKey::from_tags(tags), false),
        island::ENTER_OBSERVED => (None, true),
        island::ENTER_NOT_PLAIN => {
            if cf.kwnames.is_null()
                && let Some(result) = dispatch_closure(py, cf, nargs, explicit)
            {
                return result;
            }
            (None, false)
        }
        _ => (None, false),
    };
    dispatch_slow(py, cf, sig, observed, raw, nargs, explicit)
}

fn dispatch_enter(py: Python<'_>, cf: CallFrame, nargs: usize, explicit: bool) -> *mut PyObj {
    if (!cf.kwnames.is_null() || nargs > usize::from(u16::MAX)) && nargs > 8 {
        return dispatch_slow(py, cf, None, false, &[], nargs, explicit);
    }
    if nargs > 8 {
        if nargs <= 32 {
            let (mut raw, mut tags) = ([0u64; 32], [0u8; 32]);
            return dispatch_wide(
                py,
                cf,
                nargs,
                explicit,
                &mut raw[..nargs],
                &mut tags[..nargs],
            );
        }
        let (mut raw, mut tags) = (vec![0u64; nargs], vec![0u8; nargs]);
        return dispatch_wide(py, cf, nargs, explicit, &mut raw, &mut tags);
    }

    let (mut raw, mut sig_bits) = ([0u64; 8], 0u16);
    let (sig, observed) = if cf.kwnames.is_null() {
        match island::enter_fast(cf.func, cf.args, nargs, &mut raw, &mut sig_bits) {
            island::ENTER_OK => (
                Some(SigKey {
                    arity: nargs as u16,
                    inline_tags: u64::from(sig_bits),
                    overflow: None,
                }),
                false,
            ),
            island::ENTER_OBSERVED => (None, true),
            island::ENTER_NOT_PLAIN => {
                if let Some(result) = dispatch_closure(py, cf, nargs, explicit) {
                    return result;
                }
                (None, false)
            }
            _ => (None, false),
        }
    } else {
        (None, false)
    };
    dispatch_slow(py, cf, sig, observed, &raw, nargs, explicit)
}

extern "C" fn vectorcall_slow(
    func: *mut PyObj,
    args: *const *mut PyObj,
    nargsf: usize,
    kwnames: *mut PyObj,
    hot_status: i32,
) -> *mut PyObj {
    ffi_guard!(ptr::null_mut(), {
        // SAFETY: CPython guarantees an active Python thread state on vectorcall entry.
        let py = unsafe { Python::assume_attached() };
        let cf = CallFrame {
            func,
            args,
            nargsf,
            kwnames,
        };
        if hot_status != 0 {
            let rec = engine()
                .registry
                .lock()
                .get(&(func as usize))
                .map(|r| (Arc::clone(&r.counters), r.orig_vc));
            let (cnt, orig_vc) = match rec {
                Some((c, vc)) => (Some(c), vc),
                None => (None, island::fn_stock_vectorcall()),
            };
            return finish_non_ok_exit(py, cf, hot_status, cnt.as_deref(), orig_vc);
        }
        dispatch_enter(py, cf, nargsf & !PY_VECTORCALL_ARGUMENTS_OFFSET, false)
    })
}

fn get_or_insert_record<R>(
    key: usize,
    orig_vc: VectorcallFn,
    f: impl FnOnce(&mut FnRecord, bool) -> R,
) -> R {
    let eng = engine();
    let mut reg = eng.registry.lock();
    let ins = !reg.contains_key(&key);
    if ins {
        let fn_id = eng.next_id.fetch_add(1, Ordering::Relaxed);
        eng.stat_fn_meta_allocs.fetch_add(1, Ordering::Relaxed);
        reg.insert(
            key,
            FnRecord {
                fn_id,
                orig_vc,
                ..FnRecord::default()
            },
        );
    }
    f(reg.get_mut(&key).expect("record"), ins)
}

fn hot_put_compiled(key: usize, comp: &CompiledFn, entry_addr: usize, counters: &Arc<FnCounters>) {
    if usize::from(comp.sig.arity) > 32 || comp.nargs > 32 || !is_gil() {
        return;
    }
    let is_plain_no_closure = usize::from(comp.sig.arity) == usize::from(comp.nargs);
    let ret_spec: Option<(u16, u8)> = match &comp.ret_kind {
        RetKind::Scalar(RetSlot::Boxed(ty)) => Some((u16::from(val_type_tag(*ty)), 1)),
        RetKind::Scalar(RetSlot::DynamicParam(ty, 1)) if is_plain_no_closure => {
            Some((u16::from(val_type_tag(*ty)), 0xFF))
        }
        RetKind::Scalar(RetSlot::ForwardedParam(idx)) if *idx < comp.nargs => Some((*idx, 0xFE)),
        RetKind::Tuple(slots) if (2..=8).contains(&slots.len()) => {
            let mut tags = 0u16;
            let mut ok = true;
            for (i, slot) in slots.iter().enumerate() {
                match *slot {
                    RetSlot::Boxed(ty) => tags |= u16::from(val_type_tag(ty)) << (2 * i),
                    RetSlot::ForwardedParam(_)
                    | RetSlot::DynamicParam(..)
                    | RetSlot::AliasSlot(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            ok.then_some((tags, slots.len() as u8))
        }
        RetKind::Scalar(_) | RetKind::Tuple(_) | RetKind::None => None,
    };
    if let Some((ret_tags, ret_arity)) = ret_spec {
        let sp_nargs = u8::from(comp.has_safepoint) | ((comp.nargs as u8) << 1);
        island::hot_put(
            key,
            (comp.sig.inline_tags, comp.sig.arity as u8),
            entry_addr,
            Arc::as_ptr(counters).cast(),
            (ret_tags, ret_arity),
            sp_nargs,
        );
    }
}

fn attach_function(py: Python<'_>, func: *mut PyObj) {
    if !island::is_main_interpreter() || ensure_watchers().is_err() {
        return;
    }
    let eng = engine();
    if is_gil()
        && let Some((ck, gk, bk, is_plain)) = island::fn_cache_key_plain(py, func)
        && let Some(&is_cand) = eng.code_status.lock().get(&ck)
    {
        if !is_cand || !is_plain {
            return;
        }
        let cur = island::fn_get_vectorcall(func);
        if is_hook_vc(cur) {
            return;
        }
        let pre_specs: Vec<Arc<CompiledFn>> = if eng.closure_cache_len.load(Ordering::Acquire) > 0 {
            let cache = eng.closure_code_cache.lock();
            cache
                .iter()
                .filter(|(k, v)| {
                    k.0 == ck && k.1 == gk && k.2 == bk && epochs_valid(&v.epoch_checks)
                })
                .take(MAX_SPECS_PER_FN)
                .map(|(_, v)| Arc::clone(v))
                .collect()
        } else {
            Vec::new()
        };
        let orig = cur.or_else(island::fn_stock_vectorcall);
        let key = func as usize;
        let pre_hot = get_or_insert_record(key, orig, |r, _| {
            if !r.can_hook() {
                return None;
            }
            if r.specs.is_empty() && !pre_specs.is_empty() {
                r.specs.extend(pre_specs.iter().cloned());
                return Some((Arc::clone(&r.counters), pre_specs));
            }
            Some((Arc::clone(&r.counters), Vec::new()))
        });
        if let Some((counters, adopted)) = pre_hot {
            if !adopted.is_empty() && eng.disable_depth.load(Ordering::Acquire) == 0 {
                for comp in &adopted {
                    let guard = comp.unit.guard();
                    hot_put_compiled(key, comp, guard.rx_ptr() as usize, &counters);
                }
            }
            island::fn_set_vectorcall(func, hook_vc());
        }
        return;
    }
    let Some(fi) = island::fn_info(py, func) else {
        return;
    };
    let ck_opt = fi.code.as_ref().map(|c| c.as_ptr() as usize);
    if !is_gil()
        && let Some(ck) = ck_opt
        && eng.code_status.lock().get(&ck) == Some(&false)
    {
        return;
    }
    let Some(meta) = fi
        .code
        .as_ref()
        .and_then(|c| island::code_meta(py, c.as_ptr()))
    else {
        return;
    };
    if fi.has_exception_table != 0
        || !is_scalar_candidate(&meta)
        || (!is_gil() && meta.nfreevars() != 0)
    {
        if let Some(ck) = ck_opt {
            let mut st = eng.code_status.lock();
            if st.len() < 4096 {
                st.insert(ck, false);
            }
        }
        return;
    }
    if is_gil()
        && meta.nfreevars() > 0
        && let Some(ck) = ck_opt
    {
        let mut st = eng.code_status.lock();
        if st.len() < 4096 {
            st.insert(ck, true);
        }
    }
    if !fi.is_plain {
        return;
    }
    let cur = island::fn_get_vectorcall(func);
    if is_hook_vc(cur) {
        return;
    }
    let orig = cur.or_else(island::fn_stock_vectorcall);
    if get_or_insert_record(func as usize, orig, |r, _| r.can_hook()) {
        island::fn_set_vectorcall(func, hook_vc());
    }
}

extern "C" fn func_watcher_cb(event: u32, fptr: *mut PyObj) {
    ffi_guard!(no_err, (), {
        let (key, eng) = (fptr as usize, engine());
        match event {
            island::FUNC_EV_CREATE if eng.enabled.load(Ordering::Acquire) => {
                // SAFETY: CPython invokes function watcher while attached to the thread state.
                attach_function(unsafe { Python::assume_attached() }, fptr);
            }
            island::FUNC_EV_DESTROY => {
                let rem = eng.registry.lock().remove(&key);
                if let Some(ref r) = rem {
                    r.counters.merge_into(&eng.retired);
                    for s in &r.specs {
                        if usize::from(s.sig.arity) <= 32 {
                            island::hot_evict_slot(key, (s.sig.inline_tags, s.sig.arity as u8));
                        }
                    }
                }
                drop(rem);
            }
            island::FUNC_EV_INVALIDATE => {
                let restore = eng.registry.lock().get_mut(&key).map(|r| {
                    r.fn_epoch = r.fn_epoch.wrapping_add(1);
                    if !r.specs.is_empty() {
                        eng.stat_invalidations
                            .fetch_add(r.specs.len() as u64, Ordering::Relaxed);
                        r.specs.clear();
                    }
                    r.blocked_epochs.clear();
                    r.rejected_sigs.clear();
                    r.unsupported_misses = 0;
                    r.uncompilable = true;
                    r.orig_vc
                });
                island::hot_bump();
                if let Some(orig_vc) = restore {
                    island::fn_set_vectorcall(fptr, orig_vc);
                }
            }
            _ => {}
        }
    })
}

extern "C" fn dict_watcher_cb(event: u32, dict: *mut PyObj, key_obj: *mut PyObj) {
    ffi_guard!(no_err, (), {
        let (dkey, eng, mut waiters) = (dict as usize, engine(), Vec::new());
        let bumped = if event == island::DICT_EV_DEALLOCATED {
            eng.dict_epochs.lock().remove(&dkey).is_some_and(|e| {
                e.bump_all(&mut waiters);
                true
            })
        } else {
            let kind = island::classify_dict_key(key_obj);
            eng.dict_epochs
                .lock()
                .get(&dkey)
                .is_some_and(|entry| match kind {
                    DictKeyKind::Ascii(bytes) => entry.key_epochs.get(bytes).is_some_and(|ep| {
                        waiters.extend(ep.bump());
                        true
                    }),
                    DictKeyKind::Wildcard | DictKeyKind::NonAsciiExact => {
                        entry.bump_all(&mut waiters);
                        true
                    }
                })
        };
        if bumped {
            island::hot_bump();
        }
        if !waiters.is_empty() && is_gil() && eng.enabled.load(Ordering::Acquire) {
            let to_rehook: Vec<_> = {
                let mut reg = eng.registry.lock();
                waiters
                    .into_iter()
                    .filter_map(|(fk, fid)| {
                        let r = reg.get_mut(&fk)?;
                        (r.fn_id == fid && !r.uncompilable).then(|| {
                            r.blocked_epochs.clear();
                            (fk, hook_vc())
                        })
                    })
                    .collect()
            };
            apply_vectorcalls(to_rehook);
        }
    })
}

#[pyfunction]
#[pyo3(signature = (warmup=1, type_hints=true, parallel_loops=false, caller_globals=None))]
pub(crate) fn enable(
    py: Python<'_>,
    warmup: u64,
    type_hints: bool,
    parallel_loops: bool,
    caller_globals: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    if !island::is_main_interpreter() {
        return Ok(());
    }
    if let Err(msg) = ensure_watchers() {
        return Err(PyRuntimeError::new_err(msg));
    }
    ensure_canon(py);
    let eng = engine();
    eng.warmup.store(warmup.max(1), Ordering::Release);
    eng.type_hints.store(type_hints, Ordering::Release);
    eng.parallel_loops.store(parallel_loops, Ordering::Release);
    eng.enabled.store(true, Ordering::Release);

    if is_gil() {
        let rehook: Vec<_> = eng
            .registry
            .lock()
            .iter_mut()
            .filter_map(|(&k, r)| {
                if !r.is_blocked() {
                    r.blocked_epochs.clear();
                }
                r.can_hook().then_some((k, hook_vc()))
            })
            .collect();
        apply_vectorcalls(rehook);
    }
    let cg = caller_globals.map_or(ptr::null_mut(), Bound::as_ptr);
    if let Some(fns) = island::collect_live_functions(py, cg) {
        fns.iter().for_each(|f| attach_function(py, f.as_ptr()));
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn disable() {
    let eng = engine();
    eng.enabled.store(false, Ordering::Release);
    eng.code_status.lock().clear();
    eng.closure_code_cache.lock().clear();
    eng.closure_cache_len.store(0, Ordering::Release);
    island::hot_bump();
    if is_gil() {
        let r: Vec<_> = engine()
            .registry
            .lock()
            .iter()
            .map(|(&k, r)| (k, r.orig_vc))
            .collect();
        apply_vectorcalls(r);
    }
}

#[pyfunction]
pub(crate) fn is_enabled() -> bool {
    let eng = engine();
    eng.enabled.load(Ordering::Acquire) && eng.disable_depth.load(Ordering::Acquire) == 0
}

#[pyfunction]
pub(crate) fn _enter_disabled() {
    engine().disable_depth.fetch_add(1, Ordering::AcqRel);
    island::hot_bump();
}

#[pyfunction]
pub(crate) fn _exit_disabled() {
    let _ = engine()
        .disable_depth
        .try_update(Ordering::AcqRel, Ordering::Acquire, |d| d.checked_sub(1));
}

#[pyfunction]
pub(crate) fn _begin_verify(py: Python<'_>, func: &Bound<'_, PyAny>) -> PyResult<u64> {
    let fptr = require_py_func(func)?;
    if !island::is_main_interpreter() {
        return Ok(0);
    }
    ensure_canon(py);
    if let Err(msg) = ensure_watchers() {
        return Err(PyRuntimeError::new_err(msg));
    }
    let (key, prev_vc, is_cand) = (
        fptr as usize,
        island::fn_get_vectorcall(fptr),
        island::fn_info(py, fptr).is_some_and(|fi| {
            fi.is_plain
                && fi.has_exception_table == 0
                && fi
                    .code
                    .as_ref()
                    .and_then(|c| island::code_meta(py, c.as_ptr()))
                    .is_some_and(|m| is_scalar_candidate(&m))
        }),
    );
    let (had_rec, prev_u) = get_or_insert_record(key, non_hook_vc(prev_vc), |r, ins| {
        let prev_u = if ins { !is_cand } else { r.uncompilable };
        r.verify_depth = r.verify_depth.saturating_add(1);
        r.uncompilable = !is_cand && (ins || r.uncompilable);
        (!ins, prev_u)
    });
    if is_cand {
        island::fn_set_vectorcall(fptr, hook_vc());
    }
    let tok = engine().next_id.fetch_add(1, Ordering::Relaxed);
    engine()
        .verify_tokens
        .lock()
        .insert(tok, VerifyToken(key, prev_vc, had_rec, prev_u));
    Ok(tok)
}

#[pyfunction]
pub(crate) fn _end_verify(func: &Bound<'_, PyAny>, token: u64) -> PyResult<()> {
    let fptr = require_py_func(func)?;
    let eng = engine();
    let Some(VerifyToken(fk, prev_vc, had_rec, prev_u)) = eng
        .verify_tokens
        .lock()
        .remove(&token)
        .filter(|t| t.0 == fptr as usize)
    else {
        return Ok(());
    };
    let enabled = eng.enabled.load(Ordering::Acquire);
    let restore_vc = {
        let mut reg = eng.registry.lock();
        if let Some(r) = reg.get_mut(&fk) {
            r.verify_depth = r.verify_depth.saturating_sub(1);
            if r.verify_depth == 0 {
                r.uncompilable |= prev_u;
                let keep_hook = enabled && r.can_hook();
                let vc = if keep_hook { hook_vc() } else { r.orig_vc };
                if !had_rec
                    && !enabled
                    && let Some(rem) = reg.remove(&fk)
                {
                    rem.counters.merge_into(&eng.retired);
                }
                vc
            } else if !r.uncompilable {
                hook_vc()
            } else {
                r.orig_vc
            }
        } else {
            non_hook_vc(prev_vc)
        }
    };
    island::hot_bump();
    island::fn_set_vectorcall(fptr, restore_vc);
    Ok(())
}

fn compile_raw(py: Python<'_>, func: *mut PyObj) -> bool {
    if !island::is_main_interpreter() {
        return false;
    }
    if ensure_watchers().is_err() {
        return false;
    }
    let orig = non_hook_vc(island::fn_get_vectorcall(func));
    let (start_epoch, ready, blocked) = get_or_insert_record(func as usize, orig, |r, _| {
        retire_stale_specs(r);
        (r.fn_epoch, !r.specs.is_empty(), r.uncompilable)
    });
    if ready || blocked {
        return ready;
    }
    compile_and_install(py, func, start_epoch, None, None).is_some()
}

#[pyfunction]
pub(crate) fn compile(py: Python<'_>, func: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(compile_raw(py, require_py_func(func)?))
}

#[pyfunction]
#[pyo3(signature = (func, *args))]
pub(crate) fn call<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let fptr = require_py_func(func)?;
    let raw_args: Vec<_> = args.iter().map(|o| o.as_ptr()).collect();
    let cf = CallFrame {
        func: fptr,
        args: raw_args.as_ptr(),
        nargsf: raw_args.len(),
        kwnames: ptr::null_mut(),
    };
    if engine().disable_depth.load(Ordering::Acquire) == 0
        && engine()
            .registry
            .lock()
            .get(&(fptr as usize))
            .is_none_or(|r| r.specs.is_empty() && !r.uncompilable)
    {
        let _ = compile_raw(py, fptr);
    }
    let out = dispatch_enter(py, cf, raw_args.len(), true);
    if out.is_null() {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `out` is a newly owned strong reference returned by `enter_and_dispatch`.
    Ok(unsafe { Bound::from_owned_ptr(py, out) })
}

#[pyfunction]
pub(crate) fn inspect<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let fptr = require_py_func(func)?;
    let vectorcall_bound = is_hook_vc(island::fn_get_vectorcall(fptr));
    let (specs, [nat, deopt, fb, cuts, res], recompiles) =
        engine().registry.lock().get(&(fptr as usize)).map_or_else(
            || (Vec::new(), [0; 5], 0u64),
            |r| (r.specs.clone(), r.counters.load_all(), r.recompiles as u64),
        );
    let head = specs.first();
    let guards_in_loop = head.map_or(0, |c| c.guards_in_loop);
    let prim_nodes = head.map_or(0, |c| c.prim_ir.len()) as u64;
    let hot_bytes: u64 = specs.iter().map(|s| s.unit.len() as u64).sum();
    let mut supported_ops = PRIM_OP_NAMES.to_vec();
    supported_ops.extend(["Return", "ReturnTuple"]);
    let cm = pydict!(py;
        "compile_ns" => head.map_or(0, |c| c.compile_ns),
        "prim_nodes_initial" => head.map_or(0, |c| c.prim_nodes_initial),
        "prim_nodes_final" => prim_nodes,
        "guards_in_loop" => guards_in_loop,
        "guards_hoisted_licm" => head.map_or(0, |c| c.guards_hoisted_licm),
        "hot_code_bytes" => hot_bytes,
        "frame_bytes" => head.map_or(0, |c| c.frame_bytes),
        "spilled_vregs" => head.map_or(0, |c| c.spilled_vregs),
        "pc_loc_count" => head.map_or(0, |c| c.pc_loc_count),
        "cutpoint_hits" => cuts, "resume_steps" => res,
        "strip_mode" => "none", "recompile_epoch" => recompiles,
    );
    for k in ZERO_METRICS.split(' ') {
        cm.set_item(k, 0u64)?;
    }
    let entries = PyList::empty(py);
    for s in &specs {
        let ptys: Vec<_> = s.sig.to_vec().into_iter().map(ValType::name).collect();
        entries.append(pydict!(py; "param_types" => ptys, "code_bytes" => s.unit.len() as u64, "active" => epochs_valid(&s.epoch_checks)))?;
    }
    Ok(pydict!(py;
        "schema" => "v16.inspect.v2", "compiled" => !specs.is_empty(),
        "active" => specs.iter().any(|s| epochs_valid(&s.epoch_checks)),
        "vectorcall_bound" => vectorcall_bound, "compile_metrics" => cm,
        "native_ok_returns" => nat, "deopt_exits" => deopt, "stock_fallbacks" => fb,
        "native_calls" => nat, "bailout_calls" => deopt, "guards_in_loop" => guards_in_loop,
        "prim_ir" => head.map_or(&[][..], |c| &c.prim_ir),
        "op_names" => head.map_or(&[][..], |c| &c.op_names),
        "supported_ops" => supported_ops,
        "lowered_intrinsics" => head.map_or(&[][..], |c| &c.lowered_intrinsics),
        "entries" => entries,
        "deps" => pydict!(py; "watched_epochs" => head.map_or(0, |c| c.epoch_checks.len()) as u64),
    ))
}

fn units_to_pylist<'py>(
    py: Python<'py>,
    limit: Option<usize>,
    include_specs: bool,
) -> PyResult<Bound<'py, PyList>> {
    let mut rows: Vec<_> = engine()
        .registry
        .lock()
        .iter()
        .filter_map(|(&fk, r)| {
            let [nat, de, fb, _, _] = r.counters.load_all();
            let keep = if include_specs {
                !r.specs.is_empty()
            } else {
                de + fb > 0
            };
            keep.then(|| {
                let live =
                    (r.qualname.is_none() && is_gil()).then(|| pin_live_func(py, fk as *mut PyObj));
                (
                    r.qualname.clone(),
                    live,
                    r.specs.len() as u64,
                    r.code_bytes() as u64,
                    nat,
                    de,
                    fb,
                )
            })
        })
        .collect();
    if let Some(lim) = limit {
        rows.sort_by_key(|u| std::cmp::Reverse(u.5 + u.6));
        rows.truncate(lim);
    }
    let list = PyList::empty(py);
    for (qn, live, specs, bytes, native, de, fb) in rows {
        let resolved = qn.or_else(|| {
            live.and_then(|obj| {
                obj.getattr("__qualname__")
                    .ok()
                    .and_then(|o| o.extract::<String>().ok())
            })
        });
        let d = pydict!(py;
            "qualname" => resolved.as_deref().unwrap_or("<fn>"), "code_bytes" => bytes,
            "native_ok_returns" => native, "deopt_exits" => de, "stock_fallbacks" => fb,
        );
        if include_specs {
            d.set_item("specs", specs)?;
        }
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
pub(crate) fn compiled_units<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    units_to_pylist(py, None, true)
}

#[pyfunction]
#[pyo3(signature = (limit=15))]
pub(crate) fn top_bailouts<'py>(py: Python<'py>, limit: usize) -> PyResult<Bound<'py, PyList>> {
    units_to_pylist(py, Some(limit), false)
}

#[pyfunction]
pub(crate) fn memory_report<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let eng = engine();
    let ps = eng.pool.stats();
    let (tracked, bytes) = {
        let mut seen: stria::FlatSet<usize> = stria::FlatSet::new();
        let mut total = 0usize;
        let tracked = {
            let reg = eng.registry.lock();
            for (_, r) in reg.iter() {
                for s in &r.specs {
                    if seen.insert(Arc::as_ptr(s) as usize) {
                        total += s.unit.len();
                    }
                }
            }
            reg.len() as u64
        };
        let cache = eng.closure_code_cache.lock();
        for (_, s) in cache.iter() {
            if seen.insert(Arc::as_ptr(s) as usize) {
                total += s.unit.len();
            }
        }
        (tracked, total as u64)
    };
    let mode = if eng.allocator_mode.load(Ordering::Acquire) == 0 {
        "auto"
    } else {
        "wx"
    };
    Ok(pydict!(py;
        "active_units" => ps.active_units, "reclaimed_units" => ps.reclaimed_units,
        "live_syms" => ps.live_syms as u64, "code_bytes" => bytes, "tracked_functions" => tracked,
        "allocator_mode" => mode, "type_hints" => eng.type_hints.load(Ordering::Acquire),
        "parallel_loops" => eng.parallel_loops.load(Ordering::Acquire),
    ))
}

#[pyfunction]
#[pyo3(signature = (reset=false))]
pub(crate) fn stats<'py>(py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
    let eng = engine();
    let rd = |a: &AtomicU64, v| {
        if reset {
            a.swap(v, Ordering::Relaxed)
        } else {
            a.load(Ordering::Relaxed)
        }
    };
    let (tracked, guards_in_loop, [native, cuts, res]) = {
        let reg = eng.registry.lock();
        let tot = [C_NATIVE, C_CUTPOINT, C_RESUME].map(|ci| {
            eng.retired.get(ci) + reg.iter().map(|(_, r)| r.counters.get(ci)).sum::<u64>()
        });
        let guards: u64 = reg
            .iter()
            .flat_map(|(_, r)| r.specs.iter())
            .map(|s| s.guards_in_loop)
            .sum();
        let vals = std::array::from_fn(|k| tot[k].saturating_sub(rd(&eng.reset_base[k], tot[k])));
        (reg.len() as u64, guards, vals)
    };
    let compiled = rd(&eng.stat_compiled, 0);
    let unit_reclaims = eng.pool.stats().reclaimed_units;
    Ok(pydict!(py;
        "compiled_functions" => compiled, "compiled_fns" => compiled,
        "tracked_functions" => tracked, "fn_meta_allocs" => rd(&eng.stat_fn_meta_allocs, 0),
        "unit_allocs" => rd(&eng.stat_unit_allocs, 0), "unit_reclaims" => unit_reclaims,
        "native_calls" => native,
        "bailout_calls" => cuts, "cutpoint_hits" => cuts, "resume_steps" => res,
        "guards_in_loop" => guards_in_loop, "rc_ops_survived" => 0u64,
        "virt_commits_emitted" => 0u64, "recompile_epoch" => 0u64, "core_island" => true,
        "watcher_invalidations" => rd(&eng.stat_invalidations, 0), "ic_contract_verified" => true,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sig_key_from_tags_bounds() {
        let mut tags = vec![1u8; usize::from(u16::MAX)];
        for (i, tag) in tags.iter_mut().enumerate().take(32) {
            *tag = (i % 3 + 1) as u8;
        }
        for (i, tag) in tags.iter_mut().enumerate().skip(65_532) {
            *tag = (i % 3 + 1) as u8;
        }
        let key = SigKey::from_tags(&tags).expect("u16::MAX arity is valid");
        assert_eq!(key.arity, u16::MAX);
        assert_eq!(
            key.to_vec(),
            tags.iter()
                .map(|&t| match t {
                    1 => ValType::I64,
                    2 => ValType::F64,
                    3 => ValType::Bool,
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>()
        );

        assert!(SigKey::from_tags(&vec![1u8; usize::from(u16::MAX) + 1]).is_none());
        let mut invalid_inline = tags.clone();
        invalid_inline[0] = 0;
        assert!(SigKey::from_tags(&invalid_inline).is_none());
        let mut invalid_overflow = tags;
        invalid_overflow[65_534] = 4;
        assert!(SigKey::from_tags(&invalid_overflow).is_none());
    }
}

fn store_limit(slot: &AtomicUsize, limit: Option<i64>) {
    slot.store(
        limit.filter(|&n| n >= 0).map_or(usize::MAX, |n| n as usize),
        Ordering::Release,
    );
}

#[pyfunction]
pub(crate) fn set_compile_fuel(limit: Option<i64>) {
    store_limit(&engine().compile_fuel, limit);
}

#[pyfunction]
pub(crate) fn set_max_code_bytes(limit: Option<i64>) {
    store_limit(&engine().max_code_bytes, limit);
}

#[pyfunction]
pub(crate) fn set_allocator_mode(mode: &str) -> PyResult<()> {
    let tag = match mode {
        "auto" | "default" => 0u8,
        "wx" => 1u8,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported allocator mode {other:?}"
            )));
        }
    };
    engine().allocator_mode.store(tag, Ordering::Release);
    Ok(())
}
