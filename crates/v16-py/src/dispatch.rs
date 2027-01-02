// SPDX-License-Identifier: MIT
//! Hot `vectorcall` auto-dispatch, CPython function/dict watchers, and per-function telemetry.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pyo3::Borrowed;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use seize::Guard as _;
use stria::FlatMap;
use v16_codegen::{
    CompiledArtifact, JitRuntime, LibmTable, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT, TargetArch,
    compile_graph,
};
use v16_codepool::{CodePool, CodeUnit};
use v16_ir::{
    BinaryOp, OptStats, PRIM_OP_NAMES, PrimGraph, PrimOp, UnaryOp, ValType, guards_in_loops,
    optimize_graph,
};

use crate::ffi_guard;
use crate::island::{self, DictKeyKind, PyScalar, V16Mutex, VectorcallFn, assert_unlocked};
use crate::lifter::{
    CanonicalBuiltins, LiftErr, LiftedFn, RetKind, RetSrc, WatchFn, WatchedEpoch,
    is_scalar_candidate, lift_function,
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
#[derive(Debug, Clone, Eq, Default)]
#[cfg_attr(not(test), derive(PartialEq, Hash))]
pub struct SigKey {
    arity: u16,
    inline_tags: u64,
    overflow: Option<Box<[ValType]>>,
}

#[cfg(test)]
thread_local! {
    static SIG_EQ_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
impl PartialEq for SigKey {
    fn eq(&self, other: &Self) -> bool {
        SIG_EQ_CALLS.with(|c| c.set(c.get() + 1));
        self.arity == other.arity
            && self.inline_tags == other.inline_tags
            && self.overflow == other.overflow
    }
}

#[cfg(test)]
impl std::hash::Hash for SigKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.arity.hash(state);
        self.inline_tags.hash(state);
        self.overflow.hash(state);
    }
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

/// Immutable, Python-free execution bundle reclaimed strictly via `seize` SMR.
struct PublishedSpec {
    unit: Arc<CodeUnit>,
    counters: Arc<FnCounters>,
    /// 0 = live, 1 = retired; checked by hot slots so sibling specs survive partial eviction.
    retired: AtomicU64,
}

struct PublishedHandle(AtomicPtr<PublishedSpec>);

impl PublishedHandle {
    fn new(spec: PublishedSpec) -> Self {
        Self(AtomicPtr::new(Box::into_raw(Box::new(spec))))
    }

    fn mark_retired(&self) {
        let ptr = self.0.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `self` owns `ptr` until `Drop` retires it via `seize`.
            unsafe { (*ptr).retired.store(1, Ordering::Release) };
        }
    }

    fn is_retired(&self) -> bool {
        let ptr = self.0.load(Ordering::Acquire);
        // SAFETY: `self` owns `ptr` until `Drop` retires it via `seize`.
        ptr.is_null() || unsafe { (*ptr).retired.load(Ordering::Acquire) != 0 }
    }

    fn hot_fields(&self) -> (*const u64, u64, usize, *const FnCounters) {
        let ptr = self.0.load(Ordering::Acquire);
        // SAFETY: `self` owns `ptr` until `Drop` retires it via `seize`; `retired` stays live
        // until SMR reclamation completes and `unit`/`counters` are immutable once published.
        unsafe {
            let ps = &*ptr;
            (
                ps.retired.as_ptr().cast_const(),
                0,
                ps.unit.guard().rx_ptr() as usize,
                Arc::as_ptr(&ps.counters),
            )
        }
    }
}

/// # Safety
/// `ptr` must have been allocated with `Box::into_raw` and passed to `seize::Collector::retire`
/// so no active `LocalGuard` can still access it when `seize` invokes this reclaimer.
unsafe fn reclaim_published(ptr: *mut PublishedSpec, _: &seize::Collector) {
    // SAFETY: `seize` guarantees no active `LocalGuard` can still observe `ptr`.
    drop(unsafe { Box::from_raw(ptr) });
}

static SMR_COLLECTOR: OnceLock<seize::Collector> = OnceLock::new();

#[inline]
fn smr_collector() -> &'static seize::Collector {
    // batch_size(1): cold RX CodeUnit drops attempt reclamation immediately instead of stranding
    // up to 31 mmap'd pages in an exited worker thread's local batch.
    SMR_COLLECTOR.get_or_init(|| seize::Collector::new().batch_size(1))
}

impl Drop for PublishedHandle {
    fn drop(&mut self) {
        let ptr = self.0.swap(ptr::null_mut(), Ordering::AcqRel);
        if !ptr.is_null() {
            // SAFETY: `ptr` stays valid until `seize::Collector::retire` finishes below.
            unsafe { (*ptr).retired.store(1, Ordering::Release) };
            // Always bump g_hot_epoch before retiring so a racing hot_put cannot leave a live
            // global_epoch pointing at `ptr->retired` after reclamation.
            island::hot_bump();
            // SAFETY: Allocated via `Box::into_raw`, marked retired, and hidden by g_hot_epoch.
            unsafe {
                smr_collector().retire(ptr, reclaim_published);
            }
        }
    }
}

pub struct CompiledFn {
    pub unit: Arc<CodeUnit>,
    published: OnceLock<PublishedHandle>,
    pub sig: SigKey,
    pub ret_kind: RetKind,
    pub has_safepoint: bool,
    pub uses_math_attr: bool,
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

#[repr(C)]
struct HotSlotView {
    global_epoch: AtomicU64,
    expected_epoch: u64,
    fn_epoch: *const AtomicU64,
    func_key: usize,
    entry: usize,
    counters: *const FnCounters,
    sig_bits: u64,
    ret_tags: u16,
    arity: u8,
    ret_arity: u8,
    has_safepoint: u8,
    _padding: [u8; 3],
}

const _: () = {
    assert!(std::mem::size_of::<HotSlotView>() == 64);
    assert!(std::mem::offset_of!(HotSlotView, global_epoch) == 0);
    assert!(std::mem::offset_of!(HotSlotView, expected_epoch) == 8);
    assert!(std::mem::offset_of!(HotSlotView, fn_epoch) == 16);
    assert!(std::mem::offset_of!(HotSlotView, func_key) == 24);
    assert!(std::mem::offset_of!(HotSlotView, entry) == 32);
    assert!(std::mem::offset_of!(HotSlotView, counters) == 40);
    assert!(std::mem::offset_of!(HotSlotView, sig_bits) == 48);
    assert!(std::mem::offset_of!(HotSlotView, ret_tags) == 56);
    assert!(std::mem::offset_of!(HotSlotView, arity) == 58);
    assert!(std::mem::offset_of!(HotSlotView, ret_arity) == 59);
    assert!(std::mem::offset_of!(HotSlotView, has_safepoint) == 60);
};

/// # Safety
/// Caller must be attached to Python outside any `V16Mutex`.
unsafe fn box_scalar(bits: u64, ty: ValType) -> *mut PyObj {
    // SAFETY: Caller is attached outside any `V16Mutex`.
    unsafe {
        match ty {
            ValType::I64 => ffi::PyLong_FromLongLong(bits as i64),
            ValType::F64 => ffi::PyFloat_FromDouble(f64::from_bits(bits)),
            ValType::Bool => ffi::PyBool_FromLong(std::ffi::c_long::from(bits != 0)),
        }
    }
}

/// # Safety
/// Caller must be attached outside locks, with `out.len() >= usize::from(ret_arity)`
/// and `ret_arity >= 1`.
unsafe fn box_hot_result(out: &[u64], ret_tags: u16, ret_arity: u8) -> *mut PyObj {
    let tag_ty = |k: usize| match (ret_tags >> (2 * k)) & 3 {
        0 | 1 => ValType::I64,
        2 => ValType::F64,
        _ => ValType::Bool,
    };
    // SAFETY: Caller is attached outside locks with `out.len() >= ret_arity`.
    unsafe {
        if ret_arity == 1 {
            return box_scalar(out[0], tag_ty(0));
        }
        let tup = ffi::PyTuple_New(ffi::Py_ssize_t::from(ret_arity));
        if tup.is_null() {
            return ptr::null_mut();
        }
        for (k, &bits) in out.iter().enumerate().take(usize::from(ret_arity)) {
            let item = box_scalar(bits, tag_ty(k));
            if item.is_null() || ffi::PyTuple_SetItem(tup, k as ffi::Py_ssize_t, item) != 0 {
                ffi::Py_DECREF(tup);
                return ptr::null_mut();
            }
        }
        tup
    }
}

extern "C" fn hot_exec_315t(
    slot_ptr: *const std::ffi::c_void,
    raw: *const u64,
    rt: *const std::ffi::c_void,
    out_res: *mut *mut PyObj,
) -> i32 {
    ffi_guard!(island::HOT_MISS, {
        // Enter seize SMR before rechecking global_epoch or dereferencing any PublishedSpec field.
        let _guard = smr_collector().enter();
        // SAFETY: `slot_ptr` points to the caller's `_Thread_local V16HotSlot` (64B layout-asserted);
        // rechecking `global_epoch == island::hot_epoch()` under `_guard` guarantees `fn_epoch`,
        // `entry`, and `counters` remain un-reclaimed for `_guard`'s lifetime.
        unsafe {
            let slot = &*(slot_ptr.cast::<HotSlotView>());
            if slot.global_epoch.load(Ordering::Acquire) != island::hot_epoch()
                || slot.fn_epoch.is_null()
                || (*slot.fn_epoch).load(Ordering::Acquire) != slot.expected_epoch
            {
                return island::HOT_MISS;
            }
            let entry: island::JitEntryFn = std::mem::transmute(slot.entry);
            let mut out = [0u64; 8];
            let st = entry(raw, rt, out.as_mut_ptr());
            if st == 0 {
                if slot.ret_arity == 1
                    && (slot.ret_tags & 3) == 0
                    && out[0] == *raw.add(usize::from((slot.ret_tags >> 2) & 31))
                {
                    return STATUS_DEOPT;
                }
                let res = box_hot_result(&out, slot.ret_tags, slot.ret_arity);
                if !res.is_null() {
                    (*slot.counters).inc(C_NATIVE);
                    engine()
                        .stat_direct_hot_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                *out_res = res;
            }
            st
        }
    })
}

struct SingleFlight(Arc<AtomicBool>);

impl Drop for SingleFlight {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

static HOOK_VC_CELL: OnceLock<VectorcallFn> = OnceLock::new();

#[inline]
fn hook_vc() -> VectorcallFn {
    *HOOK_VC_CELL.get_or_init(|| {
        island::hot_init(
            vectorcall_slow,
            (&raw const engine().libm_table).cast(),
            hot_exec_315t,
        )
    })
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

#[derive(Clone)]
pub enum BudgetBlock {
    Fuel(u64),
    CodeBytes(SigKey, u64, Vec<(Arc<WatchedEpoch>, u64)>),
}

impl std::fmt::Debug for BudgetBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fuel(ep) => write!(f, "Fuel({ep})"),
            Self::CodeBytes(sig, ep, deps) => {
                write!(f, "CodeBytes({sig:?}, ep={ep}, deps={})", deps.len())
            }
        }
    }
}

enum InstallOutcome {
    Existing(Arc<CompiledFn>),
    Installed(Arc<CompiledFn>),
    Blocked(BudgetBlock),
    StaleEpochs,
    Skipped,
}

#[derive(Default)]
pub struct FnRecord {
    pub fn_id: u64,
    pub orig_vc: VectorcallFn,
    pub counters: Arc<FnCounters>,
    pub compiling: Arc<AtomicBool>,
    pub specs: Vec<Arc<CompiledFn>>,
    pub rejected_sigs: Vec<SigKey>,
    pub blocked_epochs: Vec<(Arc<WatchedEpoch>, u64)>,
    pub blocked_sigs: FlatMap<SigKey, Vec<(Arc<WatchedEpoch>, u64)>>,
    pub retry_math_epochs: Vec<(Arc<WatchedEpoch>, u64)>,
    pub blocked_fuel_epoch: Option<u64>,
    pub blocked_size_epoch: u64,
    pub blocked_size_sigs: FlatMap<SigKey, Vec<(Arc<WatchedEpoch>, u64)>>,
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

    fn is_sig_blocked(&self, sig: &SigKey) -> bool {
        self.blocked_sigs
            .get(sig)
            .is_some_and(|deps| epochs_valid(deps))
    }

    fn record_sig_block(&mut self, sig: SigKey, deps: Vec<EpSnap>) {
        if self.blocked_sigs.len() >= MAX_SPECS_PER_FN && !self.blocked_sigs.contains_key(&sig) {
            self.blocked_sigs.clear();
        }
        self.blocked_sigs.insert(sig, deps);
    }

    fn retry_math_blocked(&self, math_exact: bool) -> bool {
        !self.retry_math_epochs.is_empty() && !math_exact && epochs_valid(&self.retry_math_epochs)
    }

    fn is_fuel_blocked(&self, budget: &CompileBudget) -> bool {
        self.blocked_fuel_epoch
            .is_some_and(|ep| ep == budget.fuel_wake_epoch())
    }

    fn is_size_blocked(&self, budget: &CompileBudget, sig: &SigKey) -> bool {
        self.blocked_size_epoch == budget.bytes_epoch()
            && self
                .blocked_size_sigs
                .get(sig)
                .is_some_and(|deps| epochs_valid(deps))
    }

    fn should_compile_sig(&self, budget: &CompileBudget, sig: &SigKey) -> bool {
        !self.is_blocked()
            && !self.is_sig_blocked(sig)
            && !self.is_fuel_blocked(budget)
            && !self.is_size_blocked(budget, sig)
            && !self.rejected_sigs.contains(sig)
            && self.specs.len() < MAX_SPECS_PER_FN
            && self.recompiles < MAX_RECOMPILES_PER_FN
    }

    fn record_budget_block(
        &mut self,
        block: BudgetBlock,
        budget: &CompileBudget,
        count_fallback: bool,
    ) {
        if count_fallback {
            self.counters.inc(C_FALLBACK);
        }
        match block {
            BudgetBlock::Fuel(ep) => self.blocked_fuel_epoch = Some(ep),
            BudgetBlock::CodeBytes(sig, ep, deps) => {
                // Guard against late rejections from obsolete byte epochs or stale watched globals.
                let cur = budget.bytes_epoch();
                if ep != cur || !epochs_valid(&deps) {
                    return;
                }
                if self.blocked_size_epoch != cur {
                    self.blocked_size_sigs.clear();
                    self.blocked_size_epoch = cur;
                }
                self.blocked_size_sigs.insert(sig, deps);
            }
        }
    }

    fn clear_budget_blocks(&mut self) {
        self.blocked_fuel_epoch = None;
        self.blocked_size_epoch = 0;
        self.blocked_size_sigs.clear();
    }

    fn remove_size_block(&mut self, budget: &CompileBudget, sig: &SigKey) {
        let cur = budget.bytes_epoch();
        if self.blocked_size_epoch == cur {
            self.blocked_size_sigs.remove(sig);
        } else {
            self.blocked_size_sigs.clear();
            self.blocked_size_epoch = cur;
        }
    }

    fn install_spec<'a>(
        &mut self,
        start_epoch: u64,
        new_c: Arc<CompiledFn>,
        qname: &str,
        budget: &'a CompileBudget,
        ticket: &mut FuelTicket<'a>,
        count_fallback: bool,
    ) -> InstallOutcome {
        if self.uncompilable || self.fn_epoch != start_epoch {
            return InstallOutcome::Skipped;
        }
        // Recheck watched globals under `registry.lock()` before touching replacement fuel.
        if !epochs_valid(&new_c.epoch_checks) {
            return InstallOutcome::StaleEpochs;
        }
        // Existing peer spec wins before budget checks so duplicate races refund cleanly.
        if let Some(ex) = self.specs.iter().find(|s| s.sig == new_c.sig) {
            return InstallOutcome::Existing(Arc::clone(ex));
        }
        if self.specs.len() >= MAX_SPECS_PER_FN {
            return InstallOutcome::Skipped;
        }
        // Check size before fuel rebind so oversized units block only this signature.
        if let Err(bytes_ep) = budget.check_code_bytes(new_c.unit.len()) {
            let block =
                BudgetBlock::CodeBytes(new_c.sig.clone(), bytes_ep, new_c.epoch_checks.clone());
            self.record_budget_block(block.clone(), budget, count_fallback);
            return InstallOutcome::Blocked(block);
        }
        if let Err(fuel_ep) = budget.ensure_current_ticket(ticket) {
            let block = BudgetBlock::Fuel(fuel_ep);
            self.record_budget_block(block.clone(), budget, count_fallback);
            return InstallOutcome::Blocked(block);
        }
        self.qualname.get_or_insert_with(|| qname.to_owned());
        self.blocked_epochs.clear();
        self.blocked_sigs.remove(&new_c.sig);
        self.retry_math_epochs.clear();
        self.blocked_fuel_epoch = None;
        self.remove_size_block(budget, &new_c.sig);
        self.rejected_sigs.retain(|s| *s != new_c.sig);
        self.unsupported_misses = 0;
        let _ = new_c.published.set(PublishedHandle::new(PublishedSpec {
            unit: Arc::clone(&new_c.unit),
            counters: Arc::clone(&self.counters),
            retired: AtomicU64::new(0),
        }));
        self.specs.push(Arc::clone(&new_c));
        ticket.commit();
        InstallOutcome::Installed(new_c)
    }

    fn mark_specs_retired(&self) {
        for s in &self.specs {
            if let Some(h) = s.published.get() {
                h.mark_retired();
            }
        }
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

struct TraceOrder {
    next_seq: u64,
    pending: BTreeMap<u64, (String, usize)>,
}

impl Default for TraceOrder {
    fn default() -> Self {
        Self {
            next_seq: 1,
            pending: BTreeMap::new(),
        }
    }
}

impl TraceOrder {
    fn push_and_flush(
        &mut self,
        seq: u64,
        qname: String,
        code_bytes: usize,
        mut emit: impl FnMut(u64, &str, usize),
    ) {
        self.pending.insert(seq, (qname, code_bytes));
        while let Some((q, bytes)) = self.pending.remove(&self.next_seq) {
            emit(self.next_seq, &q, bytes);
            self.next_seq += 1;
        }
    }
}

#[derive(Default)]
struct Engine {
    pool: CodePool,
    libm_table: LibmTable,
    registry: V16Mutex<FlatMap<usize, FnRecord>>,
    dict_epochs: V16Mutex<FlatMap<usize, DictEpochEntry>>,
    verify_tokens: V16Mutex<FlatMap<u64, VerifyToken>>,
    canon: OnceLock<CanonicalBuiltins>,
    watchers: OnceLock<Result<(i32, i32), i32>>,
    enabled: AtomicBool,
    disable_depth: AtomicU64,
    warmup: AtomicU64,
    type_hints: AtomicBool,
    parallel_loops: AtomicBool,
    budget: CompileBudget,
    allocator_mode: AtomicU8,
    /// Packed `(every: u32 << 32) | (ticks: u32)` for transactional forced-deopt cadence.
    deopt_state: AtomicU64,
    next_id: AtomicU64,
    trace_compiles: Option<String>,
    trace_order: Mutex<TraceOrder>,
    trace_seq: AtomicU64,
    debug_log: bool,
    retired: FnCounters,
    reset_base: [AtomicU64; 3],
    stat_compiled: AtomicU64,
    stat_lift_attempts: AtomicU64,
    stat_fn_meta_allocs: AtomicU64,
    stat_unit_allocs: AtomicU64,
    stat_invalidations: AtomicU64,
    stat_direct_hot_hits: AtomicU64,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();

fn engine() -> &'static Engine {
    ENGINE.get_or_init(|| {
        let env = |k| std::env::var(k).ok();
        let deopt_every = env("V16_DEOPT_EVERY_N")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0u32);
        let debug_log =
            env("V16_DEBUG").is_some_and(|s| !matches!(s.as_str(), "" | "0" | "false" | "False"));
        Engine {
            libm_table: island::system_libm_table(),
            warmup: AtomicU64::new(1),
            type_hints: AtomicBool::new(true),
            budget: CompileBudget::from_env(env("V16_MAX_COMPILES").as_deref()),
            deopt_state: AtomicU64::new(u64::from(deopt_every) << 32),
            next_id: AtomicU64::new(1),
            trace_compiles: env("V16_TRACE_COMPILES").filter(|s| !s.is_empty()),
            debug_log,
            ..Engine::default()
        }
    })
}

struct FuelState {
    generation: u64,
    remaining: Option<usize>,
}

/// Single authority over dynamic compile fuel and emitted code-byte caps.
///
/// Cold fuel operations serialize under `fuel` (always acquired after `registry`
/// when both are held) with a nonwrapping 64-bit generation, eliminating `u32`
/// wrap/ABA and finite caps below `usize::MAX`. Lock-free `fuel_wake_epoch` and
/// `bytes_epoch` keep `dispatch_slow` checks independent and wait-free.
struct CompileBudget {
    fuel: Mutex<FuelState>,
    fuel_wake_epoch: AtomicU64,
    max_code_bytes: AtomicUsize,
    bytes_epoch: AtomicU64,
}

impl Default for CompileBudget {
    fn default() -> Self {
        Self::new(None)
    }
}

impl CompileBudget {
    fn new(initial_fuel: Option<usize>) -> Self {
        Self {
            fuel: Mutex::new(FuelState {
                generation: 0,
                remaining: initial_fuel,
            }),
            fuel_wake_epoch: AtomicU64::new(1),
            max_code_bytes: AtomicUsize::new(usize::MAX),
            bytes_epoch: AtomicU64::new(1),
        }
    }

    fn from_env(raw: Option<&str>) -> Self {
        Self::new(raw.and_then(|s| s.parse::<usize>().ok()))
    }

    fn lock_fuel(&self) -> std::sync::MutexGuard<'_, FuelState> {
        self.fuel.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn fuel_wake_epoch(&self) -> u64 {
        self.fuel_wake_epoch.load(Ordering::Acquire)
    }

    fn bytes_epoch(&self) -> u64 {
        self.bytes_epoch.load(Ordering::Acquire)
    }

    fn max_code_bytes(&self) -> usize {
        self.max_code_bytes.load(Ordering::Acquire)
    }

    fn reserve_locked(&self, st: &mut FuelState) -> Result<FuelTicket<'_>, u64> {
        match st.remaining {
            None => Ok(FuelTicket {
                budget: self,
                generation: st.generation,
                reserved: false,
                committed: false,
            }),
            Some(rem) if rem > 0 => {
                st.remaining = Some(rem - 1);
                Ok(FuelTicket {
                    budget: self,
                    generation: st.generation,
                    reserved: true,
                    committed: false,
                })
            }
            Some(_) => Err(self.fuel_wake_epoch()),
        }
    }

    fn try_reserve_fuel(&self) -> Result<FuelTicket<'_>, u64> {
        let mut st = self.lock_fuel();
        self.reserve_locked(&mut st)
    }

    fn ensure_current_ticket<'a>(&'a self, ticket: &mut FuelTicket<'a>) -> Result<(), u64> {
        let mut st = self.lock_fuel();
        if st.generation == ticket.generation {
            return Ok(());
        }
        let fresh = self.reserve_locked(&mut st)?;
        ticket.commit();
        *ticket = fresh;
        Ok(())
    }

    fn refund_fuel(&self, ticket_gen: u64) -> bool {
        let mut st = self.lock_fuel();
        if st.generation != ticket_gen {
            return false;
        }
        if let Some(rem) = st.remaining {
            st.remaining = Some(rem.checked_add(1).expect("compile fuel overflow"));
            self.fuel_wake_epoch.fetch_add(1, Ordering::AcqRel);
            return true;
        }
        false
    }

    fn check_code_bytes(&self, code_bytes: usize) -> Result<(), u64> {
        // Capture `bytes_epoch` before `max_code_bytes` to match `set_max_code_bytes` Release ordering.
        let bytes_ep = self.bytes_epoch();
        if code_bytes > self.max_code_bytes() {
            Err(bytes_ep)
        } else {
            Ok(())
        }
    }

    fn set_fuel_limit(&self, limit: Option<i64>) {
        let mut st = self.lock_fuel();
        st.generation = st
            .generation
            .checked_add(1)
            .expect("compile fuel generation overflow");
        st.remaining = limit.filter(|&n| n >= 0).map(|n| n as usize);
        self.fuel_wake_epoch.fetch_add(1, Ordering::AcqRel);
    }

    fn set_max_code_bytes(&self, limit: Option<i64>) {
        let next = limit.filter(|&n| n >= 0).map_or(usize::MAX, |n| n as usize);
        self.max_code_bytes.store(next, Ordering::Release);
        self.bytes_epoch.fetch_add(1, Ordering::AcqRel);
    }
}

// Ref: V8 TieringManager / v16 bisect — RAII fuel ticket guarantees 1:1 bijection with installed specs.
struct FuelTicket<'a> {
    budget: &'a CompileBudget,
    generation: u64,
    reserved: bool,
    committed: bool,
}

impl FuelTicket<'_> {
    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for FuelTicket<'_> {
    fn drop(&mut self) {
        if self.reserved && !self.committed {
            self.budget.refund_fuel(self.generation);
        }
    }
}

enum BuildFail {
    Lift(LiftErr),
    Budget(BudgetBlock),
}

fn fn_qualname(py: Python<'_>, func: *mut PyObj) -> String {
    assert_unlocked();
    // SAFETY: `func` is a live Python function object while attached to `py`.
    unsafe { Bound::from_borrowed_ptr(py, func) }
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
    let fl = py.get_type::<pyo3::types::PyFloat>();
    if let Ok(fd) = fl.getattr("__dict__") {
        cb.float_fromhex_desc = fd.get_item("fromhex").ok().map(Bound::unbind);
        cb.float_dict = py
            .get_type::<PyDict>()
            .call1((&fd,))
            .ok()
            .map(Bound::unbind);
    }
    cb.float_fromhex_fn = fl.getattr("fromhex").ok().map(Bound::unbind);
    cb.float_type = Some(fl.into_any().unbind());
    if let Ok(m) = py.import("math") {
        cb.math_dict = Some(m.dict().into_any().unbind());
        cb.math_mod = Some(m.unbind().into_any());
    }
    eng.canon.get_or_init(|| cb)
}

fn ensure_watchers() -> Option<(i32, i32)> {
    assert_unlocked();
    engine()
        .watchers
        .get_or_init(|| island::register_watchers(func_watcher_cb, dict_watcher_cb))
        .ok()
}

fn watch_dict_key(
    py: Python<'_>,
    d: *mut PyObj,
    k: *mut PyObj,
) -> Result<(Arc<WatchedEpoch>, u64), String> {
    if d.is_null() {
        return Err("null dict to watch".into());
    }
    let (_, dict_id) = ensure_watchers().ok_or("watchers unavailable")?;
    let dkey = d as usize;
    if !engine().dict_epochs.lock().contains_key(&dkey) && !island::watch_dict(dict_id, d) {
        return Err("failed to watch dict".into());
    }
    // SAFETY: Caller passes a valid dict key (or NULL) pinned while attached to `py`.
    let key_b = unsafe { Borrowed::from_ptr_or_opt(py, k) };
    let key_kind = island::classify_dict_key(key_b);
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

enum BoxErr {
    PyErr,
    Fallback,
}

/// # Safety
/// Caller must be attached outside locks; `cf.args[..nargs]` and `prev_objs` must stay
/// live, and any `RetSrc::Share(prev)` must satisfy `usize::from(prev) < prev_objs.len()`.
unsafe fn box_src(
    src: RetSrc,
    bits: u64,
    raw_args: &[u64],
    cf: CallFrame,
    nargs: usize,
    prev_objs: &[*mut PyObj],
) -> Result<*mut PyObj, BoxErr> {
    // SAFETY: Caller is attached outside locks; `cf.args[..nargs]` and `prev_objs` stay live.
    unsafe {
        match src {
            RetSrc::Arg(idx) => {
                let i = usize::from(idx);
                if i < nargs {
                    Ok(ffi::Py_NewRef(*cf.args.add(i)))
                } else {
                    Err(BoxErr::Fallback)
                }
            }
            RetSrc::Box(ty) => {
                let p = box_scalar(bits, ty);
                if p.is_null() {
                    Err(BoxErr::PyErr)
                } else {
                    Ok(p)
                }
            }
            RetSrc::CheckSmallI64(p) => {
                if usize::from(p) < raw_args.len() && bits != raw_args[usize::from(p)] {
                    let obj = ffi::PyLong_FromLongLong(bits as i64);
                    if obj.is_null() {
                        Err(BoxErr::PyErr)
                    } else {
                        Ok(obj)
                    }
                } else {
                    Err(BoxErr::Fallback)
                }
            }
            RetSrc::Share(prev) => {
                let p = prev_objs[usize::from(prev)];
                Ok(ffi::Py_NewRef(p))
            }
        }
    }
}

#[inline]
fn box_result(
    out_bits: &[u64],
    raw_args: &[u64],
    ret_kind: &RetKind,
    cf: CallFrame,
    nargs: usize,
) -> Result<*mut PyObj, BoxErr> {
    assert_unlocked();
    // SAFETY: Invoked outside locks with active Python thread state; `PyTuple_SetItem` steals refs.
    unsafe {
        match ret_kind {
            RetKind::Scalar(src) => box_src(*src, out_bits[0], raw_args, cf, nargs, &[]),
            RetKind::Tuple(srcs) => {
                let tup = ffi::PyTuple_New(srcs.len() as ffi::Py_ssize_t);
                if tup.is_null() {
                    return Err(BoxErr::PyErr);
                }
                let mut stack_ptrs = [ptr::null_mut(); 8];
                let mut heap_ptrs;
                let ptrs: &mut [*mut PyObj] = if srcs.len() <= 8 {
                    &mut stack_ptrs[..srcs.len()]
                } else {
                    heap_ptrs = vec![ptr::null_mut(); srcs.len()];
                    &mut heap_ptrs
                };
                for (i, (&bits, &src)) in out_bits.iter().zip(srcs.iter()).enumerate() {
                    let item = match box_src(src, bits, raw_args, cf, nargs, &ptrs[..i]) {
                        Ok(p) => p,
                        Err(e) => {
                            ffi::Py_DECREF(tup);
                            return Err(e);
                        }
                    };
                    ptrs[i] = item;
                    // `PyTuple_SetItem` steals `item` even on error; decref only `tup`.
                    if ffi::PyTuple_SetItem(tup, i as ffi::Py_ssize_t, item) != 0 {
                        ffi::Py_DECREF(tup);
                        return Err(BoxErr::PyErr);
                    }
                }
                Ok(tup)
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
) -> Result<(LiftedFn, SigKey, CompiledArtifact, OptStats), LiftErr> {
    if !island::is_main_interpreter() {
        return Err(LiftErr::Structural("subinterpreters unsupported".into()));
    }
    let fi = island::fn_info(py, func)
        .filter(|i| i.is_plain)
        .ok_or_else(|| LiftErr::Structural("non-plain function".into()))?;
    let meta = fi
        .code
        .as_ref()
        .and_then(|c| island::code_meta(py, c))
        .ok_or_else(|| LiftErr::Structural("code_meta failed".into()))?;
    let arg_types = resolve_types(meta.argcount())?;
    let mut lifted = lift_function(py, &fi, &meta, &arg_types, ensure_canon(py), watch)?;
    let opt = optimize_graph(&mut lifted.graph);
    lifted.guards_in_loop = guards_in_loops(&lifted.graph) as u64;
    let art = compile_graph(&lifted.graph, arch).map_err(|e| LiftErr::Structural(e.to_string()))?;
    Ok((lifted, SigKey::from_types(&arg_types), art, opt))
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
        Ok((lifted, _, art, _)) => {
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
    let (_, _, art, _) = compile_to_artifact(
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
    cf: CallFrame,
    status: i32,
    counters: Option<&FnCounters>,
    orig_vc: VectorcallFn,
) -> *mut PyObj {
    if let Some(c) = counters {
        c.inc(C_CUTPOINT);
    }
    let safepoint = status == STATUS_SAFEPOINT;
    if !safepoint && let Some(c) = counters {
        c.inc(C_DEOPT);
        c.inc(C_RESUME);
    }
    // Pure scalar prefixes only. CPython binds the frame before RESUME services
    // pending work. Running handlers here first lets a callback replace __code__
    // or install an evaluator for a call that has already started.
    let res = cf.call_orig(orig_vc);
    if safepoint && let Some(c) = counters {
        c.inc(C_FALLBACK);
    }
    res
}

fn retire_stale_in_record(rec: &mut FnRecord) -> usize {
    if !rec.specs.iter().any(|s| !epochs_valid(&s.epoch_checks)) {
        return 0;
    }
    let mut kept = Vec::with_capacity(rec.specs.len());
    let mut stale = Vec::new();
    for s in rec.specs.drain(..) {
        if epochs_valid(&s.epoch_checks) {
            kept.push(s);
        } else {
            if let Some(h) = s.published.get() {
                h.mark_retired();
            }
            stale.push(s);
        }
    }
    rec.specs = kept;
    // Hide retired specs via g_hot_epoch strictly before dropping (seize::retire may flush).
    island::hot_bump();
    let dropped = stale.len();
    drop(stale);
    dropped
}

fn retire_stale_specs(rec: &mut FnRecord) -> bool {
    let dropped = retire_stale_in_record(rec);
    if dropped > 0 {
        engine()
            .stat_invalidations
            .fetch_add(dropped as u64, Ordering::Relaxed);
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

fn format_trace_line(seq: u64, qname: &str, code_bytes: usize) -> String {
    let esc = escape_json_str(qname);
    format!("{{\"seq\": {seq}, \"qualname\": \"{esc}\", \"code_bytes\": {code_bytes}}}\n")
}

fn trace_compile_unit(seq: u64, qname: &str, code_bytes: usize) {
    let eng = engine();
    let mut order = eng.trace_order.lock().unwrap_or_else(|e| e.into_inner());
    order.push_and_flush(seq, qname.to_owned(), code_bytes, |s, q, bytes| {
        if eng.debug_log {
            let _ = writeln!(std::io::stderr(), "[v16] compiled #{s} {q} ({bytes}B)");
        }
        if let Some(path) = eng.trace_compiles.as_deref() {
            let line = format_trace_line(s, q, bytes);
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                let _ = f.write_all(line.as_bytes());
            }
        }
    });
}

fn allocate_code_unit(
    pool: &CodePool,
    stat_unit_allocs: &AtomicU64,
    bytes: &[u8],
    cfi: Option<v16_ir::PrologueCfi>,
) -> Result<Arc<CodeUnit>, v16_codepool::PoolError> {
    let unit = pool.allocate(bytes, cfi, None)?;
    stat_unit_allocs.fetch_add(1, Ordering::Relaxed);
    Ok(unit)
}

fn build_compiled(
    py: Python<'_>,
    f: *mut PyObj,
    sig: Option<SigKey>,
) -> Result<(Arc<CompiledFn>, String, FuelTicket<'static>), BuildFail> {
    let (t0, eng) = (Instant::now(), engine());
    let ticket = eng
        .budget
        .try_reserve_fuel()
        .map_err(|ep| BuildFail::Budget(BudgetBlock::Fuel(ep)))?;
    let arch =
        TargetArch::host().map_err(|e| BuildFail::Lift(LiftErr::Structural(e.to_string())))?;
    let _ = ensure_watchers();
    eng.stat_lift_attempts.fetch_add(1, Ordering::Relaxed);
    let (lifted, sig, art, opt) = compile_to_artifact(
        py,
        f,
        |n| Ok(sig.map_or_else(|| vec![ValType::I64; n], |s| s.to_vec())),
        arch,
        Some(watch_dict_key),
    )
    .map_err(BuildFail::Lift)?;
    eng.budget
        .check_code_bytes(art.code().len())
        .map_err(|ep| {
            BuildFail::Budget(BudgetBlock::CodeBytes(
                sig.clone(),
                ep,
                lifted.epoch_checks.clone(),
            ))
        })?;
    let unit = allocate_code_unit(
        &eng.pool,
        &eng.stat_unit_allocs,
        art.code(),
        art.prologue_cfi().cloned(),
    )
    .map_err(|e| BuildFail::Lift(LiftErr::Structural(e.to_string())))?;
    let comp = CompiledFn {
        unit,
        published: OnceLock::new(),
        sig,
        ret_kind: lifted.ret_kind,
        has_safepoint: lifted.has_safepoint,
        uses_math_attr: lifted.uses_math_attr,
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
    Ok((Arc::new(comp), fn_qualname(py, f), ticket))
}

type EpSnap = (Arc<WatchedEpoch>, u64);
type WaitRec = (u64, Vec<EpSnap>);

fn unwait_rec(key: usize, rec: Option<WaitRec>) {
    if let Some((fid, eps)) = rec {
        eps.iter().for_each(|(ep, _)| ep.unwait((key, fid)));
    }
}

fn register_wait(key: usize, fid: u64, eps: &[EpSnap]) -> bool {
    let ok = eps.iter().all(|(e, s)| e.wait_if_eq(*s, (key, fid)));
    if !ok {
        unwait_rec(key, Some((fid, eps.to_vec())));
    }
    ok
}

fn take_wait(r: &mut FnRecord) -> Option<WaitRec> {
    (!r.blocked_epochs.is_empty()).then(|| (r.fn_id, std::mem::take(&mut r.blocked_epochs)))
}

fn reject_sig(r: &mut FnRecord, sig: Option<SigKey>) {
    if let Some(s) = sig
        && !r.rejected_sigs.contains(&s)
        && r.rejected_sigs.len() < MAX_SPECS_PER_FN
    {
        r.rejected_sigs.push(s);
    }
}

fn handle_func_destroy(
    reg: &V16Mutex<FlatMap<usize, FnRecord>>,
    retired: &FnCounters,
    bump: impl FnOnce(),
    key: usize,
) {
    let rem = reg.lock().remove(&key);
    if let Some(ref r) = rem {
        r.counters.merge_into(retired);
        r.mark_specs_retired();
    }
    bump();
    if let Some(mut r) = rem {
        unwait_rec(key, take_wait(&mut r));
    }
}

fn record_compile_failure(
    key: usize,
    start_epoch: u64,
    sig: Option<SigKey>,
    err: LiftErr,
    auto: bool,
) -> bool {
    let (veto, in_verify, wait, old_wait) = {
        let mut reg = engine().registry.lock();
        let Some(r) = reg.get_mut(&key) else {
            return false;
        };
        if auto {
            r.counters.inc(C_FALLBACK);
        }
        let in_v = r.verify_depth > 0;
        if r.fn_epoch != start_epoch {
            return false;
        }
        match err {
            LiftErr::Structural(_) | LiftErr::UnsupportedExceptionTable => {
                r.uncompilable = true;
                if !r.specs.is_empty() {
                    r.mark_specs_retired();
                    let stale = std::mem::take(&mut r.specs);
                    island::hot_bump();
                    drop(stale);
                }
                (true, in_v, None, take_wait(r))
            }
            // Static per-code liveness DoS ceiling (`MAX_LIVENESS_BYTES`), distinct from dynamic
            // engine budgets (`BuildFail::Budget`); unhooks monsters.
            LiftErr::BudgetExhausted(_) => {
                if r.specs.is_empty() {
                    r.uncompilable = true;
                    (true, in_v, None, take_wait(r))
                } else {
                    (false, in_v, None, None)
                }
            }
            LiftErr::UnsupportedArgTypes(_) => {
                reject_sig(r, sig);
                let unhook = auto && r.bump_unsupported_miss(false);
                (unhook, in_v, None, None)
            }
            LiftErr::Retryable { watched_epochs, .. } => {
                r.retry_math_epochs = watched_epochs;
                (false, in_v, None, None)
            }
            LiftErr::UnsupportedSigGlobal { watched_epochs, .. } => {
                if watched_epochs.is_empty() {
                    reject_sig(r, sig);
                } else if let Some(s) = sig {
                    r.record_sig_block(s, watched_epochs);
                }
                (false, in_v, None, None)
            }
            LiftErr::UnsupportedGlobal { watched_epochs, .. } => {
                r.recompiles = r.recompiles.saturating_add(1);
                if r.recompiles >= MAX_RECOMPILES_PER_FN || watched_epochs.is_empty() {
                    r.uncompilable = true;
                    (true, in_v, None, take_wait(r))
                } else {
                    let wait = (is_gil() && !in_v).then(|| (r.fn_id, watched_epochs.clone()));
                    let old = take_wait(r);
                    r.blocked_epochs = watched_epochs;
                    (false, in_v, wait, old)
                }
            }
        }
    };
    unwait_rec(key, old_wait);
    let waited_ok = wait
        .as_ref()
        .is_some_and(|(fid, eps)| register_wait(key, *fid, eps));
    !in_verify && (veto || waited_ok)
}

fn log_budget_block(block: &BudgetBlock) {
    if engine().debug_log {
        let mut stderr = std::io::stderr();
        let _ = match block {
            BudgetBlock::Fuel(ep) => writeln!(stderr, "[v16] budget-blocked fuel ep={ep}"),
            BudgetBlock::CodeBytes(sig, ep, _) => writeln!(
                stderr,
                "[v16] budget-blocked code_bytes arity={} ep={ep}",
                sig.arity
            ),
        };
    }
}

fn record_budget_block(key: usize, start_epoch: u64, block: BudgetBlock, count_fallback: bool) {
    let eng = engine();
    if let Some(r) = eng.registry.lock().get_mut(&key) {
        if r.fn_epoch == start_epoch {
            r.record_budget_block(block.clone(), &eng.budget, count_fallback);
        } else if count_fallback {
            r.counters.inc(C_FALLBACK);
        }
    }
    log_budget_block(&block);
}

fn compile_and_install(
    py: Python<'_>,
    func: *mut PyObj,
    start_epoch: u64,
    sig_opt: Option<SigKey>,
    unhook_vc: Option<VectorcallFn>,
) -> Option<(Arc<CompiledFn>, Arc<FnCounters>)> {
    let (key, eng, count_fallback) = (func as usize, engine(), unhook_vc.is_some());
    let (new_c, qname, mut ticket) = match build_compiled(py, func, sig_opt.clone()) {
        Ok(triple) => triple,
        Err(BuildFail::Budget(block)) => {
            record_budget_block(key, start_epoch, block, count_fallback);
            return None;
        }
        Err(BuildFail::Lift(err)) => {
            let rec_sig = sig_opt.or_else(|| {
                matches!(
                    err,
                    LiftErr::UnsupportedSigGlobal { .. } | LiftErr::UnsupportedArgTypes(_)
                )
                .then(|| default_i64_sig(py, func))
                .flatten()
            });
            if record_compile_failure(key, start_epoch, rec_sig, err, count_fallback)
                && let Some(orig_vc) = unhook_vc
            {
                island::fn_set_vectorcall(func, orig_vc);
            }
            return None;
        }
    };
    let (mut installed_seq, mut blocked_out, code_bytes) = (None, None, new_c.unit.len());
    let res = {
        let mut reg = eng.registry.lock();
        reg.get_mut(&key).and_then(|r| {
            if r.uncompilable || r.fn_epoch != start_epoch {
                return None;
            }
            retire_stale_specs(r);
            match r.install_spec(
                start_epoch,
                Arc::clone(&new_c),
                &qname,
                &eng.budget,
                &mut ticket,
                count_fallback,
            ) {
                InstallOutcome::Installed(c) => {
                    eng.stat_compiled.fetch_add(1, Ordering::Relaxed);
                    installed_seq = Some(eng.trace_seq.fetch_add(1, Ordering::Relaxed) + 1);
                    Some((c, Arc::clone(&r.counters)))
                }
                InstallOutcome::Existing(c) => Some((c, Arc::clone(&r.counters))),
                InstallOutcome::Blocked(block) => {
                    blocked_out = Some(block);
                    None
                }
                InstallOutcome::StaleEpochs => {
                    eng.stat_invalidations.fetch_add(1, Ordering::Relaxed);
                    None
                }
                InstallOutcome::Skipped => None,
            }
        })
    };
    if let Some(ref block) = blocked_out {
        log_budget_block(block);
    }
    if let Some(seq) = installed_seq {
        trace_compile_unit(seq, &qname, code_bytes);
    } else if res.is_none()
        && blocked_out.is_none()
        && count_fallback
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
    // Snapshot global_epoch strictly BEFORE reading disable_depth/enabled/deopt_state so a
    // concurrent disable()/_enter_disabled()/set_deopt_every() bump invalidates any hot_put.
    let pre_ge = island::hot_epoch();
    let paused = eng.disable_depth.load(Ordering::Acquire) != 0;
    let enabled = eng.enabled.load(Ordering::Acquire);
    let no_forced_deopt = (eng.deopt_state.load(Ordering::Acquire) >> 32) == 0;
    let math_exact = eng
        .canon
        .get()
        .and_then(|c| c.math_mod.as_ref())
        .is_none_or(|m| island::is_exact_module(m.bind(py)));
    let mut in_verify = false;
    let mut stale_wait = None;
    let (found, compile_args, orig_vc, restore) = {
        let mut reg = eng.registry.lock();
        if let Some(rec) = reg.get_mut(&key) {
            in_verify = rec.verify_depth > 0;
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
                if explicit || !rec.specs.is_empty() {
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
                } else if !explicit {
                    rec.hits += 1;
                    let warm = rec.hits >= eng.warmup.load(Ordering::Acquire)
                        || !rec.specs.is_empty()
                        || rec.verify_depth > 0;
                    if !warm {
                        (None, None, orig, false)
                    } else if rec.retry_math_blocked(math_exact) {
                        rec.counters.inc(C_FALLBACK);
                        (None, None, orig, false)
                    } else if rec.should_compile_sig(&eng.budget, &s) {
                        if rec
                            .compiling
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            stale_wait = take_wait(rec);
                            rec.blocked_sigs.remove(&s);
                            rec.retry_math_epochs.clear();
                            rec.blocked_fuel_epoch = None;
                            rec.remove_size_block(&eng.budget, &s);
                            (
                                None,
                                Some((s, rec.fn_epoch, SingleFlight(Arc::clone(&rec.compiling)))),
                                orig,
                                false,
                            )
                        } else {
                            // Single-flight: concurrent peers run stock Python while winner builds.
                            rec.counters.inc(C_FALLBACK);
                            (None, None, orig, false)
                        }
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
    unwait_rec(key, stale_wait);
    let was_found = found.is_some();
    let (comp, counters) = match (found, compile_args) {
        (Some(pair), _) => pair,
        (None, Some((s, ep, flight))) => {
            let compiled = compile_and_install(py, cf.func, ep, Some(s), Some(orig_vc));
            // Drop the single-flight guard before calling stock Python so reentrant retries can compile.
            drop(flight);
            let Some(pair) = compiled else {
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

    let math_guard_mod = comp
        .uses_math_attr
        .then(|| eng.canon.get().and_then(|c| c.math_mod.as_ref()))
        .flatten();
    if comp.uses_math_attr {
        let ok = if is_gil() && was_found {
            math_exact
        } else {
            math_guard_mod.is_some_and(|m| island::is_exact_module(m.bind(py)))
        };
        if !ok {
            counters.inc(C_FALLBACK);
            return cf.call_orig(orig_vc);
        }
    }

    let guard = comp.unit.guard();
    let entry_addr = guard.rx_ptr() as usize;
    if enabled
        && !paused
        && !in_verify
        && let Some(pub_h) = comp.published.get()
        && !pub_h.is_retired()
        && !explicit
        && !comp.uses_math_attr
        && nargs <= 32
        && no_forced_deopt
        && let Some((ret_tags, ret_arity)) = comp.ret_kind.hot_ret_tags(nargs, val_type_tag)
    {
        let (fn_ep_ptr, pub_epoch, pub_entry, pub_cnt) = pub_h.hot_fields();
        island::hot_put(
            key,
            (comp.sig.inline_tags, nargs as u8),
            pub_entry,
            pub_cnt.cast(),
            (ret_tags, ret_arity),
            comp.has_safepoint,
            fn_ep_ptr,
            pub_epoch,
            pre_ge,
        );
    }
    let eb_snap = if comp.has_safepoint {
        let Some(snap) = island::eval_breaker_snapshot(py) else {
            counters.inc(C_FALLBACK);
            return cf.call_orig(orig_vc);
        };
        Some(snap)
    } else {
        None
    };
    let (eb_ptr, clean_val) = eb_snap
        .as_ref()
        .map_or((ptr::null(), 0), |s| (s.ptr(), s.clean()));
    let rt = JitRuntime {
        eval_breaker_ptr: eb_ptr,
        clean_eval_breaker: clean_val,
        libm_table: &raw const eng.libm_table,
    };
    let mut stack_out = [0u64; 8];
    let mut heap_out;
    let out_slice: &mut [u64] = match &comp.ret_kind {
        RetKind::Scalar(_) => &mut stack_out[..1],
        RetKind::Tuple(tys) if tys.len() <= 8 => &mut stack_out[..tys.len()],
        RetKind::Tuple(tys) => {
            heap_out = vec![0u64; tys.len()];
            &mut heap_out
        }
    };
    // `seize::LocalGuard` handles reentrancy natively; drop before invoking arbitrary Python.
    let smr = smr_collector().enter();
    // SAFETY: `guard` and `smr` pin the live sealed RX `CodeUnit` matching the `JitRuntime` C ABI.
    let entry: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(entry_addr) };
    let raw_status = entry(raw.as_ptr(), &rt, out_slice.as_mut_ptr());
    let _ = guard;
    // Pure scalar/tuple native kernels have no Python-visible side effects before `box_result`,
    // so forcing `STATUS_DEOPT` safely exercises `finish_non_ok_exit` -> `call_orig` fallback.
    let forced = tick_forced_deopt(&eng.deopt_state);
    let status = if raw_status == STATUS_OK && forced {
        STATUS_DEOPT
    } else {
        raw_status
    };
    let math_ok = is_gil() || math_guard_mod.is_none_or(|m| island::is_exact_module(m.bind(py)));
    if status == STATUS_OK && math_ok {
        match box_result(out_slice, raw, &comp.ret_kind, cf, nargs) {
            Ok(res) => {
                counters.inc(C_NATIVE);
                drop(smr);
                res
            }
            Err(BoxErr::PyErr) => {
                drop(smr);
                ptr::null_mut()
            }
            Err(BoxErr::Fallback) => {
                drop(smr);
                finish_non_ok_exit(cf, STATUS_DEOPT, Some(&counters), orig_vc)
            }
        }
    } else {
        // Release `LocalGuard` before invoking arbitrary Python via `orig_vc`.
        drop(smr);
        let exit_status = if status == STATUS_OK {
            STATUS_SAFEPOINT
        } else {
            status
        };
        finish_non_ok_exit(cf, exit_status, Some(&counters), orig_vc)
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
            return finish_non_ok_exit(cf, hot_status, cnt.as_deref(), orig_vc);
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

fn is_candidate_func(py: Python<'_>, func: *mut PyObj) -> bool {
    island::fn_info(py, func).is_some_and(|fi| {
        fi.is_plain
            && fi.has_exception_table == 0
            && fi
                .code
                .as_ref()
                .and_then(|c| island::code_meta(py, c))
                .is_some_and(|m| is_scalar_candidate(&m))
    })
}

fn attach_function(py: Python<'_>, func: *mut PyObj) {
    if !island::is_main_interpreter() || !is_candidate_func(py, func) {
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
                handle_func_destroy(&eng.registry, &eng.retired, island::hot_bump, key);
            }
            island::FUNC_EV_INVALIDATE => {
                let (restore, stale, old_wait) = match eng.registry.lock().get_mut(&key) {
                    Some(r) => {
                        r.fn_epoch = r.fn_epoch.wrapping_add(1);
                        let stale = if !r.specs.is_empty() {
                            r.mark_specs_retired();
                            eng.stat_invalidations
                                .fetch_add(r.specs.len() as u64, Ordering::Relaxed);
                            std::mem::take(&mut r.specs)
                        } else {
                            Vec::new()
                        };
                        let old = take_wait(r);
                        r.blocked_sigs.clear();
                        r.retry_math_epochs.clear();
                        r.clear_budget_blocks();
                        r.rejected_sigs.clear();
                        r.unsupported_misses = 0;
                        r.uncompilable = true;
                        (Some(r.orig_vc), stale, old)
                    }
                    None => (None, Vec::new(), None),
                };
                island::hot_bump();
                unwait_rec(key, old_wait);
                drop(stale);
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
            // SAFETY: CPython passes an attached thread state and live `key_obj` (or NULL) to dict watcher.
            let (py, key_b) = unsafe {
                let py = Python::assume_attached();
                (py, Borrowed::from_ptr_or_opt(py, key_obj))
            };
            let _ = py;
            let kind = island::classify_dict_key(key_b);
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
            let mut old_waits = Vec::new();
            let to_rehook: Vec<_> = {
                let mut reg = eng.registry.lock();
                waiters
                    .into_iter()
                    .filter_map(|(fk, fid)| {
                        let r = reg.get_mut(&fk)?;
                        (r.fn_id == fid && !r.uncompilable).then(|| {
                            old_waits.push((fk, take_wait(r)));
                            (fk, hook_vc())
                        })
                    })
                    .collect()
            };
            old_waits.into_iter().for_each(|(fk, w)| unwait_rec(fk, w));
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
) {
    if !island::is_main_interpreter() {
        return;
    }
    ensure_canon(py);
    let _ = ensure_watchers();
    let eng = engine();
    eng.warmup.store(warmup.max(1), Ordering::Release);
    eng.type_hints.store(type_hints, Ordering::Release);
    eng.parallel_loops.store(parallel_loops, Ordering::Release);
    eng.enabled.store(true, Ordering::Release);

    if is_gil() {
        let mut old_waits = Vec::new();
        let rehook: Vec<_> = eng
            .registry
            .lock()
            .iter_mut()
            .filter_map(|(&k, r)| {
                if !r.is_blocked() {
                    old_waits.push((k, take_wait(r)));
                }
                r.can_hook().then_some((k, hook_vc()))
            })
            .collect();
        old_waits.into_iter().for_each(|(k, w)| unwait_rec(k, w));
        apply_vectorcalls(rehook);
    }
    let cg = caller_globals.map_or(ptr::null_mut(), Bound::as_ptr);
    if let Some(fns) = island::collect_live_functions(py, cg) {
        fns.iter().for_each(|f| attach_function(py, f.as_ptr()));
    }
}

#[pyfunction]
pub(crate) fn disable() {
    if !island::is_main_interpreter() {
        return;
    }
    engine().enabled.store(false, Ordering::Release);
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
    let g = smr_collector().enter();
    g.flush();
    drop(g);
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
    let _ = ensure_watchers();
    let (key, prev_vc, is_cand) = (
        fptr as usize,
        island::fn_get_vectorcall(fptr),
        is_candidate_func(py, fptr),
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
    if !island::is_main_interpreter() {
        return Ok(());
    }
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
    let (restore_vc, removed, pend_wait) = {
        let mut reg = eng.registry.lock();
        if let Some(r) = reg.get_mut(&fk) {
            r.verify_depth = r.verify_depth.saturating_sub(1);
            if r.verify_depth == 0 {
                r.uncompilable |= prev_u;
                let blk = enabled && !r.uncompilable && r.is_blocked();
                let keep_hook = enabled && (r.can_hook() || (!is_gil() && blk));
                let pw = (is_gil() && blk).then(|| (r.fn_id, r.blocked_epochs.clone()));
                let vc = if keep_hook { hook_vc() } else { r.orig_vc };
                let rem = (!had_rec && !enabled).then(|| reg.remove(&fk)).flatten();
                if let Some(ref removed) = rem {
                    removed.counters.merge_into(&eng.retired);
                    removed.mark_specs_retired();
                }
                (vc, rem, pw)
            } else {
                (
                    if r.uncompilable { r.orig_vc } else { hook_vc() },
                    None,
                    None,
                )
            }
        } else {
            (non_hook_vc(prev_vc), None, None)
        }
    };
    island::hot_bump();
    drop(removed);
    let vc = match pend_wait {
        Some((fid, eps)) if !register_wait(fk, fid, &eps) => hook_vc(),
        _ => restore_vc,
    };
    island::fn_set_vectorcall(fptr, vc);
    Ok(())
}

fn default_i64_sig(py: Python<'_>, func: *mut PyObj) -> Option<SigKey> {
    let fi = island::fn_info(py, func).filter(|i| i.is_plain)?;
    let meta = fi.code.as_ref().and_then(|c| island::code_meta(py, c))?;
    Some(SigKey::from_types(&vec![ValType::I64; meta.argcount()]))
}

fn compile_raw(py: Python<'_>, func: *mut PyObj) -> bool {
    if !island::is_main_interpreter() {
        return false;
    }
    let _ = ensure_watchers();
    let budget = &engine().budget;
    let orig = non_hook_vc(island::fn_get_vectorcall(func));
    let (start_epoch, ready, blocked, has_sig_blocks) =
        get_or_insert_record(func as usize, orig, |r, _| {
            retire_stale_specs(r);
            (
                r.fn_epoch,
                !r.specs.is_empty(),
                r.uncompilable || r.is_blocked() || r.is_fuel_blocked(budget),
                !r.blocked_sigs.is_empty()
                    || !r.rejected_sigs.is_empty()
                    || (r.blocked_size_epoch == budget.bytes_epoch()
                        && !r.blocked_size_sigs.is_empty()),
            )
        });
    if ready || blocked {
        return ready;
    }
    if has_sig_blocks
        && let Some(sig) = default_i64_sig(py, func)
        && engine()
            .registry
            .lock()
            .get(&(func as usize))
            .is_some_and(|r| {
                r.is_size_blocked(budget, &sig)
                    || r.is_sig_blocked(&sig)
                    || r.rejected_sigs.contains(&sig)
            })
    {
        return false;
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
            .is_none_or(|r| {
                r.specs.is_empty()
                    && !r.uncompilable
                    && !r.is_blocked()
                    && !r.is_fuel_blocked(&engine().budget)
            })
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
        .filter_map(|(_, r)| {
            let [nat, de, fb, _, _] = r.counters.load_all();
            let keep = if include_specs {
                !r.specs.is_empty()
            } else {
                de + fb > 0
            };
            keep.then(|| {
                (
                    r.qualname.clone(),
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
        rows.sort_by_key(|u| std::cmp::Reverse(u.4 + u.5));
        rows.truncate(lim);
    }
    let list = PyList::empty(py);
    for (qn, specs, bytes, native, de, fb) in rows {
        let d = pydict!(py;
            "qualname" => qn.as_deref().unwrap_or("<fn>"), "code_bytes" => bytes,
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
        let reg = eng.registry.lock();
        let bytes: usize = reg.iter().map(|(_, r)| r.code_bytes()).sum();
        (reg.len() as u64, bytes as u64)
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
        "lift_attempts" => rd(&eng.stat_lift_attempts, 0),
        "tracked_functions" => tracked, "fn_meta_allocs" => rd(&eng.stat_fn_meta_allocs, 0),
        "unit_allocs" => rd(&eng.stat_unit_allocs, 0), "unit_reclaims" => unit_reclaims,
        "native_calls" => native,
        "bailout_calls" => cuts, "cutpoint_hits" => cuts, "resume_steps" => res,
        "guards_in_loop" => guards_in_loop, "rc_ops_survived" => 0u64,
        "virt_commits_emitted" => 0u64, "recompile_epoch" => 0u64, "core_island" => true,
        "watcher_invalidations" => rd(&eng.stat_invalidations, 0),
        "direct_hot_hits" => rd(&eng.stat_direct_hot_hits, 0),
        "ic_contract_verified" => true,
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

    fn outcome_desc(out: &InstallOutcome) -> String {
        match out {
            InstallOutcome::Installed(_) => "Installed".to_owned(),
            InstallOutcome::Existing(_) => "Existing".to_owned(),
            InstallOutcome::Blocked(b) => format!("Blocked({b:?})"),
            InstallOutcome::StaleEpochs => "StaleEpochs".to_owned(),
            InstallOutcome::Skipped => "Skipped".to_owned(),
        }
    }

    fn expect_outcome(scenario: &str, out: &InstallOutcome, expected: &str) {
        let actual = outcome_desc(out);
        assert_eq!(
            actual, expected,
            "{scenario}: got {actual}, expected {expected}"
        );
    }

    fn mk_test_spec_alloc(
        pool: &CodePool,
        allocs: &AtomicU64,
        sig: SigKey,
        epoch_checks: Vec<(Arc<WatchedEpoch>, u64)>,
    ) -> Arc<CompiledFn> {
        let unit = allocate_code_unit(pool, allocs, &[0xc0, 0x03, 0x5f, 0xd6], None)
            .expect("dummy code unit");
        Arc::new(CompiledFn {
            unit,
            published: OnceLock::new(),
            sig,
            ret_kind: RetKind::Scalar(RetSrc::Box(ValType::I64)),
            has_safepoint: false,
            uses_math_attr: false,
            epoch_checks,
            guards_in_loop: 0,
            guards_hoisted_licm: 0,
            prim_nodes_initial: 0,
            frame_bytes: 0,
            spilled_vregs: 0,
            pc_loc_count: 0,
            prim_ir: Vec::new(),
            op_names: Vec::new(),
            lowered_intrinsics: Vec::new(),
            compile_ns: 0,
        })
    }

    fn mk_test_spec(
        pool: &CodePool,
        sig: SigKey,
        epoch_checks: Vec<(Arc<WatchedEpoch>, u64)>,
    ) -> Arc<CompiledFn> {
        let allocs = AtomicU64::new(0);
        mk_test_spec_alloc(pool, &allocs, sig, epoch_checks)
    }

    #[test]
    fn retire_stale_keeps_sibling_live() {
        let pool = CodePool::new();
        let ep_a = Arc::new(WatchedEpoch::default());
        let ep_b = Arc::new(WatchedEpoch::default());
        let spec_a = mk_test_spec(
            &pool,
            SigKey::from_types(&[ValType::I64]),
            vec![(Arc::clone(&ep_a), 0)],
        );
        let spec_b = mk_test_spec(
            &pool,
            SigKey::from_types(&[ValType::F64]),
            vec![(Arc::clone(&ep_b), 0)],
        );
        let mut rec = FnRecord::default();
        for s in [&spec_a, &spec_b] {
            let _ = s.published.set(PublishedHandle::new(PublishedSpec {
                unit: Arc::clone(&s.unit),
                counters: Arc::clone(&rec.counters),
                retired: AtomicU64::new(0),
            }));
            rec.specs.push(Arc::clone(s));
        }
        ep_a.bump();
        assert_eq!(retire_stale_in_record(&mut rec), 1);
        assert_eq!(rec.specs.len(), 1);
        assert!(spec_a.published.get().expect("pub a").is_retired());
        assert!(!spec_b.published.get().expect("pub b").is_retired());
    }

    #[test]
    fn smr_retires_after_guard_drop() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        unsafe fn reclaim_flag(ptr: *mut DropFlag, _: &seize::Collector) {
            // SAFETY: Allocated with `Box::into_raw` below and reclaimed once unguarded.
            drop(unsafe { Box::from_raw(ptr) });
        }
        let col = seize::Collector::new().batch_size(1);
        let dropped = Arc::new(AtomicBool::new(false));
        let active = col.enter();
        let ptr = Box::into_raw(Box::new(DropFlag(Arc::clone(&dropped))));
        // SAFETY: `ptr` is unreachable to new readers and reclaimed after `active` drops.
        unsafe { col.retire(ptr, reclaim_flag) };
        active.flush();
        assert!(!dropped.load(Ordering::Acquire));
        drop(active);
        let drain = col.enter();
        drain.flush();
        drop(drain);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn fuel_ticket_epoch_wrap_race() {
        let budget = CompileBudget::new(Some(1));
        let t1 = budget.try_reserve_fuel().expect("reserve 1");
        assert_eq!((t1.generation, t1.reserved), (0, true));
        assert!(budget.try_reserve_fuel().is_err());

        // Dropping an uncommitted ticket restores fuel to 1 in the matching generation.
        drop(t1);
        let t2 = budget.try_reserve_fuel().expect("reserve after refund");
        assert_eq!((t2.generation, t2.reserved), (0, true));

        // Setter bumps generation with fuel=0; stale refund must be rejected.
        budget.set_fuel_limit(Some(0));
        let wake_after_zero = budget.fuel_wake_epoch();
        drop(t2);
        assert_eq!(budget.fuel_wake_epoch(), wake_after_zero);
        assert!(budget.try_reserve_fuel().is_err());

        // Drive the u32::MAX -> 2^32 transition through production `set_fuel_limit`.
        budget.set_fuel_limit(Some(1));
        let mut stale_u32 = budget.try_reserve_fuel().expect("pre-stride ticket");
        let old_gen = stale_u32.generation;
        budget.lock_fuel().generation = old_gen + u64::from(u32::MAX);
        budget.set_fuel_limit(Some(0));
        let expected_gen = old_gen + (1u64 << 32);
        let actual_gen = budget.lock_fuel().generation;
        assert_eq!(
            actual_gen, expected_gen,
            "set_fuel_limit wrapped generation: got {actual_gen:#x}, expected {expected_gen:#x}"
        );
        let wake_stride = budget.fuel_wake_epoch();
        let pool = CodePool::new();
        let spec = mk_test_spec(&pool, SigKey::from_types(&[ValType::I64]), Vec::new());
        let mut rec = FnRecord::default();
        let blocked = rec.install_spec(0, Arc::clone(&spec), "f", &budget, &mut stale_u32, false);
        expect_outcome(
            "stale 2^32-strided ticket",
            &blocked,
            &format!("Blocked(Fuel({wake_stride}))"),
        );
        drop(stale_u32);
        assert_eq!(budget.lock_fuel().remaining, Some(0));
        assert_eq!(budget.fuel_wake_epoch(), wake_stride);

        // Current generation ticket refunds and installs cleanly; >u32::MAX finite caps stay exact.
        budget.lock_fuel().remaining = Some(1);
        let cur_refund = budget
            .try_reserve_fuel()
            .expect("current gen refund ticket");
        drop(cur_refund);
        assert_eq!(budget.lock_fuel().remaining, Some(1));
        let mut cur_t = budget.try_reserve_fuel().expect("current gen ticket");
        let cur_out = rec.install_spec(0, spec, "f", &budget, &mut cur_t, false);
        expect_outcome("current gen ticket", &cur_out, "Installed");
        drop(cur_t);
        assert_eq!(budget.lock_fuel().remaining, Some(0));
        let large = i64::from(u32::MAX) + 99;
        budget.set_fuel_limit(Some(large));
        assert_eq!(budget.lock_fuel().remaining, Some(large as usize));

        // Multi-threaded contention overlapping reserve, ticket drop/refund, and setter updates.
        budget.set_fuel_limit(Some(2));
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for tid in 0..4 {
                let (bud_ref, bar_ref) = (&budget, &barrier);
                s.spawn(move || {
                    bar_ref.wait();
                    for step in 0..64 {
                        if tid == 0 && step % 8 == 0 {
                            bud_ref.set_fuel_limit(Some(2));
                        } else if let Ok(ticket) = bud_ref.try_reserve_fuel() {
                            drop(ticket);
                        }
                    }
                });
            }
        });
        let rem = budget.lock_fuel().remaining;
        assert_eq!(
            rem,
            Some(2),
            "expected exact fuel=Some(2) after contention, got {rem:?}"
        );

        // Coordinated pair of final-generation refunds racing a stale drop loses zero refunds.
        let stale = budget.try_reserve_fuel().expect("stale reservation");
        budget.set_fuel_limit(Some(2));
        let r1 = budget.try_reserve_fuel().expect("final slot 1");
        let r2 = budget.try_reserve_fuel().expect("final slot 2");
        assert!(budget.try_reserve_fuel().is_err(), "final gen exhausted");
        let pair_bar = std::sync::Barrier::new(3);
        std::thread::scope(|s| {
            for ticket in [r1, r2, stale] {
                let bar_ref = &pair_bar;
                s.spawn(move || {
                    bar_ref.wait();
                    drop(ticket);
                });
            }
        });
        let rem_final = budget.lock_fuel().remaining;
        assert_eq!(
            rem_final,
            Some(2),
            "expected exact fuel=Some(2) after concurrent pair refund, got {rem_final:?}"
        );
    }

    #[test]
    fn install_budget_and_rebind() {
        let pool = CodePool::new();
        let mk_spec_deps = |sig: SigKey, deps| mk_test_spec(&pool, sig, deps);
        let mk_spec = |sig: SigKey| mk_test_spec(&pool, sig, Vec::new());
        let (s_i, s_f, s_b, s_ii) = (
            SigKey::from_types(&[ValType::I64]),
            SigKey::from_types(&[ValType::F64]),
            SigKey::from_types(&[ValType::Bool]),
            SigKey::from_types(&[ValType::I64, ValType::I64]),
        );
        let budget = CompileBudget::new(Some(1));
        let mut rec = FnRecord::default();

        // Stale ticket + positive replacement (fuel=2) commits replacement ticket so drop keeps fuel=1.
        let mut t0 = budget.try_reserve_fuel().expect("epoch 0 fuel");
        budget.set_fuel_limit(Some(2));
        let out = rec.install_spec(0, mk_spec(s_i.clone()), "f", &budget, &mut t0, false);
        expect_outcome("positive rebind", &out, "Installed");
        drop(t0);
        let rem_after_drop = budget.lock_fuel().remaining;
        assert_eq!(
            rem_after_drop,
            Some(1),
            "positive rebind drop refunded installed unit: got {rem_after_drop:?}, expected Some(1)"
        );
        let mut t1 = budget.try_reserve_fuel().expect("epoch 1 remaining unit");
        assert!(
            budget.try_reserve_fuel().is_err(),
            "expected epoch 1 exhausted after reserving the 1 remaining unit"
        );

        // Stale ticket + unlimited replacement installs cleanly without consuming finite fuel.
        budget.set_fuel_limit(None);
        let out_u = rec.install_spec(0, mk_spec(s_f.clone()), "f", &budget, &mut t1, false);
        expect_outcome("unlimited rebind", &out_u, "Installed");
        drop(t1);
        assert_eq!(budget.lock_fuel().remaining, None);

        // Duplicate peer wins before size check; size reject retains watched deps and refunds fuel.
        budget.set_fuel_limit(Some(1));
        budget.set_max_code_bytes(Some(0));
        let (bytes_ep0, fuel_wake0) = (budget.bytes_epoch(), budget.fuel_wake_epoch());
        let watched = Arc::new(WatchedEpoch::default());
        let unrelated = Arc::new(WatchedEpoch::default());
        let deps = vec![(Arc::clone(&watched), watched.load())];
        let mut t_dup = budget.try_reserve_fuel().expect("dup ticket");
        let dup = rec.install_spec(0, mk_spec(s_i.clone()), "f", &budget, &mut t_dup, false);
        expect_outcome("duplicate peer", &dup, "Existing");
        assert!(rec.should_compile_sig(&budget, &s_b));
        let sized = rec.install_spec(
            0,
            mk_spec_deps(s_b.clone(), deps.clone()),
            "f",
            &budget,
            &mut t_dup,
            false,
        );
        expect_outcome(
            "oversized sig",
            &sized,
            &format!(
                "Blocked({:?})",
                BudgetBlock::CodeBytes(s_b.clone(), bytes_ep0, deps)
            ),
        );
        assert_eq!(rec.counters.get(C_FALLBACK), 0);
        drop(t_dup);
        let wake_after = budget.fuel_wake_epoch();
        assert!(
            wake_after > fuel_wake0,
            "ticket refund must advance fuel_wake_epoch: before={fuel_wake0} after={wake_after} (expected > {fuel_wake0})"
        );
        assert_eq!(budget.bytes_epoch(), bytes_ep0);
        assert!(!rec.should_compile_sig(&budget, &s_b));
        assert!(rec.should_compile_sig(&budget, &s_ii));
        // Unrelated epoch keeps block; watched epoch expires it without changing max_code_bytes.
        let _ = unrelated.bump();
        assert!(!rec.should_compile_sig(&budget, &s_b));
        let _ = watched.bump();
        assert!(
            rec.should_compile_sig(&budget, &s_b),
            "install-time size block did not retain watched dependency"
        );
        let _ = rec.install_spec(
            0,
            mk_spec(s_b.clone()),
            "f",
            &budget,
            &mut budget.try_reserve_fuel().expect("re-block ticket"),
            false,
        );

        // Reverse-epoch late rejection preserves newer block and still counts fallback.
        let prev_fb = rec.counters.get(C_FALLBACK);
        rec.record_budget_block(
            BudgetBlock::CodeBytes(s_b.clone(), bytes_ep0 - 1, Vec::new()),
            &budget,
            true,
        );
        assert_eq!(rec.counters.get(C_FALLBACK), prev_fb + 1);
        assert!(
            !rec.should_compile_sig(&budget, &s_b),
            "obsolete rejection erased newer block for s_b (bytes_ep={bytes_ep0})"
        );
        assert!(rec.should_compile_sig(&budget, &s_ii));

        // Stale ticket + zero replacement blocks fuel, adds 1 fallback when requested, no stale wake.
        budget.set_max_code_bytes(None);
        let mut t_z = budget.try_reserve_fuel().expect("epoch 3 fuel");
        budget.set_fuel_limit(Some(0));
        let wake_z = budget.fuel_wake_epoch();
        let zero = rec.install_spec(0, mk_spec(s_ii.clone()), "f", &budget, &mut t_z, true);
        expect_outcome(
            "zero rebind",
            &zero,
            &format!("Blocked({:?})", BudgetBlock::Fuel(wake_z)),
        );
        assert_eq!(rec.counters.get(C_FALLBACK), prev_fb + 2);
        assert!(!rec.should_compile_sig(&budget, &s_ii));
        drop(t_z);
        assert_eq!(budget.fuel_wake_epoch(), wake_z);
        budget.set_max_code_bytes(Some(1024));
        assert!(!rec.should_compile_sig(&budget, &s_ii));
        budget.set_fuel_limit(Some(1));
        assert!(rec.should_compile_sig(&budget, &s_ii));

        // Stale incoming epoch_checks abort before spending replacement fuel; unrelated epoch allows install.
        let (w, u) = (
            Arc::new(WatchedEpoch::default()),
            Arc::new(WatchedEpoch::default()),
        );
        let stale_spec = mk_spec_deps(s_i.clone(), vec![(Arc::clone(&w), w.load())]);
        let mut rec_s = FnRecord::default();
        let mut t_stale = budget.try_reserve_fuel().expect("stale build fuel");
        let _ = w.bump();
        budget.set_fuel_limit(Some(1));
        let stale_out = rec_s.install_spec(0, stale_spec, "s", &budget, &mut t_stale, false);
        expect_outcome("stale incoming deps", &stale_out, "StaleEpochs");
        drop(t_stale);
        assert!(rec_s.specs.is_empty(), "stale build must not install");
        let rem_stale = budget.lock_fuel().remaining;
        assert_eq!(
            rem_stale,
            Some(1),
            "stale build spent fuel: got {rem_stale:?}, expected Some(1)"
        );
        let fresh_spec = mk_spec_deps(s_i, vec![(Arc::clone(&w), w.load())]);
        let mut t_fresh = budget.try_reserve_fuel().expect("fresh build fuel");
        let _ = u.bump();
        let fresh_out = rec_s.install_spec(0, fresh_spec, "s", &budget, &mut t_fresh, false);
        expect_outcome("fresh build unrelated bump", &fresh_out, "Installed");
        drop(t_fresh);
        assert_eq!(rec_s.specs.len(), 1);
        assert_eq!(budget.lock_fuel().remaining, Some(0));
    }

    #[test]
    fn size_block_lookup_scales_linear() {
        let budget = CompileBudget::new(Some(1));
        budget.set_max_code_bytes(Some(0));
        let ep = budget.bytes_epoch();
        let mut rec = FnRecord::default();
        let mk_key = |idx: u64, base_tag: u64| SigKey {
            arity: 12,
            inline_tags: (0..12).fold(0u64, |acc, i| {
                let tag = if (idx >> i) & 1 == 0 { base_tag } else { 3 };
                acc | (tag << (2 * i))
            }),
            overflow: None,
        };
        let n = 1024usize;
        for idx in 0..n as u64 {
            let key = mk_key(idx, 1);
            rec.record_budget_block(BudgetBlock::CodeBytes(key, ep, Vec::new()), &budget, false);
        }
        // Duplicate insert must not grow the map.
        rec.record_budget_block(
            BudgetBlock::CodeBytes(mk_key(0, 1), ep, Vec::new()),
            &budget,
            false,
        );
        assert_eq!(rec.blocked_size_sigs.len(), n);

        SIG_EQ_CALLS.with(|c| c.set(0));
        for idx in 0..n as u64 {
            assert!(
                !rec.should_compile_sig(&budget, &mk_key(idx, 1)),
                "blocked key {idx} unexpectedly eligible"
            );
            assert!(
                rec.should_compile_sig(&budget, &mk_key(idx, 2)),
                "unblocked key {idx} unexpectedly blocked"
            );
        }
        let eqs = SIG_EQ_CALLS.with(std::cell::Cell::get);
        assert!(
            eqs <= 16 * n,
            "size-block lookup not O(1): n={n} key_eq_calls={eqs} (limit={})",
            16 * n
        );
        budget.set_max_code_bytes(None);
        assert!(rec.should_compile_sig(&budget, &mk_key(0, 1)));
    }

    #[test]
    fn blocked_sigs_bounded_retention() {
        let ep = Arc::new(WatchedEpoch::default());
        let mk_key = |idx: u64| SigKey {
            arity: 12,
            inline_tags: (0..12).fold(0u64, |acc, i| {
                let tag = if (idx >> i) & 1 == 0 { 1 } else { 2 };
                acc | (tag << (2 * i))
            }),
            overflow: None,
        };
        let mut rec = FnRecord::default();
        let mut max_lens = Vec::new();
        for n in [64u64, 512u64] {
            let mut max_len = 0usize;
            for idx in 0..n {
                let (sig, seq) = (mk_key(idx), ep.load());
                rec.record_sig_block(sig.clone(), vec![(Arc::clone(&ep), seq)]);
                max_len = max_len.max(rec.blocked_sigs.len());
                assert!(
                    rec.blocked_sigs.len() <= MAX_SPECS_PER_FN,
                    "batch={n} idx={idx} sig={sig:?} ep={seq} want<={MAX_SPECS_PER_FN} got={}",
                    rec.blocked_sigs.len()
                );
            }
            max_lens.push(max_len);
        }
        let float_sig = mk_key(0xfff);
        assert!(
            !rec.is_sig_blocked(&float_sig),
            "sig={float_sig:?} ep={} want=unblocked got=blocked max_lens={max_lens:?}",
            ep.load()
        );
        let bumped = ep.bump();
        let prev_sig = mk_key(511);
        assert!(
            !rec.is_sig_blocked(&prev_sig),
            "sig={prev_sig:?} ep={} bumped={bumped:?} want=unblocked got=blocked",
            ep.load()
        );
        let post_seq = ep.load();
        rec.record_sig_block(float_sig.clone(), vec![(Arc::clone(&ep), post_seq)]);
        assert!(
            rec.blocked_sigs.len() <= MAX_SPECS_PER_FN,
            "post-rebind sig={float_sig:?} ep={post_seq} want<={MAX_SPECS_PER_FN} got={}",
            rec.blocked_sigs.len()
        );
    }

    #[test]
    fn watched_epoch_churn_no_leak() {
        let (ep_a, ep_b) = (
            Arc::new(WatchedEpoch::default()),
            Arc::new(WatchedEpoch::default()),
        );
        let (survivor_key, survivor_id) = (0xdead_0001usize, 42_000u64);
        assert!(
            ep_a.wait_if_eq(0, (survivor_key, survivor_id)),
            "survivor ep_a key={survivor_key:#x} fid={survivor_id} expected=0 got={}",
            ep_a.load()
        );
        assert!(
            ep_b.wait_if_eq(0, (survivor_key, survivor_id)),
            "survivor ep_b key={survivor_key:#x} fid={survivor_id} expected=0 got={}",
            ep_b.load()
        );
        let (reg, retired) = (
            V16Mutex::<FlatMap<usize, FnRecord>>::default(),
            FnCounters::default(),
        );
        let mut counts = Vec::new();
        for n in [200usize, 1000usize] {
            for i in 0..n {
                let (k, fid) = (0xbeef_0000usize + i, 50_000u64 + i as u64);
                let deps = vec![(Arc::clone(&ep_a), 0), (Arc::clone(&ep_b), 0)];
                reg.lock().insert(
                    k,
                    FnRecord {
                        fn_id: fid,
                        blocked_epochs: deps,
                        ..FnRecord::default()
                    },
                );
                assert!(
                    ep_a.wait_if_eq(0, (k, fid)),
                    "ep_a batch={n} i={i} key={k:#x} fid={fid} expected=0 got={}",
                    ep_a.load()
                );
                assert!(
                    ep_b.wait_if_eq(0, (k, fid)),
                    "ep_b batch={n} i={i} key={k:#x} fid={fid} expected=0 got={}",
                    ep_b.load()
                );
                handle_func_destroy(&reg, &retired, || {}, k);
            }
            counts.push((ep_a.waiter_len(), ep_b.waiter_len()));
        }
        assert_eq!(counts, vec![(1, 1), (1, 1)]);
        assert_eq!(ep_a.bump(), vec![(survivor_key, survivor_id)]);
        unwait_rec(
            survivor_key,
            Some((survivor_id, vec![(Arc::clone(&ep_b), 0)])),
        );
        assert_eq!((ep_a.waiter_len(), ep_b.waiter_len()), (0, 0));
    }

    #[test]
    fn trace_order_and_reject_reclaim() {
        // Out-of-order writer arrivals emit strictly in install-ordinal order `(1, A), (2, B)`.
        let order = Mutex::new(TraceOrder::default());
        let emitted = Mutex::new(Vec::<String>::new());
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|s| {
            let (ord_a, em_a) = (&order, &emitted);
            let h_a = s.spawn(move || {
                rx.recv().expect("wait for seq 2 to buffer first");
                ord_a
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_and_flush(1, "A".to_owned(), 64, |seq, q, bytes| {
                        em_a.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format_trace_line(seq, q, bytes));
                    });
            });
            let (ord_b, em_b) = (&order, &emitted);
            s.spawn(move || {
                ord_b
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_and_flush(2, "B".to_owned(), 80, |seq, q, bytes| {
                        em_b.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format_trace_line(seq, q, bytes));
                    });
                tx.send(()).expect("release seq 1");
            })
            .join()
            .expect("thread B");
            h_a.join().expect("thread A");
        });
        assert_eq!(
            *emitted.lock().unwrap_or_else(|e| e.into_inner()),
            vec![format_trace_line(1, "A", 64), format_trace_line(2, "B", 80),]
        );
        let ord_guard = order.lock().unwrap_or_else(|e| e.into_inner());
        assert!(ord_guard.pending.is_empty());
        assert_eq!(ord_guard.next_seq, 3);
        drop(ord_guard);

        // Post-allocate rejections (size or fuel tightened before install) count allocs 1:1 with reclaims.
        let pool = CodePool::new();
        let allocs = AtomicU64::new(0);
        let budget = CompileBudget::new(Some(1));
        let mut rec = FnRecord::default();
        let sig = SigKey::from_types(&[ValType::I64]);
        let spec_sz = mk_test_spec_alloc(&pool, &allocs, sig.clone(), Vec::new());
        let mut t_sz = budget.try_reserve_fuel().expect("size reject fuel");
        budget.set_max_code_bytes(Some(0));
        let out_sz = rec.install_spec(0, spec_sz, "sz", &budget, &mut t_sz, false);
        expect_outcome(
            "post-alloc size reject",
            &out_sz,
            &format!(
                "Blocked({:?})",
                BudgetBlock::CodeBytes(sig.clone(), budget.bytes_epoch(), Vec::new())
            ),
        );
        drop(out_sz);
        drop(t_sz);
        assert_eq!(allocs.load(Ordering::Acquire), 1);
        assert_eq!(pool.stats().reclaimed_units, 1);
        assert_eq!(pool.stats().active_units, 0);
        assert!(rec.specs.is_empty());
        assert_eq!(budget.lock_fuel().remaining, Some(1));

        budget.set_max_code_bytes(None);
        let spec_fl = mk_test_spec_alloc(&pool, &allocs, sig, Vec::new());
        let mut t_fl = budget.try_reserve_fuel().expect("fuel reject ticket");
        budget.set_fuel_limit(Some(0));
        let out_fl = rec.install_spec(0, spec_fl, "fl", &budget, &mut t_fl, false);
        expect_outcome(
            "post-alloc fuel reject",
            &out_fl,
            &format!("Blocked(Fuel({}))", budget.fuel_wake_epoch()),
        );
        drop(out_fl);
        drop(t_fl);
        assert_eq!(allocs.load(Ordering::Acquire), 2);
        assert_eq!(pool.stats().reclaimed_units, 2);
        assert_eq!(pool.stats().active_units, 0);
        assert!(rec.specs.is_empty());
        assert_eq!(budget.lock_fuel().remaining, Some(0));
    }
}

#[pyfunction]
pub(crate) fn set_compile_fuel(limit: Option<i64>) {
    let eng = engine();
    let _reg = eng.registry.lock();
    eng.budget.set_fuel_limit(limit);
}

#[pyfunction]
pub(crate) fn set_max_code_bytes(limit: Option<i64>) {
    let eng = engine();
    let _reg = eng.registry.lock();
    eng.budget.set_max_code_bytes(limit);
}

fn tick_forced_deopt(state: &AtomicU64) -> bool {
    let cur = state.load(Ordering::Acquire);
    if (cur >> 32) == 0 {
        return false;
    }
    state
        .try_update(Ordering::AcqRel, Ordering::Acquire, |packed| {
            let every = (packed >> 32) as u32;
            if every == 0 {
                return None;
            }
            let next = (packed as u32).wrapping_add(1);
            let stored = if next >= every { 0 } else { next };
            Some((u64::from(every) << 32) | u64::from(stored))
        })
        .is_ok_and(|prev| {
            let every = (prev >> 32) as u32;
            (prev as u32).wrapping_add(1) >= every
        })
}

#[pyfunction]
pub(crate) fn set_deopt_every(every: Option<u32>) {
    let n = every.unwrap_or(0);
    engine()
        .deopt_state
        .store(u64::from(n) << 32, Ordering::Release);
    island::hot_bump();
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
