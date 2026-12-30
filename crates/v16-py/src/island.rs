// SPDX-License-Identifier: MIT
//! Sole Rust FFI boundary over `c_island/v16_py_island.h`, binding all raw handles to `Python<'py>`.

use std::cell::Cell;
use std::ffi::c_int;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::sync::OnceLock;

use pyo3::Python;
use pyo3::ffi;

pub const CAP_FREE_THREADED: u64 = 1 << 0;
pub const CAP_PEP669_MONITORING: u64 = 1 << 1;
pub const CAP_TYPE_WATCHER: u64 = 1 << 2;
pub const CAP_EVAL_BREAKER_POLL: u64 = 1 << 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct V16AbiLayout {
    pub py_major: u32,
    pub py_minor: u32,
    pub struct_size: usize,
    pub caps: u64,
    pub iter_stack_slots: u32,
    pub is_free_threaded: u32,
    pub pyobject_size: usize,
    pub ob_type_off: usize,
    pub ob_tid_off: usize,
    pub ob_ref_local_off: usize,
    pub ob_ref_shared_off: usize,
    pub pyfloat_fval_off: usize,
    pub codeunit_size: usize,
    pub pycode_size: usize,
    pub pydictv_valid_off: usize,
    pub pydictv_values_off: usize,
    pub eval_breaker_off: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RawDecodedInstr {
    op: u32,
    offset: u32,
    next_ip: u32,
    arg: u32,
    aux: u32,
    target: u32,
    obj_const: *mut ffi::PyObject,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawCodeMeta {
    argcount: i32,
    kwonlyargcount: i32,
    nlocals: i32,
    flags: i32,
    code_len: usize,
    units: *const u16,
    consts: *mut ffi::PyObject,
    names: *mut ffi::PyObject,
}

impl Default for RawCodeMeta {
    fn default() -> Self {
        Self {
            argcount: 0, kwonlyargcount: 0, nlocals: 0, flags: 0,
            code_len: 0, units: ptr::null(), consts: ptr::null_mut(), names: ptr::null_mut(),
        }
    }
}

pub type VectorcallFn = Option<ffi::vectorcallfunc>;

pub const FUNC_EV_CREATE: u32 = 0;
pub const FUNC_EV_DESTROY: u32 = 1;
pub const FUNC_EV_INVALIDATE: u32 = 2;
pub const DICT_EV_DEALLOCATED: u32 = 1;

pub type FuncEventCb = extern "C" fn(u32, *mut ffi::PyObject);
pub type DictEventCb = extern "C" fn(u32, *mut ffi::PyObject);

unsafe extern "C" {
    fn v16_init_island_state() -> c_int;
    fn v16_code_meta(code: *mut ffi::PyObject, out: *mut RawCodeMeta) -> c_int;
    fn v16_decode_instr(units: *const u16, len: usize, ip: *mut usize, out: *mut RawDecodedInstr) -> c_int;
    fn v16_current_eval_breaker_addr() -> *const usize;
    fn v16_clean_eval_breaker_addr() -> *const usize;
    fn v16_read_atomic_uintptr(ptr: *const usize) -> u64;
    fn v16_handle_pending_eval() -> c_int;
    fn v16_has_active_observation() -> c_int;
    fn v16_get_abi_layout(out: *mut V16AbiLayout);
    fn v16_unbox_i64_exact(obj: *mut ffi::PyObject, out: *mut i64) -> c_int;
    fn v16_unbox_f64_exact(obj: *mut ffi::PyObject, out: *mut f64) -> c_int;
    fn v16_fn_get_vectorcall(func: *mut ffi::PyObject) -> VectorcallFn;
    fn v16_fn_stock_vectorcall() -> VectorcallFn;
    fn v16_fn_set_vectorcall(func: *mut ffi::PyObject, vc: VectorcallFn);
    fn v16_fn_globals(func: *mut ffi::PyObject) -> *mut ffi::PyObject;
    fn v16_fn_builtins(func: *mut ffi::PyObject) -> *mut ffi::PyObject;
    fn v16_fn_is_plain(func: *mut ffi::PyObject) -> c_int;
    fn v16_register_func_watcher(cb: FuncEventCb) -> c_int;
    fn v16_register_dict_watcher(cb: DictEventCb) -> c_int;
    fn v16_watch_dict(watcher_id: c_int, dict: *mut ffi::PyObject) -> c_int;
    fn v16_is_builtin_range(obj: *mut ffi::PyObject) -> c_int;
    fn v16_is_builtin_int(obj: *mut ffi::PyObject) -> c_int;
    fn v16_is_builtin_float(obj: *mut ffi::PyObject) -> c_int;
}

thread_local! { static V16_LOCK_DEPTH: Cell<usize> = const { Cell::new(0) }; }

/// Mutex tracking lock nesting in TLS so CPython C-API calls assert unlocked in debug builds.
pub struct V16Mutex<T>(std::sync::Mutex<T>);
pub struct V16Guard<'a, T>(std::sync::MutexGuard<'a, T>);

impl<T> V16Mutex<T> {
    pub const fn new(v: T) -> Self { Self(std::sync::Mutex::new(v)) }
    pub fn lock(&self) -> V16Guard<'_, T> {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        V16_LOCK_DEPTH.with(|d| d.set(d.get() + 1));
        V16Guard(g)
    }
}
impl<T> Deref for V16Guard<'_, T> { type Target = T; fn deref(&self) -> &T { &self.0 } }
impl<T> DerefMut for V16Guard<'_, T> { fn deref_mut(&mut self) -> &mut T { &mut self.0 } }
impl<T> Drop for V16Guard<'_, T> { fn drop(&mut self) { V16_LOCK_DEPTH.with(|d| d.set(d.get() - 1)); } }

#[inline]
pub fn assert_unlocked() {
    debug_assert_eq!(V16_LOCK_DEPTH.with(Cell::get), 0, "CPython C-API called while holding V16Mutex");
}

/// Guard converting any Rust panic across an `extern "C"` boundary into Python `RuntimeError`.
#[macro_export]
macro_rules! ffi_guard {
    ($fallback:expr, $body:expr) => {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)) {
            Ok(v) => v,
            Err(payload) => {
                $crate::island::report_ffi_panic(payload);
                $fallback
            }
        }
    };
}

pub fn report_ffi_panic(payload: Box<dyn std::any::Any + Send>) {
    assert_unlocked();
    let msg = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("Rust panic across FFI boundary");
    let cmsg = std::ffi::CString::new(msg).unwrap_or_else(|_| c"Rust panic".to_owned());
    // SAFETY: Invoked from an active CPython call with no V16Mutex held.
    unsafe { ffi::PyErr_SetString(ffi::PyExc_RuntimeError, cmsg.as_ptr()) };
}

/// Initialize the C island once outside locks and verify `V16AbiLayout` struct size parity.
pub fn init() {
    assert_unlocked();
    // SAFETY: Lock-free idempotent initializer called with an active interpreter.
    let rc = unsafe { v16_init_island_state() };
    assert_eq!(rc, 0, "v16_init_island_state failed");
    let layout = abi_layout();
    assert_eq!(
        layout.struct_size,
        std::mem::size_of::<V16AbiLayout>(),
        "V16AbiLayout struct_size mismatch between C header and Rust"
    );
    let known_caps = CAP_FREE_THREADED | CAP_PEP669_MONITORING | CAP_TYPE_WATCHER | CAP_EVAL_BREAKER_POLL;
    assert_eq!(layout.caps & !known_caps, 0, "unknown V16AbiLayout capability bits");
}

pub fn abi_layout() -> &'static V16AbiLayout {
    static LAYOUT: OnceLock<V16AbiLayout> = OnceLock::new();
    LAYOUT.get_or_init(|| {
        let mut out = V16AbiLayout::default();
        // SAFETY: `out` is a valid writable `#[repr(C)] V16AbiLayout`.
        unsafe { v16_get_abi_layout(&mut out) };
        out
    })
}

/// Version-independent binary operator normalized by `c_island/py3XX.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonBinOp { Add, Sub, Mul, TrueDiv, FloorDiv, Mod, BitAnd, BitOr, BitXor, LShift, RShift, Unsupported }

impl CanonBinOp {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Add, 1 => Self::Sub, 2 => Self::Mul, 3 => Self::TrueDiv,
            4 => Self::FloorDiv, 5 => Self::Mod, 6 => Self::BitAnd, 7 => Self::BitOr,
            8 => Self::BitXor, 9 => Self::LShift, 10 => Self::RShift, _ => Self::Unsupported,
        }
    }
}

/// Version-independent comparison predicate normalized by `c_island/py3XX.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonCmp { Lt, Le, Eq, Ne, Gt, Ge }

impl CanonCmp {
    fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Lt), 1 => Some(Self::Le), 2 => Some(Self::Eq),
            3 => Some(Self::Ne), 4 => Some(Self::Gt), 5 => Some(Self::Ge),
            _ => None,
        }
    }
}

/// Version-independent decoded bytecode instruction yielded by [`CodeIter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalOp {
    Nop,
    LoadFast(u16),
    LoadFastPair(u16, u16),
    StoreFast(u16),
    StoreFastPair(u16, u16),
    StoreLoadFast(u16, u16),
    LoadConst(u32),
    LoadSmallInt(i64),
    LoadObject(*mut ffi::PyObject),
    LoadGlobal { name_idx: u32, push_null: bool },
    LoadAttr { name_idx: u32, load_method: bool },
    BinaryOp(CanonBinOp),
    UnaryNeg,
    UnaryInvert,
    UnaryNot,
    CompareOp(CanonCmp),
    ToBool,
    PopJumpIfFalse(u32),
    PopJumpIfTrue(u32),
    PopJumpIfNone(u32),
    PopJumpIfNotNone(u32),
    Jump { target: u32, is_backward: bool },
    GetIter,
    ForIter { target: u32 },
    EndFor,
    PopIter,
    PopTop,
    PushNull,
    Copy(u32),
    Swap(u32),
    Call(u32),
    BuildTuple(u32),
    ReturnValue,
    Unsupported(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalInstr {
    pub offset: u32,
    pub next_ip: u32,
    pub op: CanonicalOp,
}

/// Safe metadata snapshot for a live `PyCodeObject`, bound to `Python<'py>`.
#[derive(Clone, Copy)]
pub struct CodeMeta<'py> {
    pub argcount: usize,
    pub kwonlyargcount: usize,
    pub nlocals: usize,
    pub flags: i32,
    pub code_len: usize,
    units: *const u16,
    consts: *mut ffi::PyObject,
    names: *mut ffi::PyObject,
    _py: PhantomData<Python<'py>>,
}

impl<'py> CodeMeta<'py> {
    pub fn const_at(&self, idx: u32) -> Option<*mut ffi::PyObject> {
        if self.consts.is_null() { return None; }
        // SAFETY: `consts` is a borrowed tuple owned by the live `PyCodeObject` for `'py`.
        unsafe {
            if (idx as isize) >= ffi::PyTuple_Size(self.consts) { return None; }
            let item = ffi::PyTuple_GetItem(self.consts, idx as isize);
            (!item.is_null()).then_some(item)
        }
    }
    pub fn name_at(&self, idx: u32) -> Option<*mut ffi::PyObject> {
        if self.names.is_null() { return None; }
        // SAFETY: `names` is a borrowed tuple owned by the live `PyCodeObject` for `'py`.
        unsafe {
            if (idx as isize) >= ffi::PyTuple_Size(self.names) { return None; }
            let item = ffi::PyTuple_GetItem(self.names, idx as isize);
            (!item.is_null()).then_some(item)
        }
    }
}

/// Safe lifetime-bound iterator yielding normalized [`CanonicalInstr`]s from `c_island`.
pub struct CodeIter<'py> {
    units: *const u16,
    len: usize,
    ip: usize,
    failed: bool,
    _py: PhantomData<Python<'py>>,
}

impl<'py> Iterator for CodeIter<'py> {
    type Item = Result<CanonicalInstr, &'static str>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.failed { return None; }
        let mut raw = RawDecodedInstr::default();
        // SAFETY: `units[..len]` remains valid while the caller holds the live `PyCodeObject` and `'py`.
        let rc = unsafe { v16_decode_instr(self.units, self.len, &mut self.ip, &mut raw) };
        if rc == 0 { return None; }
        if rc < 0 {
            self.failed = true;
            return Some(Err("malformed bytecode stream"));
        }
        let op = match raw.op {
            0 => CanonicalOp::Nop,
            1 => CanonicalOp::LoadFast(raw.arg as u16),
            2 => CanonicalOp::LoadFastPair(raw.arg as u16, raw.aux as u16),
            3 => CanonicalOp::StoreFast(raw.arg as u16),
            4 => CanonicalOp::StoreFastPair(raw.arg as u16, raw.aux as u16),
            5 => CanonicalOp::StoreLoadFast(raw.arg as u16, raw.aux as u16),
            6 => CanonicalOp::LoadConst(raw.arg),
            7 => CanonicalOp::LoadSmallInt(i64::from(raw.arg)),
            8 => CanonicalOp::LoadObject(raw.obj_const),
            9 => CanonicalOp::LoadGlobal { name_idx: raw.arg, push_null: raw.aux != 0 },
            10 => CanonicalOp::LoadAttr { name_idx: raw.arg, load_method: raw.aux != 0 },
            11 => CanonicalOp::BinaryOp(CanonBinOp::from_raw(raw.arg)),
            12 => CanonicalOp::UnaryNeg,
            13 => CanonicalOp::UnaryInvert,
            14 => CanonicalOp::UnaryNot,
            15 => match CanonCmp::from_raw(raw.arg) {
                Some(c) => CanonicalOp::CompareOp(c),
                None => { self.failed = true; return Some(Err("invalid compare predicate")); }
            },
            16 => CanonicalOp::ToBool,
            17 => CanonicalOp::PopJumpIfFalse(raw.target),
            18 => CanonicalOp::PopJumpIfTrue(raw.target),
            19 => CanonicalOp::PopJumpIfNone(raw.target),
            20 => CanonicalOp::PopJumpIfNotNone(raw.target),
            21 => CanonicalOp::Jump { target: raw.target, is_backward: raw.aux != 0 },
            22 => CanonicalOp::GetIter,
            23 => CanonicalOp::ForIter { target: raw.target },
            24 => CanonicalOp::EndFor,
            25 => CanonicalOp::PopIter,
            26 => CanonicalOp::PopTop,
            27 => CanonicalOp::PushNull,
            28 => CanonicalOp::Copy(raw.arg),
            29 => CanonicalOp::Swap(raw.arg),
            30 => CanonicalOp::Call(raw.arg),
            31 => CanonicalOp::BuildTuple(raw.arg),
            32 => CanonicalOp::ReturnValue,
            _ => CanonicalOp::Unsupported(raw.arg),
        };
        Some(Ok(CanonicalInstr { offset: raw.offset, next_ip: raw.next_ip, op }))
    }
}

pub fn code_meta<'py>(_py: Python<'py>, code: *mut ffi::PyObject) -> Option<CodeMeta<'py>> {
    assert_unlocked();
    let mut raw = RawCodeMeta::default();
    // SAFETY: Caller passes a valid `PyCodeObject*` while holding `'py`.
    if unsafe { v16_code_meta(code, &mut raw) } != 1 { return None; }
    if raw.argcount < 0 || raw.kwonlyargcount < 0 || raw.nlocals < 0 { return None; }
    Some(CodeMeta {
        argcount: raw.argcount as usize,
        kwonlyargcount: raw.kwonlyargcount as usize,
        nlocals: raw.nlocals as usize,
        flags: raw.flags,
        code_len: raw.code_len,
        units: raw.units,
        consts: raw.consts,
        names: raw.names,
        _py: PhantomData,
    })
}

pub fn decode_code<'py>(meta: &CodeMeta<'py>) -> CodeIter<'py> {
    CodeIter { units: meta.units, len: meta.code_len, ip: 0, failed: false, _py: PhantomData }
}

/// `!Send + !Sync` thread-local `eval_breaker` snapshot valid solely for the active call.
pub struct ThreadEvalBreaker<'py> {
    pub ptr: *const usize,
    pub clean_val: usize,
    _not_send_sync: PhantomData<(*mut (), Python<'py>)>,
}

pub fn current_eval_breaker<'py>(_py: Python<'py>) -> Option<ThreadEvalBreaker<'py>> {
    // SAFETY: Called on the executing Python thread with active `'py`.
    unsafe {
        let cur = v16_current_eval_breaker_addr();
        let clean = v16_clean_eval_breaker_addr();
        if cur.is_null() || clean.is_null() { return None; }
        let clean_val = v16_read_atomic_uintptr(clean) as usize;
        Some(ThreadEvalBreaker { ptr: cur, clean_val, _not_send_sync: PhantomData })
    }
}

#[inline]
pub fn has_active_observation(_py: Python<'_>) -> bool {
    // SAFETY: Lock-free atomic read of current interpreter/thread observation flags.
    unsafe { v16_has_active_observation() != 0 }
}

#[inline]
pub fn handle_pending_eval(_py: Python<'_>) -> i32 {
    assert_unlocked();
    // SAFETY: Called on the executing thread outside locks when eval_breaker tripped.
    unsafe { v16_handle_pending_eval() }
}

#[inline]
pub fn unbox_i64_exact(obj: *mut ffi::PyObject) -> Option<i64> {
    if obj.is_null() { return None; }
    let mut out = 0i64;
    // SAFETY: Null-checked; C helper checks exact non-bool compact long, fallback handles 64-bit longs.
    unsafe {
        if v16_unbox_i64_exact(obj, &mut out) == 1 { return Some(out); }
        if ffi::PyLong_CheckExact(obj) == 0 { return None; }
        let mut ovf = 0 as c_int;
        let val = ffi::PyLong_AsLongLongAndOverflow(obj, &mut ovf);
        if ovf != 0 { return None; }
        if val == -1 && !ffi::PyErr_Occurred().is_null() {
            ffi::PyErr_Clear();
            return None;
        }
        Some(val)
    }
}

#[inline]
pub fn unbox_f64_exact(obj: *mut ffi::PyObject) -> Option<f64> {
    if obj.is_null() { return None; }
    let mut out = 0.0f64;
    // SAFETY: Null-checked; C helper strictly rejects float subclasses.
    if unsafe { v16_unbox_f64_exact(obj, &mut out) } == 1 { Some(out) } else { None }
}

#[inline]
pub fn fn_get_vectorcall(func: *mut ffi::PyObject) -> VectorcallFn {
    // SAFETY: Caller passes a valid `PyFunctionObject*` (helper re-checks `PyFunction_Check`).
    unsafe { v16_fn_get_vectorcall(func) }
}

#[inline]
pub fn fn_stock_vectorcall() -> VectorcallFn {
    // SAFETY: Reads immutable `PyFunction_Type.tp_vectorcall`.
    unsafe { v16_fn_stock_vectorcall() }
}

#[inline]
pub fn fn_set_vectorcall(func: *mut ffi::PyObject, vc: VectorcallFn) {
    assert_unlocked();
    // SAFETY: Caller passes a valid `PyFunctionObject*` outside any `V16Mutex`.
    unsafe { v16_fn_set_vectorcall(func, vc) };
}

/// Exact builtin identity classification without string matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinType { Range, Int, Float }

/// Snapshot of a `PyFunctionObject`'s core borrowed pointers and plainness.
#[derive(Debug, Clone, Copy)]
pub struct FnInfo {
    pub code: *mut ffi::PyObject,
    pub globals: *mut ffi::PyObject,
    pub builtins: *mut ffi::PyObject,
    pub is_plain: bool,
}

#[inline]
pub fn fn_info(func: *mut ffi::PyObject) -> FnInfo {
    // SAFETY: Caller passes a live `PyFunctionObject*`; C helpers re-check `PyFunction_Check`.
    unsafe {
        FnInfo {
            code: ffi::PyFunction_GetCode(func),
            globals: v16_fn_globals(func),
            builtins: v16_fn_builtins(func),
            is_plain: v16_fn_is_plain(func) != 0,
        }
    }
}

#[inline]
pub fn fn_is_plain(func: *mut ffi::PyObject) -> bool {
    // SAFETY: Checks defaults/kwdefaults/closure are all NULL.
    unsafe { v16_fn_is_plain(func) != 0 }
}

#[inline]
pub fn classify_builtin(obj: *mut ffi::PyObject) -> Option<BuiltinType> {
    // SAFETY: Pure pointer identity checks against immortal builtin type objects.
    unsafe {
        if v16_is_builtin_range(obj) != 0 { Some(BuiltinType::Range) }
        else if v16_is_builtin_int(obj) != 0 { Some(BuiltinType::Int) }
        else if v16_is_builtin_float(obj) != 0 { Some(BuiltinType::Float) }
        else { None }
    }
}

#[inline]
pub fn dict_get_borrowed(dict: *mut ffi::PyObject, key: *mut ffi::PyObject) -> Option<*mut ffi::PyObject> {
    if dict.is_null() || key.is_null() { return None; }
    // SAFETY: Checks dict & exact unicode key so lookup never invokes arbitrary Python code.
    unsafe {
        if ffi::PyDict_Check(dict) == 0 || ffi::PyUnicode_CheckExact(key) == 0 { return None; }
        let res = ffi::PyDict_GetItemWithError(dict, key);
        if res.is_null() {
            if !ffi::PyErr_Occurred().is_null() { ffi::PyErr_Clear(); }
            return None;
        }
        Some(res)
    }
}

#[inline]
pub fn py_bool_val(obj: *mut ffi::PyObject) -> Option<bool> {
    // SAFETY: Compares pointer identity against CPython singletons.
    unsafe {
        if obj == ffi::Py_True() { Some(true) }
        else if obj == ffi::Py_False() { Some(false) }
        else { None }
    }
}

#[inline]
pub fn py_is_none(obj: *mut ffi::PyObject) -> bool {
    // SAFETY: Compares pointer identity against immortal `Py_None`.
    unsafe { obj == ffi::Py_None() }
}

#[inline]
pub fn register_func_watcher(cb: FuncEventCb) -> i32 {
    assert_unlocked();
    // SAFETY: Registers process-wide normalized watcher callback outside locks.
    unsafe { v16_register_func_watcher(cb) }
}

#[inline]
pub fn register_dict_watcher(cb: DictEventCb) -> i32 {
    assert_unlocked();
    // SAFETY: Registers process-wide normalized dict watcher callback outside locks.
    unsafe { v16_register_dict_watcher(cb) }
}

#[inline]
pub fn watch_dict(watcher_id: i32, dict: *mut ffi::PyObject) -> bool {
    assert_unlocked();
    // SAFETY: Caller passes a live dict pointer and valid watcher id outside locks.
    unsafe { v16_watch_dict(watcher_id, dict) == 0 }
}
