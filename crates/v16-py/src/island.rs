// SPDX-License-Identifier: MIT
//! Sole Rust FFI boundary over `c_island/v16_py_island.h`, binding all raw handles to `Python<'py>`.

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::mem::{MaybeUninit, offset_of, size_of};
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, TryLockError};

use pyo3::exceptions::PyOverflowError;
use pyo3::ffi;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList, PyModule};
use pyo3::{Borrowed, Bound, PyAny, PyErr, PyResult, Python};
use v16_codegen::{JitRuntime, LibmTable, MathStatus};
use v16_ir::{BinaryOp, CmpPred, Math1, Math2};

type PyObj = ffi::PyObject;

pub const ENTER_OK: u32 = 0;
pub const ENTER_OBSERVED: u32 = 1;
pub const FUNC_EV_CREATE: u32 = 0;
pub const FUNC_EV_DESTROY: u32 = 1;
pub const FUNC_EV_INVALIDATE: u32 = 2;
pub const DICT_EV_DEALLOCATED: u32 = 1;

const KNOWN_CAPS: u64 = 0xF;
const UNSUPPORTED_CO_FLAGS: i32 = 0x04 | 0x08 | 0x20 | 0x80 | 0x200;

const fn fnv_mix(h: u64, v: usize) -> u64 {
    (h ^ (v as u64)).wrapping_mul(0x0100_0000_01b3)
}

macro_rules! abi_struct {
    ($vis:vis struct $name:ident { $($fvis:vis $field:ident : $ty:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Debug, Clone, Copy)]
        $vis struct $name { $($fvis $field: $ty,)* }
        impl $name {
            const fn hash_layout(mut h: u64) -> u64 {
                h = fnv_mix(fnv_mix(h, 0), size_of::<Self>());
                $(h = fnv_mix(fnv_mix(h, offset_of!(Self, $field)), size_of::<$ty>());)*
                h
            }
        }
    };
    ($vis:vis struct $name:ident as pydict($bf:ident) { $($fvis:vis $field:ident : $ty:ty),* $(,)? }) => {
        abi_struct! { $vis struct $name { $($fvis $field: $ty,)* } }
        impl $name {
            pub fn to_pydict<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(d.set_item(stringify!($field), self.$field)?;)*
                d.set_item(stringify!($bf), self.$bf != 0)?;
                Ok(d)
            }
        }
    };
}

abi_struct! {
    pub struct DeoptSlot {
        pub tag: u8,
        pub a: u64,
        pub b: u64,
        pub c: u64,
    }
}

pub const DEOPT_NULL: u8 = 0;
pub const DEOPT_I64: u8 = 1;
pub const DEOPT_F64: u8 = 2;
pub const DEOPT_BOOL: u8 = 3;
pub const DEOPT_BORROWED_OBJ: u8 = 4;
pub const DEOPT_RANGE_ITER: u8 = 5;

/// # Safety
/// `func` must be a valid, live `PyFunctionObject*` and `code` its live code object for the
/// duration of the synchronous call. Every `DEOPT_BORROWED_OBJ` slot must hold a valid, live
/// `PyObject*` borrowed for that same duration. `pc_codeunits` must identify a bytecode
/// instruction boundary at or after `_co_firsttraceable`, never an inline-cache unit. `locals`
/// and `stack` must match the initialized locals and operand stack expected at that boundary.
pub unsafe fn resume_frame<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    code: &Bound<'py, PyAny>,
    pc_codeunits: u32,
    locals: &[DeoptSlot],
    stack: &[DeoptSlot],
) -> PyResult<Bound<'py, PyAny>> {
    assert_unlocked();
    let n_locals = u32::try_from(locals.len())
        .map_err(|_| PyOverflowError::new_err("too many deopt locals"))?;
    let n_stack = u32::try_from(stack.len())
        .map_err(|_| PyOverflowError::new_err("too many deopt stack slots"))?;
    // SAFETY: The caller guarantees live function/code and borrowed object pointers, a valid
    // instruction boundary at/after _co_firsttraceable (not an inline cache), and locals/stack
    // matching the initialized frame state at that boundary.
    let ptr = unsafe {
        v16_resume_frame(
            func.as_ptr(),
            code.as_ptr(),
            pc_codeunits,
            locals.as_ptr(),
            n_locals,
            stack.as_ptr(),
            n_stack,
        )
    };
    if ptr.is_null() {
        Err(PyErr::fetch(py))
    } else {
        // SAFETY: A non-null result from v16_resume_frame is a new owned Python reference.
        Ok(unsafe { Bound::from_owned_ptr(py, ptr) })
    }
}

abi_struct! {
    pub struct V16AbiLayout as pydict(is_free_threaded) {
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
}

abi_struct! {
    struct RawCodeMeta {
        argcount: i32,
        kwonlyargcount: i32,
        nlocals: i32,
        flags: i32,
        code_len: usize,
        units: *const u16,
        consts: *mut PyObj,
        names: *mut PyObj,
    }
}

abi_struct! {
    struct RawDecodedInstr {
        op: u32,
        offset: u32,
        arg: u32,
        aux: u32,
        target: u32,
        obj_const: *mut PyObj,
    }
}

abi_struct! {
    struct RawFnInfo {
        code: *mut PyObj,
        globals: *mut PyObj,
        builtins: *mut PyObj,
        is_plain: i32,
        has_exception_table: u8,
    }
}

const fn hash_jit_runtime(mut h: u64) -> u64 {
    h = fnv_mix(fnv_mix(h, 0), size_of::<JitRuntime>());
    h = fnv_mix(
        fnv_mix(h, offset_of!(JitRuntime, eval_breaker_ptr)),
        size_of::<*const usize>(),
    );
    h = fnv_mix(
        fnv_mix(h, offset_of!(JitRuntime, clean_eval_breaker)),
        size_of::<usize>(),
    );
    fnv_mix(
        fnv_mix(h, offset_of!(JitRuntime, libm_table)),
        size_of::<*const LibmTable>(),
    )
}

const ABI_HASH: u64 = DeoptSlot::hash_layout(hash_jit_runtime(RawFnInfo::hash_layout(
    RawDecodedInstr::hash_layout(RawCodeMeta::hash_layout(V16AbiLayout::hash_layout(
        0xcbf2_9ce4_8422_2325,
    ))),
)));

pub const HOT_MISS: i32 = -2;

pub type VectorcallFn = Option<ffi::vectorcallfunc>;
pub type FuncEventCb = extern "C" fn(u32, *mut PyObj);
pub type DictEventCb = extern "C" fn(u32, *mut PyObj, *mut PyObj);
pub type JitEntryFn = extern "C" fn(*const u64, *const c_void, *mut u64) -> i32;
pub type HotExecFn =
    extern "C" fn(*const c_void, *const u64, *const c_void, *mut u64, *mut u16, *mut u8) -> i32;
pub type SlowVcFn =
    extern "C" fn(*mut PyObj, *const *mut PyObj, usize, *mut PyObj, i32) -> *mut PyObj;

unsafe extern "C" {
    fn v16_resume_frame(
        func: *mut PyObj,
        code_obj: *mut PyObj,
        pc_codeunits: u32,
        locals: *const DeoptSlot,
        n_locals: u32,
        stack: *const DeoptSlot,
        n_stack: u32,
    ) -> *mut PyObj;
    fn v16_abi_layout_hash() -> u64;
    fn v16_get_abi_layout(out: *mut V16AbiLayout);
    fn v16_is_main_interpreter() -> c_int;
    fn v16_code_meta(code: *mut PyObj, out: *mut RawCodeMeta) -> c_int;
    fn v16_decode_instr(u: *const u16, n: usize, ip: *mut usize, o: *mut RawDecodedInstr) -> c_int;
    fn v16_hot_init(slow: SlowVcFn, libm: *const c_void, hot_exec: HotExecFn) -> VectorcallFn;
    fn v16_hot_bump();
    fn v16_hot_epoch() -> u64;
    fn v16_hot_put(
        k: usize,
        s: u64,
        arity: u8,
        e: JitEntryFn,
        c: *mut c_void,
        tags: u16,
        ret_arity: u8,
        sp: u8,
        fn_epoch: *const u64,
        expected_epoch: u64,
        expected_global_epoch: u64,
    );
    fn v16_enter_fast(
        f: *mut PyObj,
        a: *const *mut PyObj,
        n: usize,
        r: *mut u64,
        s: *mut u16,
    ) -> u32;
    fn v16_enter_wide(
        f: *mut PyObj,
        a: *const *mut PyObj,
        n: usize,
        raw: *mut u64,
        tags: *mut u8,
    ) -> u32;
    fn v16_eval_breaker_snapshot(eb: *mut *const usize, clean: *mut u64) -> c_int;
    fn v16_py_recursion_remaining() -> c_int;
    fn v16_unbox_scalar(obj: *mut PyObj, bits: *mut u64) -> u32;
    fn v16_module_method(
        obj: *mut PyObj,
        owner: *mut PyObj,
        module: *const c_char,
    ) -> *const c_char;
    fn v16_fn_get_vectorcall(f: *mut PyObj) -> VectorcallFn;
    fn v16_fn_bind_vectorcall(
        f: *mut PyObj,
        expected: VectorcallFn,
        desired: VectorcallFn,
    ) -> c_int;
    fn v16_fn_snapshot(f: *mut PyObj, out: *mut RawFnInfo) -> c_int;
    fn v16_register_watchers(
        fc: FuncEventCb,
        dc: DictEventCb,
        fi: *mut c_int,
        di: *mut c_int,
    ) -> c_int;
    fn v16_dict_key_ascii(k: *mut PyObj, p: *mut *const u8, n: *mut usize) -> u32;
    fn v16_dict_lookup(d: *mut PyObj, k: *mut PyObj, out: *mut *mut PyObj) -> c_int;
    safe fn sqrt(x: f64) -> f64;
    safe fn cbrt(x: f64) -> f64;
    safe fn sin(x: f64) -> f64;
    safe fn cos(x: f64) -> f64;
    safe fn tan(x: f64) -> f64;
    safe fn asin(x: f64) -> f64;
    safe fn acos(x: f64) -> f64;
    safe fn atan(x: f64) -> f64;
    safe fn sinh(x: f64) -> f64;
    safe fn cosh(x: f64) -> f64;
    safe fn tanh(x: f64) -> f64;
    safe fn asinh(x: f64) -> f64;
    safe fn acosh(x: f64) -> f64;
    safe fn atanh(x: f64) -> f64;
    safe fn exp(x: f64) -> f64;
    safe fn exp2(x: f64) -> f64;
    safe fn expm1(x: f64) -> f64;
    safe fn log(x: f64) -> f64;
    safe fn log2(x: f64) -> f64;
    safe fn log10(x: f64) -> f64;
    safe fn log1p(x: f64) -> f64;
    safe fn fabs(x: f64) -> f64;
    safe fn floor(x: f64) -> f64;
    safe fn ceil(x: f64) -> f64;
    safe fn trunc(x: f64) -> f64;
    safe fn atan2(y: f64, x: f64) -> f64;
    safe fn copysign(x: f64, y: f64) -> f64;
    safe fn pow(x: f64, y: f64) -> f64;
}

extern "C" fn c_pow_status(x: f64, y: f64) -> MathStatus {
    crate::ffi_guard!(no_err, MathStatus { bits: 0, ok: 0 }, {
        if (x == 0.0 && y < 0.0 && y.is_finite())
            || (x < 0.0 && x.is_finite() && y.is_finite() && y.fract() != 0.0)
        {
            return MathStatus { bits: 0, ok: 0 };
        }
        let r = pow(x, y);
        if x.is_finite() && y.is_finite() && r.is_infinite() {
            MathStatus { bits: 0, ok: 0 }
        } else {
            MathStatus {
                bits: r.to_bits(),
                ok: 1,
            }
        }
    })
}

/// Bind `v16-py` runtime math calls directly to system C `libm` for bit-exact CPython parity.
pub fn system_libm_table() -> LibmTable {
    let mut t = LibmTable::default();
    let entries: [(Math1, extern "C" fn(f64) -> f64); 25] = [
        (Math1::Sqrt, sqrt),
        (Math1::Cbrt, cbrt),
        (Math1::Sin, sin),
        (Math1::Cos, cos),
        (Math1::Tan, tan),
        (Math1::Asin, asin),
        (Math1::Acos, acos),
        (Math1::Atan, atan),
        (Math1::Sinh, sinh),
        (Math1::Cosh, cosh),
        (Math1::Tanh, tanh),
        (Math1::Asinh, asinh),
        (Math1::Acosh, acosh),
        (Math1::Atanh, atanh),
        (Math1::Exp, exp),
        (Math1::Exp2, exp2),
        (Math1::Expm1, expm1),
        (Math1::Log, log),
        (Math1::Log2, log2),
        (Math1::Log10, log10),
        (Math1::Log1p, log1p),
        (Math1::Fabs, fabs),
        (Math1::Floor, floor),
        (Math1::Ceil, ceil),
        (Math1::Trunc, trunc),
    ];
    for (m, f) in entries {
        t.math1[m as usize] = f;
    }
    t.math2[1] = atan2;
    t.math2[2] = copysign;
    t.pow_f64 = c_pow_status;
    t
}

thread_local! { static V16_LOCK_DEPTH: Cell<usize> = const { Cell::new(0) }; }

/// Mutex tracking lock nesting in TLS so CPython C-API calls assert unlocked in debug builds.
#[derive(Default)]
pub struct V16Mutex<T>(std::sync::Mutex<T>);
pub struct V16Guard<'a, T>(std::sync::MutexGuard<'a, T>);

impl<T> V16Mutex<T> {
    pub fn lock(&self) -> V16Guard<'_, T> {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        V16_LOCK_DEPTH.with(|d| d.set(d.get() + 1));
        V16Guard(g)
    }
}
impl<T> Deref for V16Guard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T> DerefMut for V16Guard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}
impl<T> Drop for V16Guard<'_, T> {
    fn drop(&mut self) {
        V16_LOCK_DEPTH.with(|d| d.set(d.get() - 1));
    }
}

#[inline]
pub fn assert_unlocked() {
    debug_assert_eq!(
        V16_LOCK_DEPTH.with(Cell::get),
        0,
        "CPython C-API called under V16Mutex"
    );
}

/// Guard converting any Rust panic across an `extern "C"` boundary into Python `RuntimeError`
/// (or silently returning `$fallback` in `no_err` watcher callbacks).
#[macro_export]
macro_rules! ffi_guard {
    (no_err, $fallback:expr, $body:expr) => {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)) {
            Ok(v) => v,
            Err(_) => $fallback,
        }
    };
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

static STOCK_FN_VC: AtomicUsize = AtomicUsize::new(0);
static STOCK_VC_INIT: Mutex<()> = Mutex::new(());
thread_local! {
    static STOCK_VC_PROBING: Cell<bool> = const { Cell::new(false) };
}

struct StockProbeGuard<'a>(&'a Cell<bool>);
impl Drop for StockProbeGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[inline]
pub fn in_stock_probe() -> bool {
    STOCK_VC_PROBING.with(Cell::get)
}

#[inline]
fn addr_to_vc(addr: usize) -> VectorcallFn {
    // SAFETY: `addr` was captured from a live stock `PyFunctionObject::vectorcall`.
    (addr != 0).then(|| unsafe { std::mem::transmute::<usize, ffi::vectorcallfunc>(addr) })
}

fn resolve_stock_vc(
    slot: &AtomicUsize,
    init: &Mutex<()>,
    probing: &Cell<bool>,
    probe: impl FnOnce() -> usize,
) -> VectorcallFn {
    let cur = slot.load(Ordering::Acquire);
    if cur != 0 {
        return addr_to_vc(cur);
    }
    if probing.get() {
        return None;
    }
    assert_unlocked();
    let _guard = match init.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        // Fail closed so a GIL-holding contender cannot deadlock against a watcher releasing GIL.
        Err(TryLockError::WouldBlock) => return None,
    };
    let cur = slot.load(Ordering::Acquire);
    if cur != 0 {
        return addr_to_vc(cur);
    }
    probing.set(true);
    let _probe = StockProbeGuard(probing);
    let vc = probe();
    if vc == 0 {
        return None;
    }
    slot.store(vc, Ordering::Release);
    addr_to_vc(vc)
}

/// Probe stock `PyFunctionObject::vectorcall` via public C API (retryable on transient OOM).
pub fn ensure_stock_vectorcall() -> VectorcallFn {
    STOCK_VC_PROBING.with(|probing| {
        resolve_stock_vc(&STOCK_FN_VC, &STOCK_VC_INIT, probing, || {
            // SAFETY: Runs attached with `STOCK_VC_PROBING` suppressing reentrant discovery and
            // `FUNC_EV_CREATE` attachment; all refs are freed before returning.
            unsafe {
                let code =
                    ffi::PyCode_NewEmpty(c"v16".as_ptr(), c"<stock>".as_ptr(), 1).cast::<PyObj>();
                let globals = if !code.is_null() {
                    ffi::PyDict_New()
                } else {
                    ptr::null_mut()
                };
                let mut found = 0usize;
                if !code.is_null() && !globals.is_null() {
                    let f = ffi::PyFunction_New(code, globals);
                    if !f.is_null() {
                        found = v16_fn_get_vectorcall(f).map_or(0, |p| p as usize);
                        ffi::Py_DECREF(f);
                    }
                }
                ffi::Py_XDECREF(globals);
                ffi::Py_XDECREF(code);
                if found == 0 {
                    ffi::PyErr_Clear();
                }
                found
            }
        })
    })
}

/// Verify compile-time C/Rust ABI layout hash parity and capability flags once at module init.
pub fn init() {
    assert_unlocked();
    // SAFETY: Pure C layout hash computation, no Python state touched.
    let hash = unsafe { v16_abi_layout_hash() };
    assert_eq!(hash, ABI_HASH, "ABI hash mismatch");
    let layout = abi_layout();
    assert_eq!(layout.struct_size, size_of::<V16AbiLayout>(), "ABI size");
    assert_eq!(layout.caps & !KNOWN_CAPS, 0, "unknown ABI caps");
    let _ = ensure_stock_vectorcall();
}

pub fn abi_layout() -> &'static V16AbiLayout {
    static LAYOUT: OnceLock<V16AbiLayout> = OnceLock::new();
    LAYOUT.get_or_init(|| {
        let mut out = MaybeUninit::<V16AbiLayout>::zeroed();
        // SAFETY: `v16_get_abi_layout` initializes the full `#[repr(C)] V16AbiLayout`.
        unsafe {
            v16_get_abi_layout(out.as_mut_ptr());
            out.assume_init()
        }
    })
}

/// Exact scalar constant/value unboxed from a CPython object without invoking Python code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PyScalar {
    I64(i64),
    F64(f64),
    Bool(bool),
    None,
}

/// Exact builtin identity classification without string matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuiltinKind {
    Abs,
    Range,
    Int,
    Float,
}

macro_rules! raw_ops {
    ($val:expr; $head:ident $(, $tail:ident)* $(,)?) => {
        pub const $head: u32 = $val;
        raw_ops!($val + 1; $($tail),*);
    };
    ($val:expr;) => {};
}

mod raw_op {
    raw_ops!(
        0;
        NOP, LOAD_FAST, LOAD_FAST_PAIR, STORE_FAST, STORE_FAST_PAIR, STORE_LOAD_FAST,
        LOAD_CONST, LOAD_SMALL_INT, LOAD_OBJECT, LOAD_GLOBAL, LOAD_ATTR, BINARY_OP,
        UNARY_NEG, UNARY_INVERT, UNARY_NOT, COMPARE_OP, TO_BOOL, POP_JUMP_IF,
        POP_JUMP_NONE, JUMP, GET_ITER, FOR_ITER, POP_ITER, POP_TOP, PUSH_NULL,
        COPY, SWAP, CALL, BUILD_TUPLE, RETURN_VALUE,
    );
}

use BinaryOp as B;
const BIN_OPS: [BinaryOp; 11] = [
    B::Add,
    B::Sub,
    B::Mul,
    B::Div,
    B::FloorDiv,
    B::Mod,
    B::BitAnd,
    B::BitOr,
    B::BitXor,
    B::Shl,
    B::Shr,
];
use CmpPred as C;
const CMP_PREDS: [CmpPred; 6] = [C::Lt, C::Le, C::Eq, C::Ne, C::Gt, C::Ge];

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
    LoadObject(*mut PyObj),
    LoadGlobal(u32, bool),
    LoadAttr(u32, bool),
    BinaryOp(BinaryOp),
    UnaryNeg,
    UnaryInvert,
    UnaryNot,
    CompareOp(CmpPred),
    ToBool,
    PopJumpIf(u32, bool),
    PopJumpNone(u32, bool),
    Jump(u32, bool),
    GetIter,
    ForIter(u32),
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
    pub op: CanonicalOp,
}

#[inline]
pub fn tuple_item(tup: *mut PyObj, idx: usize) -> Option<*mut PyObj> {
    if tup.is_null() {
        return None;
    }
    // SAFETY: Caller passes a valid `PyTupleObject*` while attached to Python.
    unsafe {
        let ok = (idx as isize) < ffi::PyTuple_Size(tup);
        ok.then(|| ffi::PyTuple_GetItem(tup, idx as isize))
            .filter(|p| !p.is_null())
    }
}

/// Safe metadata snapshot for a live `PyCodeObject`, bound to its owning `Bound<'a, PyAny>`.
pub struct CodeMeta<'a> {
    raw: RawCodeMeta,
    _owner: PhantomData<&'a Bound<'a, PyAny>>,
}

impl<'a> CodeMeta<'a> {
    pub fn argcount(&self) -> usize {
        self.raw.argcount as usize
    }
    pub fn nlocals(&self) -> usize {
        self.raw.nlocals as usize
    }
    pub fn is_plain_scalar_sig(&self) -> bool {
        self.raw.kwonlyargcount == 0
            && self.argcount() <= usize::from(u16::MAX)
            && (self.raw.flags & UNSUPPORTED_CO_FLAGS) == 0
            && self.raw.code_len > 0
    }
    pub fn const_at(&self, idx: u32) -> Option<*mut PyObj> {
        tuple_item(self.raw.consts, idx as usize)
    }
    pub fn name_at(&self, idx: u32) -> Option<*mut PyObj> {
        tuple_item(self.raw.names, idx as usize)
    }
    pub fn decode(&self) -> CodeIter<'a> {
        CodeIter {
            units: self.raw.units,
            len: self.raw.code_len,
            ip: 0,
            _owner: PhantomData,
        }
    }
}

/// Safe lifetime-bound iterator yielding normalized [`CanonicalInstr`]s from `c_island`.
pub struct CodeIter<'a> {
    units: *const u16,
    len: usize,
    ip: usize,
    _owner: PhantomData<&'a Bound<'a, PyAny>>,
}

#[inline]
fn local_idx(v: u32) -> Result<u16, &'static str> {
    u16::try_from(v).map_err(|_| "local index exceeds u16")
}

impl<'a> Iterator for CodeIter<'a> {
    type Item = Result<CanonicalInstr, &'static str>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.units.is_null() {
            return None;
        }
        let mut raw = MaybeUninit::<RawDecodedInstr>::zeroed();
        // SAFETY: `units[..len]` remains valid while `_owner` pins the live `PyCodeObject`.
        let (rc, r) = unsafe {
            let rc = v16_decode_instr(self.units, self.len, &mut self.ip, raw.as_mut_ptr());
            (rc, raw.assume_init())
        };
        if rc == 0 {
            return None;
        }
        if rc < 0 {
            self.units = ptr::null();
            return Some(Err("malformed bytecode stream"));
        }
        use CanonicalOp as Op;
        let op = match r.op {
            raw_op::NOP => Op::Nop,
            raw_op::LOAD_FAST
            | raw_op::LOAD_FAST_PAIR
            | raw_op::STORE_FAST
            | raw_op::STORE_FAST_PAIR
            | raw_op::STORE_LOAD_FAST => match (local_idx(r.arg), local_idx(r.aux)) {
                (Ok(a), Ok(b)) => match r.op {
                    raw_op::LOAD_FAST => Op::LoadFast(a),
                    raw_op::LOAD_FAST_PAIR => Op::LoadFastPair(a, b),
                    raw_op::STORE_FAST => Op::StoreFast(a),
                    raw_op::STORE_FAST_PAIR => Op::StoreFastPair(a, b),
                    _ => Op::StoreLoadFast(a, b),
                },
                _ => {
                    self.units = ptr::null();
                    return Some(Err("local index exceeds u16"));
                }
            },
            raw_op::LOAD_CONST => Op::LoadConst(r.arg),
            raw_op::LOAD_SMALL_INT => Op::LoadSmallInt(i64::from(r.arg)),
            raw_op::LOAD_OBJECT => Op::LoadObject(r.obj_const),
            raw_op::LOAD_GLOBAL => Op::LoadGlobal(r.arg, r.aux != 0),
            raw_op::LOAD_ATTR => Op::LoadAttr(r.arg, r.aux != 0),
            raw_op::BINARY_OP => BIN_OPS
                .get(r.arg as usize)
                .copied()
                .map_or(Op::Unsupported(r.arg), Op::BinaryOp),
            raw_op::UNARY_NEG => Op::UnaryNeg,
            raw_op::UNARY_INVERT => Op::UnaryInvert,
            raw_op::UNARY_NOT => Op::UnaryNot,
            raw_op::COMPARE_OP => match CMP_PREDS.get(r.arg as usize).copied() {
                Some(p) => Op::CompareOp(p),
                None => {
                    self.units = ptr::null();
                    return Some(Err("invalid compare predicate"));
                }
            },
            raw_op::TO_BOOL => Op::ToBool,
            raw_op::POP_JUMP_IF => Op::PopJumpIf(r.target, r.aux != 0),
            raw_op::POP_JUMP_NONE => Op::PopJumpNone(r.target, r.aux != 0),
            raw_op::JUMP => Op::Jump(r.target, r.aux != 0),
            raw_op::GET_ITER => Op::GetIter,
            raw_op::FOR_ITER => Op::ForIter(r.target),
            raw_op::POP_ITER => Op::PopIter,
            raw_op::POP_TOP => Op::PopTop,
            raw_op::PUSH_NULL => Op::PushNull,
            raw_op::COPY => Op::Copy(r.arg),
            raw_op::SWAP => Op::Swap(r.arg),
            raw_op::CALL => Op::Call(r.arg),
            raw_op::BUILD_TUPLE => Op::BuildTuple(r.arg),
            raw_op::RETURN_VALUE => Op::ReturnValue,
            _ => Op::Unsupported(r.arg),
        };
        Some(Ok(CanonicalInstr {
            offset: r.offset,
            op,
        }))
    }
}

pub fn code_meta<'a>(_py: Python<'_>, code: &'a Bound<'a, PyAny>) -> Option<CodeMeta<'a>> {
    assert_unlocked();
    let mut raw = MaybeUninit::<RawCodeMeta>::zeroed();
    // SAFETY: `code` pins the live `PyCodeObject` for the entire lifetime `'a`.
    unsafe {
        (v16_code_meta(code.as_ptr(), raw.as_mut_ptr()) == 1).then(|| CodeMeta {
            raw: raw.assume_init(),
            _owner: PhantomData,
        })
    }
}

/// Thread-bound (`!Send + !Sync`) eval-breaker snapshot tied to the attached Python thread.
pub struct ThreadEvalBreaker<'py> {
    ptr: *const usize,
    clean: usize,
    _thread: PhantomData<*mut ()>,
    _py: PhantomData<Python<'py>>,
}

impl<'py> ThreadEvalBreaker<'py> {
    #[inline]
    pub fn ptr(&self) -> *const usize {
        self.ptr
    }

    #[inline]
    pub fn clean(&self) -> usize {
        self.clean
    }
}

#[inline]
pub fn eval_breaker_snapshot<'py>(_py: Python<'py>) -> Option<ThreadEvalBreaker<'py>> {
    let (mut eb_ptr, mut clean_val) = (ptr::null(), 0u64);
    // SAFETY: Called on the executing Python thread with active Python thread state.
    (unsafe { v16_eval_breaker_snapshot(&mut eb_ptr, &mut clean_val) } == 1).then_some(
        ThreadEvalBreaker {
            ptr: eb_ptr,
            clean: clean_val as usize,
            _thread: PhantomData,
            _py: PhantomData,
        },
    )
}

#[inline]
pub fn py_recursion_remaining(_py: Python<'_>) -> i32 {
    // SAFETY: Called on the executing Python thread with active Python thread state.
    unsafe { v16_py_recursion_remaining() }
}

#[inline]
pub fn enter_wide(
    func: *mut PyObj,
    args: *const *mut PyObj,
    raw: &mut [u64],
    tags: &mut [u8],
) -> u32 {
    assert_eq!(raw.len(), tags.len());
    // SAFETY: Caller provides valid `func`, `args`, and equally sized output slices.
    unsafe { v16_enter_wide(func, args, raw.len(), raw.as_mut_ptr(), tags.as_mut_ptr()) }
}

#[inline]
pub fn enter_fast(
    f: *mut PyObj,
    a: *const *mut PyObj,
    n: usize,
    raw: &mut [u64; 8],
    sig: &mut u16,
) -> u32 {
    // SAFETY: Caller passes valid `func` and `args[..nargs]`.
    unsafe { v16_enter_fast(f, a, n, raw.as_mut_ptr(), sig) }
}

pub fn hot_init(slow: SlowVcFn, libm: *const c_void, hot_exec: HotExecFn) -> VectorcallFn {
    // SAFETY: Registers process-wide slow-path, 3.15t hot executor, and `'static` `libm` once.
    unsafe { v16_hot_init(slow, libm, hot_exec) }
}

#[inline]
pub fn hot_bump() {
    // SAFETY: Atomic release increment of process-wide hot cache epoch on both ABIs.
    unsafe { v16_hot_bump() };
}

#[inline]
pub fn hot_epoch() -> u64 {
    // SAFETY: Atomic acquire load of process-wide hot cache epoch on both ABIs.
    unsafe { v16_hot_epoch() }
}

#[inline]
pub fn is_main_interpreter() -> bool {
    // SAFETY: Reads active thread state's interpreter pointer and compares with main interpreter.
    unsafe { v16_is_main_interpreter() == 1 }
}

#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors C11 v16_hot_put ABI")]
pub fn hot_put(
    key: usize,
    sig: (u64, u8),
    entry: usize,
    cnt: *const c_void,
    ret: (u16, u8),
    safepoint: bool,
    fn_epoch: *const u64,
    expected_epoch: u64,
    expected_global_epoch: u64,
) {
    // SAFETY: Caller publishes a `seize`-managed `PublishedSpec` keeping `entry`, `cnt`, and
    // `fn_epoch` alive until its `retired` flag flips and `g_hot_epoch` bumps past this slot.
    unsafe {
        let f = std::mem::transmute::<usize, JitEntryFn>(entry);
        let (ret_tags, ret_arity) = ret;
        v16_hot_put(
            key,
            sig.0,
            sig.1,
            f,
            cnt.cast_mut(),
            ret_tags,
            ret_arity,
            u8::from(safepoint),
            fn_epoch,
            expected_epoch,
            expected_global_epoch,
        );
    }
}

#[inline]
pub fn is_exact_str(obj: *mut PyObj) -> bool {
    // SAFETY: Pure type pointer check accepting NULL.
    unsafe { !obj.is_null() && ffi::PyUnicode_CheckExact(obj) != 0 }
}

#[inline]
pub fn eval_float_from_str(_py: Python<'_>, func: *mut PyObj, arg: *mut PyObj) -> Option<f64> {
    assert_unlocked();
    if func.is_null() || !is_exact_str(arg) {
        return None;
    }
    // SAFETY: `func` is canonical `float` or `float.fromhex` and `arg` is an exact `str`;
    // any Python error is cleared so compilation rejects cleanly without leaking exceptions.
    unsafe {
        let res = ffi::PyObject_CallOneArg(func, arg);
        if res.is_null() {
            ffi::PyErr_Clear();
            return None;
        }
        let mut bits = 0u64;
        let ok = v16_unbox_scalar(res, &mut bits) == 2;
        ffi::Py_DECREF(res);
        ok.then(|| f64::from_bits(bits))
    }
}

#[inline]
pub fn unbox_scalar(obj: *mut PyObj) -> Option<PyScalar> {
    let mut bits = 0u64;
    // SAFETY: `v16_unbox_scalar` accepts NULL and extracts exact i64/f64/bool/None.
    match unsafe { v16_unbox_scalar(obj, &mut bits) } {
        1 => Some(PyScalar::I64(bits as i64)),
        2 => Some(PyScalar::F64(f64::from_bits(bits))),
        3 => Some(PyScalar::Bool(bits != 0)),
        4 => Some(PyScalar::None),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathOp {
    Unary(Math1),
    Binary(Math2),
}

pub fn classify_math(obj: &Bound<'_, PyAny>, owner: &pyo3::Py<PyAny>) -> Option<MathOp> {
    // SAFETY: Both objects are pinned; the returned name belongs to the immutable
    // method definition held by obj. No borrowed Python reference escapes.
    let name = unsafe {
        let name = v16_module_method(obj.as_ptr(), owner.as_ptr(), c"math".as_ptr());
        if name.is_null() {
            return None;
        }
        CStr::from_ptr(name).to_str().ok()?
    };
    Math1::ALL
        .iter()
        .find(|op| op.name() == name)
        .copied()
        .map(MathOp::Unary)
        .or_else(|| {
            Math2::ALL
                .iter()
                .find(|op| op.name() == name)
                .copied()
                .map(MathOp::Binary)
        })
}

#[inline]
pub fn is_exact_module(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_exact_instance_of::<PyModule>()
}

#[inline]
pub fn classify_builtin(obj: &Bound<'_, PyAny>) -> Option<BuiltinKind> {
    let p = obj.as_ptr();
    // SAFETY: `obj` pins the callable; `v16_module_method` checks exact CFunction and module table.
    unsafe {
        if p == (&raw mut ffi::PyRange_Type).cast() {
            return Some(BuiltinKind::Range);
        }
        if p == (&raw mut ffi::PyLong_Type).cast() {
            return Some(BuiltinKind::Int);
        }
        if p == (&raw mut ffi::PyFloat_Type).cast() {
            return Some(BuiltinKind::Float);
        }
        let name = v16_module_method(p, ptr::null_mut(), c"builtins".as_ptr());
        (!name.is_null() && CStr::from_ptr(name).to_bytes() == b"abs").then_some(BuiltinKind::Abs)
    }
}

#[inline]
pub fn fn_get_vectorcall(func: *mut PyObj) -> VectorcallFn {
    // SAFETY: Caller passes a valid `PyFunctionObject*` (helper re-checks `PyFunction_Check`).
    unsafe { v16_fn_get_vectorcall(func) }
}

#[inline]
pub fn fn_stock_vectorcall() -> VectorcallFn {
    addr_to_vc(STOCK_FN_VC.load(Ordering::Acquire))
}

#[inline]
pub fn fn_bind_vectorcall(func: *mut PyObj, expected: VectorcallFn, desired: VectorcallFn) -> bool {
    assert_unlocked();
    // SAFETY: Caller passes a valid `PyFunctionObject*` outside any `V16Mutex`; binds strictly via
    // `PyFunction_SetVectorcall` after checking `expected` (atomic under GIL; callers on 3.15t
    // restrict this to initial `stock -> hook` attachment and never call it to restore).
    unsafe { v16_fn_bind_vectorcall(func, expected, desired) == 1 }
}

/// Owned snapshot of a `PyFunctionObject`'s core fields captured under critical section.
pub struct FnInfo<'py> {
    pub code: Option<Bound<'py, PyAny>>,
    pub globals: Option<Bound<'py, PyAny>>,
    pub builtins: Option<Bound<'py, PyAny>>,
    pub is_plain: bool,
    pub has_exception_table: u8,
}

#[inline]
pub fn fn_info<'py>(py: Python<'py>, func: *mut PyObj) -> Option<FnInfo<'py>> {
    assert_unlocked();
    let mut raw = MaybeUninit::<RawFnInfo>::zeroed();
    // SAFETY: `v16_fn_snapshot` checks `PyFunction_Check`, takes a critical section on 3.15t,
    // and returns owned strong refs adopted immediately into `Bound<'py, PyAny>`.
    unsafe {
        if v16_fn_snapshot(func, raw.as_mut_ptr()) == 0 {
            return None;
        }
        let r = raw.assume_init();
        Some(FnInfo {
            code: Bound::from_owned_ptr_or_opt(py, r.code),
            globals: Bound::from_owned_ptr_or_opt(py, r.globals),
            builtins: Bound::from_owned_ptr_or_opt(py, r.builtins),
            is_plain: r.is_plain != 0,
            has_exception_table: r.has_exception_table,
        })
    }
}

/// Zero-alloc classification of a dict watcher key without invoking Python code.
pub enum DictKeyKind<'a> {
    Wildcard,
    Ascii(&'a [u8]),
    NonAsciiExact,
}

#[inline]
pub fn classify_dict_key<'a>(key: Option<Borrowed<'a, '_, PyAny>>) -> DictKeyKind<'a> {
    let Some(key) = key else {
        return DictKeyKind::Wildcard;
    };
    let (mut ptr, mut len) = (ptr::null(), 0usize);
    // SAFETY: `key` pins the object for `'a`; `v16_dict_key_ascii` returns borrowed read-only bytes.
    unsafe {
        match v16_dict_key_ascii(key.as_ptr(), &mut ptr, &mut len) {
            1 if !ptr.is_null() => DictKeyKind::Ascii(std::slice::from_raw_parts(ptr, len)),
            2 => DictKeyKind::NonAsciiExact,
            _ => DictKeyKind::Wildcard,
        }
    }
}

pub enum DictLookup<'py> {
    Found(Bound<'py, PyAny>),
    Missing,
    Unsupported,
}

#[inline]
pub fn dict_lookup<'py>(py: Python<'py>, d: *mut PyObj, k: *mut PyObj) -> DictLookup<'py> {
    assert_unlocked();
    let mut out = ptr::null_mut();
    // SAFETY: `v16_dict_lookup` enforces exact `dict`/`str` types and unicode-only keys
    // under the dict critical section, yielding a new owned ref in `out` only on rc == 1.
    let rc = unsafe { v16_dict_lookup(d, k, &mut out) };
    match rc {
        1 => {
            // SAFETY: `out` is the new owned reference yielded by `v16_dict_lookup`.
            unsafe { Bound::from_owned_ptr_or_opt(py, out) }
                .map_or(DictLookup::Unsupported, DictLookup::Found)
        }
        0 => DictLookup::Missing,
        _ => DictLookup::Unsupported,
    }
}

pub fn collect_live_functions<'py>(py: Python<'py>, g: *mut PyObj) -> Option<Bound<'py, PyList>> {
    assert_unlocked();
    // SAFETY: Attached caller supplies a live globals dict (or NULL); uses public CPython C API.
    unsafe {
        let append_dict = |dict: *mut PyObj, dst: *mut PyObj, want_modules: bool| -> bool {
            if dict.is_null() || ffi::PyDict_Check(dict) == 0 {
                return true;
            }
            let (mut pos, mut k, mut v, mut ok) = (0, ptr::null_mut(), ptr::null_mut(), true);
            #[cfg(Py_GIL_DISABLED)]
            let mut cs = MaybeUninit::<ffi::PyCriticalSection>::uninit();
            #[cfg(Py_GIL_DISABLED)]
            ffi::PyCriticalSection_Begin(cs.as_mut_ptr(), dict);
            while ffi::PyDict_Next(dict, &mut pos, &mut k, &mut v) != 0 {
                let keep = if want_modules {
                    ffi::PyModule_Check(v) != 0
                } else {
                    ffi::PyFunction_Check(v) != 0
                };
                if keep && ffi::PyList_Append(dst, v) < 0 {
                    ffi::PyErr_Clear();
                    ok = false;
                    break;
                }
            }
            #[cfg(Py_GIL_DISABLED)]
            ffi::PyCriticalSection_End(cs.as_mut_ptr());
            ok
        };
        let out = ffi::PyList_New(0);
        if out.is_null() {
            ffi::PyErr_Clear();
            return None;
        }
        if !append_dict(g, out, false) {
            ffi::Py_DECREF(out);
            return None;
        }
        let mods = ffi::PyList_New(0);
        if !mods.is_null() && append_dict(ffi::PyImport_GetModuleDict(), mods, true) {
            for i in 0..ffi::PyList_GET_SIZE(mods) {
                let md = ffi::PyModule_GetDict(ffi::PyList_GET_ITEM(mods, i));
                if !md.is_null() && !append_dict(md, out, false) {
                    break;
                }
                if !ffi::PyErr_Occurred().is_null() {
                    ffi::PyErr_Clear();
                }
            }
        } else if !ffi::PyErr_Occurred().is_null() {
            ffi::PyErr_Clear();
        }
        if !mods.is_null() {
            ffi::Py_DECREF(mods);
        }
        Bound::from_owned_ptr_or_opt(py, out).and_then(|o| o.cast_into::<PyList>().ok())
    }
}

#[inline]
pub fn register_watchers(fcb: FuncEventCb, dcb: DictEventCb) -> Result<(i32, i32), i32> {
    assert_unlocked();
    let (mut fid, mut did) = (-1 as c_int, -1 as c_int);
    // SAFETY: Atomically registers process-wide normalized watcher callbacks outside locks.
    let rc = unsafe { v16_register_watchers(fcb, dcb, &mut fid, &mut did) };
    if rc == 0 { Ok((fid, did)) } else { Err(rc) }
}

#[inline]
pub fn watch_dict(watcher_id: i32, dict: *mut PyObj) -> bool {
    assert_unlocked();
    if watcher_id < 0 || dict.is_null() {
        return false;
    }
    // SAFETY: Caller passes a live dict pointer and valid watcher id outside locks.
    unsafe {
        if ffi::PyDict_CheckExact(dict) == 0 {
            return false;
        }
        if ffi::PyDict_Watch(watcher_id, dict) == 0 {
            return true;
        }
        ffi::PyErr_Clear();
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_idx_checked_bounds() {
        assert_eq!(local_idx(0), Ok(0));
        assert_eq!(local_idx(u32::from(u16::MAX)), Ok(u16::MAX));
        assert!(local_idx(u32::from(u16::MAX) + 1).is_err());
    }

    #[test]
    fn stock_vc_retries_after_failure() {
        let slot = AtomicUsize::new(0);
        let init = Mutex::new(());
        let probing = Cell::new(false);
        let calls = Cell::new(0usize);
        assert!(
            resolve_stock_vc(&slot, &init, &probing, || {
                calls.set(calls.get() + 1);
                0
            })
            .is_none()
        );
        assert!(!probing.get());
        let sentinel = 0x1234_usize;
        let first = resolve_stock_vc(&slot, &init, &probing, || {
            calls.set(calls.get() + 1);
            sentinel
        });
        assert_eq!(first.map(|p| p as usize), Some(sentinel));
        let second = resolve_stock_vc(&slot, &init, &probing, || {
            calls.set(calls.get() + 1);
            0x5678
        });
        assert_eq!(second.map(|p| p as usize), Some(sentinel));
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn stock_vc_reentry_fails_closed() {
        let slot = AtomicUsize::new(0);
        let init = Mutex::new(());
        let probing = Cell::new(false);
        let reentered = Cell::new(false);
        let sentinel = 0x2468_usize;
        let got = resolve_stock_vc(&slot, &init, &probing, || {
            reentered.set(true);
            assert!(resolve_stock_vc(&slot, &init, &probing, || 0x9999).is_none());
            sentinel
        });
        assert!(reentered.get());
        assert!(!probing.get());
        assert_eq!(got.map(|p| p as usize), Some(sentinel));
    }

    #[test]
    fn stock_vc_contended_fails_closed() {
        let slot = AtomicUsize::new(0);
        let init = Mutex::new(());
        let probing = Cell::new(false);
        let held = init.lock().unwrap();
        assert!(resolve_stock_vc(&slot, &init, &probing, || 0x9999).is_none());
        drop(held);
        assert_eq!(slot.load(Ordering::Acquire), 0);
        let got = resolve_stock_vc(&slot, &init, &probing, || 0x4321);
        assert_eq!(got.map(|p| p as usize), Some(0x4321));
    }
}
