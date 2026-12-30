// SPDX-License-Identifier: MIT
//! Single authority for scalar operator algebra, typing rules, and Python-exact semantics.

use crate::rep::{Val, ValType};

/// Largest `f64` values whose `exp`/`expm1`, `exp2`, and `sinh`/`cosh` stay finite under IEEE-754.
pub const F64_EXP_MAX_BITS: u64 = 0x4086_2E42_FEFA_39EF; // 709.78271289338397
pub const F64_EXP2_MAX_BITS: u64 = 0x408F_FFFF_FFFF_FFFF; // 1023.9999999999999
pub const F64_SINH_MAX_BITS: u64 = 0x4086_33CE_8FB9_F87D; // 710.4758600739439

/// Declarative domain/overflow guard for unary `math.*` ops matching CPython 3.15 exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathGuard {
    None,
    NonNeg,
    Pos,
    Finite,
    Unit,
    OpenUnit,
    GeOne,
    GtNegOne,
    ExpMax(u64),
    AbsExpMax(u64),
}

impl MathGuard {
    /// Returns `true` when `x` is valid natively (always `true` for `NaN`, matching CPython).
    pub fn allows(self, x: f64) -> bool {
        if x.is_nan() {
            return true;
        }
        match self {
            Self::None => true,
            Self::NonNeg => x >= 0.0,
            Self::Pos => x > 0.0,
            Self::Finite => !x.is_infinite(),
            Self::Unit => x.abs() <= 1.0,
            Self::OpenUnit => x.abs() < 1.0,
            Self::GeOne => x >= 1.0,
            Self::GtNegOne => x > -1.0,
            Self::ExpMax(bits) => x <= f64::from_bits(bits) || x == f64::INFINITY,
            Self::AbsExpMax(bits) => {
                let a = x.abs();
                a <= f64::from_bits(bits) || a == f64::INFINITY
            }
        }
    }
}

macro_rules! define_math1 {
    ($($var:ident => $name:literal, $guard:expr, $func:path;)+) => {
        /// Unary stdlib `math.*` function identifier (27 pure `f64 -> f64` ops).
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Math1 { $($var,)+ }

        impl Math1 {
            pub const ALL: &'static [Self] = &[$(Self::$var,)+];
            pub const COUNT: usize = Self::ALL.len();

            pub const fn name(self) -> &'static str {
                match self { $(Self::$var => $name,)+ }
            }

            pub const fn guard(self) -> MathGuard {
                match self { $(Self::$var => $guard,)+ }
            }

            pub const fn is_pure(self) -> bool {
                matches!(self.guard(), MathGuard::None)
            }

            pub fn eval_raw(self, x: f64) -> f64 {
                match self { $(Self::$var => $func(x),)+ }
            }
        }
    };
}

define_math1! {
    Sqrt    => "sqrt",    MathGuard::NonNeg,                     f64::sqrt;
    Cbrt    => "cbrt",    MathGuard::None,                       f64::cbrt;
    Sin     => "sin",     MathGuard::Finite,                     f64::sin;
    Cos     => "cos",     MathGuard::Finite,                     f64::cos;
    Tan     => "tan",     MathGuard::Finite,                     f64::tan;
    Asin    => "asin",    MathGuard::Unit,                       f64::asin;
    Acos    => "acos",    MathGuard::Unit,                       f64::acos;
    Atan    => "atan",    MathGuard::None,                       f64::atan;
    Sinh    => "sinh",    MathGuard::AbsExpMax(F64_SINH_MAX_BITS), f64::sinh;
    Cosh    => "cosh",    MathGuard::AbsExpMax(F64_SINH_MAX_BITS), f64::cosh;
    Tanh    => "tanh",    MathGuard::None,                       f64::tanh;
    Asinh   => "asinh",   MathGuard::None,                       f64::asinh;
    Acosh   => "acosh",   MathGuard::GeOne,                      f64::acosh;
    Atanh   => "atanh",   MathGuard::OpenUnit,                   f64::atanh;
    Exp     => "exp",     MathGuard::ExpMax(F64_EXP_MAX_BITS),   f64::exp;
    Exp2    => "exp2",    MathGuard::ExpMax(F64_EXP2_MAX_BITS),  f64::exp2;
    Expm1   => "expm1",   MathGuard::ExpMax(F64_EXP_MAX_BITS),   f64::exp_m1;
    Log     => "log",     MathGuard::Pos,                        f64::ln;
    Log2    => "log2",    MathGuard::Pos,                        f64::log2;
    Log10   => "log10",   MathGuard::Pos,                        f64::log10;
    Log1p   => "log1p",   MathGuard::GtNegOne,                   f64::ln_1p;
    Fabs    => "fabs",    MathGuard::None,                       f64::abs;
    Floor   => "floor",   MathGuard::None,                       f64::floor;
    Ceil    => "ceil",    MathGuard::None,                       f64::ceil;
    Trunc   => "trunc",   MathGuard::None,                       f64::trunc;
    Degrees => "degrees", MathGuard::None,                       f64::to_degrees;
    Radians => "radians", MathGuard::None,                       f64::to_radians;
}

/// Binary stdlib `math.*` function identifier (4 pure `(f64, f64) -> f64` ops).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Math2 {
    Hypot,
    Atan2,
    Copysign,
    Pow,
}

impl Math2 {
    pub const ALL: &'static [Self] = &[Self::Hypot, Self::Atan2, Self::Copysign, Self::Pow];
    pub const COUNT: usize = Self::ALL.len();

    pub const fn name(self) -> &'static str {
        match self {
            Self::Hypot => "hypot",
            Self::Atan2 => "atan2",
            Self::Copysign => "copysign",
            Self::Pow => "pow",
        }
    }

    pub const fn is_pure(self) -> bool {
        !matches!(self, Self::Pow)
    }
}

/// Exact CPython `math.pow(x, y)` returning `None` on domain or finite-overflow errors.
pub fn py_pow_f64(x: f64, y: f64) -> Option<f64> {
    if (x == 0.0 && y < 0.0 && y.is_finite())
        || (x < 0.0 && x.is_finite() && y.is_finite() && y.fract() != 0.0)
    {
        return None;
    }
    let r = x.powf(y);
    (!(x.is_finite() && y.is_finite() && r.is_infinite())).then_some(r)
}

/// Orthogonal unary scalar operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    BitNot,
    Math(Math1),
}

impl UnaryOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::BitNot => "bit_not",
            Self::Math(m) => m.name(),
        }
    }

    /// Single-authority typing rule for unary operators.
    pub const fn result_type(self, operand: ValType) -> Result<ValType, &'static str> {
        match (self, operand) {
            (Self::Neg | Self::Abs, ValType::I64 | ValType::F64) => Ok(operand),
            (Self::BitNot, ValType::I64) => Ok(ValType::I64),
            (Self::Math(_), ValType::F64) => Ok(ValType::F64),
            (Self::Neg | Self::Abs, ValType::Bool) => Err("neg/abs expects i64 or f64"),
            (Self::BitNot, ValType::F64 | ValType::Bool) => Err("bit_not expects i64"),
            (Self::Math(_), ValType::I64 | ValType::Bool) => Err("math unary op expects f64"),
        }
    }
}

/// Orthogonal binary scalar operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Math(Math2),
}

impl BinaryOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::FloorDiv => "floor_div",
            Self::Mod => "mod",
            Self::BitAnd => "bit_and",
            Self::BitOr => "bit_or",
            Self::BitXor => "bit_xor",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Math(m) => m.name(),
        }
    }

    /// Single-authority typing rule for binary operators.
    pub const fn result_type(self, lhs: ValType, rhs: ValType) -> Result<ValType, &'static str> {
        if lhs as u8 != rhs as u8 {
            return Err("binary op requires matching operand types");
        }
        match (self, lhs) {
            (
                Self::Add | Self::Sub | Self::Mul | Self::FloorDiv | Self::Mod,
                ValType::I64 | ValType::F64,
            ) => Ok(lhs),
            (Self::Div | Self::Math(_), ValType::F64) => Ok(ValType::F64),
            (Self::BitAnd | Self::BitOr | Self::BitXor | Self::Shl | Self::Shr, ValType::I64) => {
                Ok(ValType::I64)
            }
            (Self::Add | Self::Sub | Self::Mul | Self::FloorDiv | Self::Mod, ValType::Bool) => {
                Err("arithmetic op expects i64 or f64")
            }
            (Self::Div | Self::Math(_), ValType::I64 | ValType::Bool) => {
                Err("float binary op expects f64")
            }
            (
                Self::BitAnd | Self::BitOr | Self::BitXor | Self::Shl | Self::Shr,
                ValType::F64 | ValType::Bool,
            ) => Err("bitwise/shift op expects i64"),
        }
    }
}

/// Signed integer and IEEE-754 float comparison predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpPred {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpPred {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }

    /// Single-authority typing rule for comparisons.
    pub const fn validate(self, lhs: ValType, rhs: ValType) -> Result<ValType, &'static str> {
        match (lhs, rhs) {
            (ValType::I64, ValType::I64) | (ValType::F64, ValType::F64) => Ok(ValType::Bool),
            _ => Err("compare requires matching i64 or f64 operands"),
        }
    }

    pub const fn eval_i64(self, a: i64, b: i64) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }

    pub fn eval_f64(self, a: f64, b: f64) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}

/// Single-authority typing rule for `PrimOp::Cast`.
pub const fn cast_result_type(from: ValType, to: ValType) -> Result<ValType, &'static str> {
    match (from, to) {
        (ValType::I64, ValType::F64) | (ValType::F64 | ValType::Bool, ValType::I64) => Ok(to),
        _ => Err("unsupported cast pair"),
    }
}

/// Exact Python floor-division and modulo for signed `i64` (`None` on div-by-zero or `MIN // -1`).
pub const fn py_divmod_i64(a: i64, b: i64) -> Option<(i64, i64)> {
    if b == 0 || (a == i64::MIN && b == -1) {
        return None;
    }
    let (q, r) = (a / b, a % b);
    let adj = r != 0 && (r ^ b) < 0;
    Some((q - adj as i64, if adj { r + b } else { r }))
}

/// Exact CPython `float._float_div_mod` helper (caller must deopt when `wx == 0.0`).
pub fn py_divmod_f64(vx: f64, wx: f64) -> (f64, f64) {
    let mut r = vx % wx;
    let mut div = (vx - r) / wx;
    if r != 0.0 {
        if (wx < 0.0) != (r < 0.0) {
            r += wx;
            div -= 1.0;
        }
    } else if !r.is_nan() {
        r = 0.0_f64.copysign(wx);
    }
    let floordiv = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0.0_f64.copysign(vx / wx)
    };
    (floordiv, r)
}

/// Exact CPython `float.__floordiv__` (caller must deopt when `b == 0.0`).
pub fn py_floordiv_f64(a: f64, b: f64) -> f64 {
    py_divmod_f64(a, b).0
}

/// Exact CPython `float.__mod__` (caller must deopt when `b == 0.0`).
pub fn py_mod_f64(a: f64, b: f64) -> f64 {
    py_divmod_f64(a, b).1
}

/// Evaluate a verified unary operation; returns `None` when native code must deopt.
pub fn eval_unary(op: UnaryOp, val: Val) -> Option<Val> {
    match (op, val) {
        (UnaryOp::Neg, Val::I64(x)) => x.checked_neg().map(Val::I64),
        (UnaryOp::Neg, Val::F64(x)) => Some(Val::F64(-x)),
        (UnaryOp::Abs, Val::I64(x)) => x.checked_abs().map(Val::I64),
        (UnaryOp::Abs, Val::F64(x)) => Some(Val::F64(x.abs())),
        (UnaryOp::BitNot, Val::I64(x)) => Some(Val::I64(!x)),
        (UnaryOp::Math(m), Val::F64(x)) => m.guard().allows(x).then(|| Val::F64(m.eval_raw(x))),
        _ => unreachable!("unverified unary operand type"),
    }
}

/// Evaluate a verified binary operation; returns `None` when native code must deopt.
pub fn eval_binary(op: BinaryOp, lhs: Val, rhs: Val) -> Option<Val> {
    match (op, lhs, rhs) {
        (BinaryOp::Add, Val::I64(a), Val::I64(b)) => a.checked_add(b).map(Val::I64),
        (BinaryOp::Add, Val::F64(a), Val::F64(b)) => Some(Val::F64(a + b)),
        (BinaryOp::Sub, Val::I64(a), Val::I64(b)) => a.checked_sub(b).map(Val::I64),
        (BinaryOp::Sub, Val::F64(a), Val::F64(b)) => Some(Val::F64(a - b)),
        (BinaryOp::Mul, Val::I64(a), Val::I64(b)) => a.checked_mul(b).map(Val::I64),
        (BinaryOp::Mul, Val::F64(a), Val::F64(b)) => Some(Val::F64(a * b)),
        (BinaryOp::Div, Val::F64(a), Val::F64(b)) => (b != 0.0).then_some(Val::F64(a / b)),
        (BinaryOp::FloorDiv, Val::I64(a), Val::I64(b)) => {
            py_divmod_i64(a, b).map(|(q, _)| Val::I64(q))
        }
        (BinaryOp::FloorDiv, Val::F64(a), Val::F64(b)) => {
            (b != 0.0).then(|| Val::F64(py_floordiv_f64(a, b)))
        }
        (BinaryOp::Mod, Val::I64(a), Val::I64(b)) => py_divmod_i64(a, b).map(|(_, r)| Val::I64(r)),
        (BinaryOp::Mod, Val::F64(a), Val::F64(b)) => (b != 0.0).then(|| Val::F64(py_mod_f64(a, b))),
        (BinaryOp::BitAnd, Val::I64(a), Val::I64(b)) => Some(Val::I64(a & b)),
        (BinaryOp::BitOr, Val::I64(a), Val::I64(b)) => Some(Val::I64(a | b)),
        (BinaryOp::BitXor, Val::I64(a), Val::I64(b)) => Some(Val::I64(a ^ b)),
        (BinaryOp::Shl, Val::I64(a), Val::I64(s)) => {
            if !(0..64).contains(&s) {
                return None;
            }
            let r = a << s;
            ((r >> s) == a).then_some(Val::I64(r))
        }
        (BinaryOp::Shr, Val::I64(a), Val::I64(s)) => (s >= 0).then(|| Val::I64(a >> s.min(63))),
        (BinaryOp::Math(Math2::Hypot), Val::F64(a), Val::F64(b)) => Some(Val::F64(a.hypot(b))),
        (BinaryOp::Math(Math2::Atan2), Val::F64(a), Val::F64(b)) => Some(Val::F64(a.atan2(b))),
        (BinaryOp::Math(Math2::Copysign), Val::F64(a), Val::F64(b)) => {
            Some(Val::F64(a.copysign(b)))
        }
        (BinaryOp::Math(Math2::Pow), Val::F64(a), Val::F64(b)) => py_pow_f64(a, b).map(Val::F64),
        _ => unreachable!("unverified binary operand types"),
    }
}

/// Evaluate a verified scalar cast; returns `None` when native code must deopt.
pub fn eval_cast(val: Val, to: ValType) -> Option<Val> {
    match (val, to) {
        (Val::I64(x), ValType::F64) => Some(Val::F64(x as f64)),
        (Val::F64(x), ValType::I64) => (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
            .contains(&x)
            .then_some(Val::I64(x as i64)),
        (Val::Bool(b), ValType::I64) => Some(Val::I64(i64::from(b))),
        _ => unreachable!("unverified cast operand types"),
    }
}
