// SPDX-License-Identifier: MIT
//! Declarative pure-scalar `math.*` standard-library operations.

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

    pub fn eval_raw(self, x: f64, y: f64) -> f64 {
        match self {
            Self::Hypot => x.hypot(y),
            Self::Atan2 => x.atan2(y),
            Self::Copysign => x.copysign(y),
            Self::Pow => x.powf(y),
        }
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
