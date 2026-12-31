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

    #[inline]
    pub fn eval_raw(self, x: f64, y: f64) -> f64 {
        match self {
            Self::Hypot => py_hypot_f64(x, y),
            Self::Atan2 => x.atan2(y),
            Self::Copysign => x.copysign(y),
            Self::Pow => x.powf(y),
        }
    }
}

/// Computes CPython-compatible `hypot` using Borges, “Algorithm 1014: An Improved
/// Algorithm for hypot(a, b),” ACM Transactions on Mathematical Software 46(4), 2020.
///
/// The fast path avoids GPR input transfers (`fmov`), division, and data-dependent
/// branches by overlapping `u_bits` extraction from `s` with `fsqrt` latency and
/// applying a branchless ±1 ULP adjustment outside a 1e-6 near-midpoint band.
#[inline(always)]
pub fn py_hypot_f64(x: f64, y: f64) -> f64 {
    const SMALL: f64 = f64::from_bits(0x23d0_0000_0000_0000); // 2^-450
    const BIG: f64 = f64::from_bits(0x5f30_0000_0000_0000); // 2^500
    const MANT_MASK: u64 = 0x000f_ffff_ffff_ffff;
    let (ax, ay) = (x.abs(), y.abs());
    let (a, b) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if (SMALL..=BIG).contains(&a) && b >= 0.0 {
        let (a_sq, b_sq) = (a * a, b * b);
        let s = a.mul_add(a, b_sq);
        let h = s.sqrt();
        // Overlap residual FMAs + u_bits extraction from s with fsqrt latency (ILP):
        let u = f64::from_bits((((s.to_bits() >> 52) + 919) >> 1) << 52);
        let a_lo = a.mul_add(a, -a_sq);
        let b_lo = b.mul_add(b, -b_sq);
        let r_ab = ((a_sq - s) + b_sq) + (a_lo + b_lo);
        let err = h.mul_add(h, -s) - r_ab;
        let hu = h * u;
        let hb = h.to_bits();
        if (hb & MANT_MASK) == 0 || (err.abs() - hu).abs() <= hu * 1e-6 {
            return py_hypot_refine(h, err);
        }
        let inc = u64::from(err < -hu);
        let dec = u64::from(err > hu);
        return f64::from_bits(hb.wrapping_add(inc).wrapping_sub(dec));
    }
    py_hypot_slow(x, y)
}

/// Veltkamp-Dekker exact squaring error `a * a - a_sq` without hardware FMA.
#[inline(always)]
fn sqr_err_dekker(a: f64, a_sq: f64) -> f64 {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * a;
    let a_hi = c - (c - a);
    let a_lo = a - a_hi;
    ((a_hi * a_hi - a_sq) + 2.0 * a_hi * a_lo) + a_lo * a_lo
}

/// Computes CPython-compatible `hypot` without hardware FMA (for baseline `x86_64`),
/// using Veltkamp-Dekker exact squaring + Borges (2020) branchless ±1 ULP adjustment.
#[inline(always)]
pub fn py_hypot_f64_dekker(x: f64, y: f64) -> f64 {
    const SMALL: f64 = f64::from_bits(0x23d0_0000_0000_0000); // 2^-450
    const BIG: f64 = f64::from_bits(0x5f30_0000_0000_0000); // 2^500
    const MANT_MASK: u64 = 0x000f_ffff_ffff_ffff;
    let (ax, ay) = (x.abs(), y.abs());
    let (a, b) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if (SMALL..=BIG).contains(&a) && b >= 0.0 {
        let (a_sq, b_sq) = (a * a, b * b);
        let s = a_sq + b_sq;
        let h = s.sqrt();
        let u = f64::from_bits((((s.to_bits() >> 52) + 919) >> 1) << 52);
        let a_lo = sqr_err_dekker(a, a_sq);
        let b_lo = sqr_err_dekker(b, b_sq);
        let r_ab = (b_sq - (s - a_sq)) + (a_lo + b_lo);
        let h_sq = h * h;
        let h_lo = sqr_err_dekker(h, h_sq);
        let err = ((h_sq - s) + h_lo) - r_ab;
        let hu = h * u;
        let hb = h.to_bits();
        if (hb & MANT_MASK) == 0 || (err.abs() - hu).abs() <= hu * 1e-6 {
            return py_hypot_refine(h, err);
        }
        let inc = u64::from(err < -hu);
        let dec = u64::from(err > hu);
        return f64::from_bits(hb.wrapping_add(inc).wrapping_sub(dec));
    }
    py_hypot_slow(x, y)
}

#[cold]
#[inline(never)]
fn py_hypot_refine(h: f64, err: f64) -> f64 {
    h - err / (2.0 * h)
}

#[cold]
#[inline(never)]
fn py_hypot_slow(x: f64, y: f64) -> f64 {
    const BIG: f64 = f64::from_bits(0x5f30_0000_0000_0000); // 2^500
    const SMALL: f64 = f64::from_bits(0x23d0_0000_0000_0000); // 2^-450
    const SCALE_UP: f64 = f64::from_bits(0x6570_0000_0000_0000); // 2^600
    const SCALE_DOWN: f64 = f64::from_bits(0x1a70_0000_0000_0000); // 2^-600
    const TINY_RATIO: f64 = f64::from_bits(0x3e40_0000_0000_0000); // 2^-27
    let (mut a, mut b) = (x.abs(), y.abs());
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    if b == 0.0 {
        return a;
    }
    let mut scale = 1.0;
    if a > BIG {
        a *= SCALE_DOWN;
        b *= SCALE_DOWN;
        scale = SCALE_UP;
    } else if a < SMALL {
        a *= SCALE_UP;
        b *= SCALE_UP;
        scale = SCALE_DOWN;
    }
    if b <= a * TINY_RATIO {
        return a * scale;
    }
    let (a_sq, b_sq) = (a * a, b * b);
    let s = a_sq + b_sq;
    let h = s.sqrt();
    let r_ab = (b_sq - (s - a_sq)) + (sqr_err_dekker(a, a_sq) + sqr_err_dekker(b, b_sq));
    let h_sq = h * h;
    let err = ((h_sq - s) + sqr_err_dekker(h, h_sq)) - r_ab;
    (h - err / (2.0 * h)) * scale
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

#[cfg(test)]
mod tests {
    use super::{py_hypot_f64, py_hypot_f64_dekker};

    #[test]
    fn hypot_matches_cpython_bits_and_edges() {
        for f in [py_hypot_f64, py_hypot_f64_dekker] {
            for (x, expected) in [
                (10, 0x3fe0_0002_18de_d0e8), // (0.001, 0.5) glibc x86_64 1-ULP witness
                (667, 0x3fe0_2448_db0e_f503),
                (688, 0x3fe0_2698_31f5_6a63),
                (703, 0x3fe0_2849_97b9_02ec),
            ] {
                assert_eq!(f(x as f64 * 0.0001, 0.5).to_bits(), expected);
            }
            assert_eq!(f(f64::INFINITY, f64::NAN), f64::INFINITY);
            assert_eq!(f(f64::NAN, f64::INFINITY), f64::INFINITY);
            assert!(f(1.0, f64::NAN).is_nan());
            assert!(f(f64::NAN, 1.0).is_nan());
            assert_eq!(f(0.0, -0.0).to_bits(), 0);
            assert_eq!(f(-0.0, 0.0).to_bits(), 0);
            assert_eq!(f(3.0, 4.0), 5.0);
            assert_eq!(f(0.6, 0.8), 1.0);
            assert_eq!(f(1.0, 2.0_f64.powi(-26)), 1.0);
            assert_eq!(f(1.0, 2.0_f64.powi(-27)), 1.0);
            assert_eq!(f(1.0, 2.0_f64.powi(-53)), 1.0);
            assert_eq!(
                f(
                    f64::from_bits(0x4eae_2564_df60_4448),
                    f64::from_bits(0x4ee8_d581_23b3_b8a8)
                )
                .to_bits(),
                0x4ee8_e7c6_809a_35c9
            );
            assert_eq!(
                f(
                    f64::from_bits(0x40e2_b901_695f_cc6e),
                    f64::from_bits(0x410a_c54e_b047_8156)
                )
                .to_bits(),
                0x410b_2d45_88ca_c8c6
            );
            assert_eq!(f(f64::from_bits(1), f64::from_bits(1)).to_bits(), 1);
            assert_eq!(f(f64::MAX, f64::MAX), f64::INFINITY);
            assert_eq!(
                f(1e200, 1e200).to_bits(),
                (1e200_f64 * std::f64::consts::SQRT_2).to_bits()
            );
            let small = f64::from_bits(0x23d0_0000_0000_0000);
            let just_above_tiny_ratio = f64::from_bits(0x2230_0000_0000_0001);
            assert_eq!(
                f(small, just_above_tiny_ratio).to_bits(),
                0x23d0_0000_0000_0001
            );
            assert_eq!(f(small, f64::from_bits(1)), small);
            assert_eq!(
                f(
                    f64::from_bits(0x20b0_0000_0000_0000),
                    f64::from_bits(0x1f10_0000_0000_0001)
                )
                .to_bits(),
                0x20b0_0000_0000_0001
            );
        }
    }
}
