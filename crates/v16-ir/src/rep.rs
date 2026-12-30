// SPDX-License-Identifier: MIT
//! Core SSA entity identifiers, scalar value representations, constants, and runtime values.

use cranelift_entity::entity_impl;

/// SSA value identifier inside a [`crate::PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ValueId(u32);
entity_impl!(ValueId);

/// Instruction identifier inside a [`crate::PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct InstId(u32);
entity_impl!(InstId);

/// Basic block identifier inside a [`crate::PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockId(u32);
entity_impl!(BlockId);

/// Primitive scalar value representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ValType {
    I64,
    F64,
    Bool,
}

impl ValType {
    /// Short lowercase representation name used in formatted IR.
    pub const fn name(self) -> &'static str {
        match self {
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Bool => "bool",
        }
    }
}

/// Alias matching the PrimIR `ValRep` vocabulary.
pub type ValRep = ValType;

/// Immediate scalar constant payload carried by `PrimOp::Constant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstVal {
    I64(i64),
    F64(u64),
    Bool(bool),
}

impl ConstVal {
    /// Construct an `f64` constant preserving exact IEEE-754 bit patterns (incl. `-0.0`/NaN).
    pub const fn f64(value: f64) -> Self {
        Self::F64(value.to_bits())
    }

    pub const fn ty(self) -> ValType {
        match self {
            Self::I64(_) => ValType::I64,
            Self::F64(_) => ValType::F64,
            Self::Bool(_) => ValType::Bool,
        }
    }

    pub const fn to_val(self) -> Val {
        match self {
            Self::I64(v) => Val::I64(v),
            Self::F64(bits) => Val::F64(f64::from_bits(bits)),
            Self::Bool(b) => Val::Bool(b),
        }
    }
}

/// Typed runtime value for [`crate::eval_reference`] and ABI bit conversion.
#[derive(Debug, Clone, Copy)]
pub enum Val {
    I64(i64),
    F64(f64),
    Bool(bool),
}

impl Val {
    pub const fn ty(self) -> ValType {
        match self {
            Self::I64(_) => ValType::I64,
            Self::F64(_) => ValType::F64,
            Self::Bool(_) => ValType::Bool,
        }
    }

    pub const fn to_bits(self) -> u64 {
        match self {
            Self::I64(v) => v as u64,
            Self::F64(v) => v.to_bits(),
            Self::Bool(v) => v as u64,
        }
    }

    pub const fn from_bits(ty: ValType, bits: u64) -> Self {
        match ty {
            ValType::I64 => Self::I64(bits as i64),
            ValType::F64 => Self::F64(f64::from_bits(bits)),
            ValType::Bool => Self::Bool(bits != 0),
        }
    }

    pub fn bit_eq(self, other: Self) -> bool {
        self.ty() == other.ty() && self.to_bits() == other.to_bits()
    }
}
