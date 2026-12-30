// SPDX-License-Identifier: MIT
//! Proc-macro generating single-source-of-truth orthogonal IR enums, metadata, and visitors.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Ident, Result, Token, Type, braced, parse_macro_input};

const MAX_PRIM_OPS: usize = 32;
const VALID_CATEGORIES: &[&str] = &[
    "ScalarAlgebra",
    "Speculation",
    "Memory",
    "Ownership",
    "Control",
    "Stream",
];
const VALID_EFFECTS: &[&str] = &["Pure", "MayDeopt", "MayRunPython", "MemWrite"];

struct OpField {
    name: Ident,
    ty: Type,
}

struct OpSpec {
    name: Ident,
    fields: Vec<OpField>,
    category: Ident,
    effect: Ident,
}

struct OpTable(Vec<OpSpec>);

impl Parse for OpField {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![:]>()?;
        Ok(Self {
            name,
            ty: input.parse()?,
        })
    }
}

fn parse_named_ident(input: ParseStream<'_>, expected: &str, allowed: &[&str]) -> Result<Ident> {
    let kw: Ident = input.parse()?;
    if kw != expected {
        return Err(syn::Error::new(kw.span(), format!("expected `{expected}`")));
    }
    input.parse::<Token![:]>()?;
    let val: Ident = input.parse()?;
    if !allowed.iter().any(|&a| val == a) {
        return Err(syn::Error::new(
            val.span(),
            format!(
                "invalid {expected} `{val}`; expected one of: {}",
                allowed.join(", ")
            ),
        ));
    }
    Ok(val)
}

impl Parse for OpSpec {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        let body;
        braced!(body in input);
        let fields = Punctuated::<OpField, Token![,]>::parse_terminated(&body)?
            .into_iter()
            .collect();
        input.parse::<Token![,]>()?;
        let category = parse_named_ident(input, "category", VALID_CATEGORIES)?;
        input.parse::<Token![,]>()?;
        let effect = parse_named_ident(input, "effect", VALID_EFFECTS)?;
        input.parse::<Token![;]>()?;
        Ok(Self {
            name,
            fields,
            category,
            effect,
        })
    }
}

impl Parse for OpTable {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut ops = Vec::new();
        let mut seen = BTreeSet::new();
        while !input.is_empty() {
            let spec: OpSpec = input.parse()?;
            if !seen.insert(spec.name.to_string()) {
                return Err(syn::Error::new(
                    spec.name.span(),
                    format!("duplicate PrimOp `{}` in define_ops!", spec.name),
                ));
            }
            ops.push(spec);
        }
        if ops.is_empty() {
            return Err(syn::Error::new(
                proc_macro2::Span::call_site(),
                "define_ops! requires between 1 and 32 operations, got 0",
            ));
        }
        if ops.len() > MAX_PRIM_OPS {
            return Err(syn::Error::new(
                ops[MAX_PRIM_OPS].name.span(),
                format!(
                    "define_ops! requires between 1 and {MAX_PRIM_OPS} orthogonal operations, got {}",
                    ops.len()
                ),
            ));
        }
        Ok(Self(ops))
    }
}

fn to_snake_case(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    for (i, &c) in cs.iter().enumerate() {
        let sep = i > 0
            && c.is_ascii_uppercase()
            && (cs[i - 1].is_ascii_lowercase()
                || cs[i - 1].is_ascii_digit()
                || cs.get(i + 1).is_some_and(|n| n.is_ascii_lowercase()));
        if sep {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// Defines `OpCategory`, `OpEffect`, `PrimOp`, `PrimOpKind`, `PRIM_OP_COUNT`, `PRIM_OP_NAMES`,
/// metadata helpers (`kind`, `name`, `category`, `effect`, `is_pure`, `may_run_python`),
/// and exhaustive `PrimVisitor` from one declarative 1..=32 table.
#[proc_macro]
pub fn define_ops(input: TokenStream) -> TokenStream {
    let OpTable(ops) = parse_macro_input!(input as OpTable);
    let op_count = ops.len();
    let mut variants = Vec::with_capacity(op_count);
    let mut kinds = Vec::with_capacity(op_count);
    let mut names = Vec::with_capacity(op_count);
    let mut kind_arms = Vec::with_capacity(op_count);
    let mut name_arms = Vec::with_capacity(op_count);
    let mut cat_arms = Vec::with_capacity(op_count);
    let mut eff_arms = Vec::with_capacity(op_count);
    let mut methods = Vec::with_capacity(op_count);
    let mut visit_arms = Vec::with_capacity(op_count);
    for op in &ops {
        let (id, cat, eff) = (&op.name, &op.category, &op.effect);
        let name = id.to_string();
        let fns: Vec<&Ident> = op.fields.iter().map(|f| &f.name).collect();
        let ftys: Vec<&Type> = op.fields.iter().map(|f| &f.ty).collect();
        let m = format_ident!("visit_{}", to_snake_case(&name));
        variants.push(quote! { #id { #( #fns: #ftys ),* } });
        kinds.push(quote! { #id });
        names.push(quote! { #name });
        kind_arms.push(quote! { Self::#id { .. } => PrimOpKind::#id });
        name_arms.push(quote! { Self::#id { .. } => #name });
        cat_arms.push(quote! { Self::#id { .. } => OpCategory::#cat });
        eff_arms.push(quote! { Self::#id { .. } => OpEffect::#eff });
        methods.push(quote! { fn #m(&mut self, #( #fns: #ftys ),*); });
        visit_arms.push(quote! { Self::#id { #( #fns ),* } => visitor.#m(#( #fns ),*) });
    }
    quote! {
        /// Six-category PrimIR taxonomy matching the substrate orthogonal basis.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum OpCategory {
            ScalarAlgebra,
            Speculation,
            Memory,
            Ownership,
            Control,
            Stream,
        }

        /// Declared side-effect class for each primitive operation.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum OpEffect {
            Pure,
            MayDeopt,
            MayRunPython,
            MemWrite,
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum PrimOpKind { #( #kinds, )* }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum PrimOp { #( #variants, )* }

        pub const PRIM_OP_COUNT: usize = #op_count;
        pub const PRIM_OP_NAMES: &[&str] = &[ #( #names, )* ];
        const _: () = assert!(PRIM_OP_NAMES.len() == PRIM_OP_COUNT);

        impl PrimOp {
            pub const fn kind(&self) -> PrimOpKind { match self { #( #kind_arms, )* } }
            pub const fn name(&self) -> &'static str { match self { #( #name_arms, )* } }
            pub const fn category(&self) -> OpCategory { match self { #( #cat_arms, )* } }
            pub const fn effect(&self) -> OpEffect { match self { #( #eff_arms, )* } }
            pub const fn is_pure(&self) -> bool { matches!(self.effect(), OpEffect::Pure) }
            pub const fn may_run_python(&self) -> bool { matches!(self.effect(), OpEffect::MayRunPython) }
            pub fn accept<V: PrimVisitor>(&self, visitor: &mut V) {
                match *self { #( #visit_arms, )* }
            }
        }

        pub trait PrimVisitor { #( #methods )* }
    }
    .into()
}
