// SPDX-License-Identifier: MIT
//! Proc-macros generating single-source-of-truth IR enums/visitors and Python dict encoders.

#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Data, DeriveInput, Fields, Ident, LitBool, Result, Token, Type, braced, parse_macro_input};

struct OpField { name: Ident, ty: Type }
struct OpSpec { name: Ident, fields: Vec<OpField>, may_run_python: bool }
struct OpTable(Vec<OpSpec>);

impl Parse for OpField {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![:]>()?;
        Ok(Self { name, ty: input.parse()? })
    }
}

impl Parse for OpSpec {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        let body;
        braced!(body in input);
        let fields = Punctuated::<OpField, Token![,]>::parse_terminated(&body)?.into_iter().collect();
        input.parse::<Token![,]>()?;
        let kw: Ident = input.parse()?;
        if kw != "may_run_python" {
            return Err(syn::Error::new(kw.span(), "expected `may_run_python`"));
        }
        input.parse::<Token![:]>()?;
        let may_run_python = input.parse::<LitBool>()?.value();
        input.parse::<Token![;]>()?;
        Ok(Self { name, fields, may_run_python })
    }
}

impl Parse for OpTable {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut ops = Vec::new();
        while !input.is_empty() {
            ops.push(input.parse()?);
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
        if sep { out.push('_'); }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// Defines `PrimOp`, `PrimOpKind`, `PRIM_OP_NAMES`, metadata helpers, and exhaustive `PrimVisitor`.
#[proc_macro]
pub fn define_ops(input: TokenStream) -> TokenStream {
    let OpTable(ops) = parse_macro_input!(input as OpTable);
    let mut out = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for op in &ops {
        let id = &op.name;
        let name = id.to_string();
        let fns: Vec<&Ident> = op.fields.iter().map(|f| &f.name).collect();
        let ftys: Vec<&Type> = op.fields.iter().map(|f| &f.ty).collect();
        let m = format_ident!("visit_{}", to_snake_case(&name));
        let py = op.may_run_python;
        out.0.push(quote! { #id { #( #fns: #ftys ),* } });
        out.1.push(quote! { #id });
        out.2.push(quote! { #name });
        out.3.push(quote! { Self::#id { .. } => PrimOpKind::#id });
        out.4.push(quote! { Self::#id { .. } => #name });
        out.5.push(quote! { Self::#id { .. } => #py });
        out.6.push(quote! { fn #m(&mut self, #( #fns: #ftys ),*); });
        out.7.push(quote! { Self::#id { #( #fns ),* } => visitor.#m(#( #fns ),*) });
    }
    let (variants, kinds, names, kind_arms, name_arms, py_arms, methods, visit_arms) = out;
    quote! {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum PrimOpKind { #( #kinds, )* }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum PrimOp { #( #variants, )* }
        pub const PRIM_OP_NAMES: &[&str] = &[ #( #names, )* ];
        impl PrimOp {
            pub const fn kind(&self) -> PrimOpKind { match self { #( #kind_arms, )* } }
            pub const fn name(&self) -> &'static str { match self { #( #name_arms, )* } }
            pub const fn may_run_python(&self) -> bool { match self { #( #py_arms, )* } }
            pub fn accept<V: PrimVisitor>(&self, visitor: &mut V) {
                match *self { #( #visit_arms, )* }
            }
        }
        pub trait PrimVisitor { #( #methods )* }
    }
    .into()
}

/// Derives `ToPyDictFields` for a named-field struct without coupling IR crates to `pyo3-ffi`.
#[proc_macro_derive(ToPyDict)]
pub fn derive_to_py_dict(input: TokenStream) -> TokenStream {
    let parsed = parse_macro_input!(input as DeriveInput);
    let ident = &parsed.ident;
    let Data::Struct(data) = &parsed.data else {
        return syn::Error::new_spanned(ident, "ToPyDict only supports structs").to_compile_error().into();
    };
    let Fields::Named(fields) = &data.fields else {
        return syn::Error::new_spanned(ident, "ToPyDict requires named fields").to_compile_error().into();
    };
    let emits = fields.named.iter().map(|f| {
        let fname = f.ident.as_ref().expect("named field");
        let key = fname.to_string();
        quote! { emit(#key, v16_ir::PyFieldVal::from(self.#fname.clone())); }
    });
    quote! {
        impl v16_ir::ToPyDictFields for #ident {
            fn visit_py_fields(&self, emit: &mut dyn FnMut(&'static str, v16_ir::PyFieldVal)) {
                #( #emits )*
            }
        }
    }
    .into()
}
