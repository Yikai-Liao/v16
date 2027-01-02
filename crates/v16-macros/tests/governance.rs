// SPDX-License-Identifier: MIT
//! Structural `syn = "3"` AST and Cargo-DAG governance authority.

#![cfg(not(miri))]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
use quote::ToTokens;
use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{
    AttrStyle, Attribute, Block, Expr, FnArg, Ident, ImplItemFn, Item, Local, Macro, Meta,
    MetaList, Pat, Path as SynPath, Safety, Signature, StaticMutability, Stmt, Token, TraitItemFn,
    Type,
};

const FORBID_UNSAFE_FILES: &[&str] = &[
    "crates/v16-macros/src/lib.rs",
    "crates/v16-ir/src/lib.rs",
    "crates/v16-codegen/src/lib.rs",
    "crates/v16-py/src/lifter.rs",
];
const FOREIGN_MOD_ALLOWLIST: &[&str] = &[
    "crates/v16-py/src/island.rs",
    "crates/v16-codepool/src/os_wx.rs",
    "crates/v16-codepool/src/eh_frame.rs",
];
const TARGET_ARCH_CFG_ALLOWLIST: &[&str] = &[
    "crates/v16-codegen/src/isa.rs",
    "crates/v16-codepool/src/os_wx.rs",
    "crates/v16-codepool/src/eh_frame.rs",
];
const DISALLOWED_METHODS_ALLOWLIST: &[&str] = &["crates/v16-codepool/src/os_wx.rs"];
const PURE_PYFREE_CRATES: &[&str] = &["v16-macros", "v16-ir", "v16-codegen", "v16-codepool"];
const MAX_ORTHOGONAL_TAG_VARIANTS: usize = 8;
const CONTAINER_FORMAT_TOKENS: &[&str] = &[
    "mv",
    "memview",
    "memoryview",
    "buf",
    "buffer",
    "list",
    "tuple",
    "array",
    "arr",
    "bytes",
    "bytearray",
    "seq",
    "slice",
    "vec",
    "str",
    "dict",
    "set",
];
const SCALAR_WIDTH_TOKENS: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64", "int", "float",
    "bool", "scalar", "narrow", "wide",
];
const OP_VERB_TOKENS: &[&str] = &[
    "add", "sub", "mul", "div", "mod", "rem", "neg", "abs", "cmp", "eq", "ne", "lt", "le", "gt",
    "ge", "load", "store", "and", "or", "xor", "shl", "shr",
];
const ALWAYS_BANNED_ALLOWS: &[&str] = &[
    "unsafe_code",
    "clippy::undocumented_unsafe_blocks",
    "clippy::disallowed_types",
];
const INT_TYS: &[&str] = &["usize", "u64", "isize", "i64", "u128", "i128"];
const PROC_MACRO_ATTRS: &[&str] = &["proc_macro", "proc_macro_derive", "proc_macro_attribute"];

fn sorted_dir(dir: &Path) -> Vec<PathBuf> {
    let mut ps: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .collect();
    ps.sort();
    ps
}

fn walk_rs(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) {
    for p in sorted_dir(dir) {
        if p.is_dir() {
            walk_rs(&p, root, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            let rel = p.strip_prefix(root).expect("under root").to_string_lossy();
            out.push((rel.replace('\\', "/"), p));
        }
    }
}

fn path_str(p: &SynPath) -> String {
    let segs: Vec<String> = p.segments.iter().map(|s| s.ident.to_string()).collect();
    segs.join("::")
}

fn last_id(p: &SynPath) -> Option<&Ident> {
    p.segments.last().map(|s| &s.ident)
}

fn has_ident(ts: TokenStream, target: &str) -> bool {
    ts.into_iter().any(|tt| match tt {
        TokenTree::Ident(id) => id == target,
        TokenTree::Group(g) => has_ident(g.stream(), target),
        TokenTree::Punct(_) | TokenTree::Literal(_) => false,
    })
}

/// True for `#[cfg(test)]` or `#[cfg(all(test, ...))]` (never `#[cfg(not(test))]`).
fn meta_is_cfg_test(meta: &Meta) -> bool {
    match meta {
        Meta::Path(p) => p.is_ident("test"),
        Meta::List(l) if l.path.is_ident("cfg") || l.path.is_ident("all") => l
            .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            .is_ok_and(|xs| xs.iter().any(meta_is_cfg_test)),
        Meta::List(_) | Meta::NameValue(_) => false,
    }
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .any(|a| a.path().is_ident("cfg") && meta_is_cfg_test(&a.meta))
}

fn lint_names(list: &MetaList) -> Vec<String> {
    let mut lints = Vec::new();
    let _ = list.parse_nested_meta(|m| {
        if !m.path.is_ident("reason") {
            lints.push(path_str(&m.path));
        }
        if m.input.peek(Token![=]) {
            let _ = m.value()?.parse::<syn::Lit>()?;
        }
        Ok(())
    });
    lints
}

fn is_raw_ptr_expr(mut e: &Expr, scopes: &[BTreeSet<String>]) -> bool {
    while let Expr::Paren(p) = e {
        e = &p.expr;
    }
    if let Expr::Group(g) = e {
        is_raw_ptr_expr(&g.expr, scopes)
    } else if let Expr::Cast(c) = e {
        matches!(*c.ty, Type::Ptr(_)) || is_raw_ptr_expr(&c.expr, scopes)
    } else if let Expr::MethodCall(mc) = e {
        mc.method == "as_ptr" || mc.method == "as_mut_ptr"
    } else if let Expr::Call(c) = e
        && let Expr::Path(ep) = &*c.func
    {
        last_id(&ep.path).is_some_and(|id| id == "as_ptr" || id == "as_mut_ptr")
    } else if let Expr::Path(ep) = e
        && ep.qself.is_none()
    {
        ep.path.get_ident().is_some_and(|id| {
            let s = id.to_string();
            scopes.iter().rev().any(|sc| sc.contains(&s))
        })
    } else {
        false
    }
}

fn pat_ident(pat: &Pat) -> Option<String> {
    if let Pat::Ident(pi) = pat {
        Some(pi.ident.to_string())
    } else if let Pat::Type(pt) = pat {
        pat_ident(&pt.pat)
    } else {
        None
    }
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::ExternCrate(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::ForeignMod(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::TraitAlias(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        Item::Verbatim(_) | _ => &[],
    }
}

#[derive(Default)]
struct FileAudit {
    prod_unsafe_count: usize,
    errors: Vec<String>,
}

struct AstAuditor<'a> {
    rel: &'a str,
    is_py: bool,
    in_test: bool,
    lock_depth: usize,
    raw_ptrs: Vec<BTreeSet<String>>,
    out: FileAudit,
}

impl AstAuditor<'_> {
    fn err(&mut self, msg: impl Into<String>) {
        let rel = self.rel;
        self.out.errors.push(format!("{rel}: {}", msg.into()));
    }

    fn audit_meta(&mut self, meta: &Meta) {
        let full = path_str(meta.path());
        if full.strip_prefix("rust::").unwrap_or(&full) == "rustfmt::skip" {
            self.err("forbidden `#[rustfmt::skip]` (format cleanly with rustfmt.toml)");
            return;
        }
        let (Some(last), Meta::List(list)) = (last_id(meta.path()), meta) else {
            return;
        };
        if last == "allow" || last == "expect" {
            for lint in lint_names(list) {
                let norm = lint.strip_prefix("rust::").unwrap_or(&lint);
                let bad_m = norm == "clippy::disallowed_methods"
                    && !DISALLOWED_METHODS_ALLOWLIST.contains(&self.rel);
                if ALWAYS_BANNED_ALLOWS.contains(&norm) || bad_m {
                    self.err(format!("forbidden `#[{last}({lint})]`"));
                }
            }
        } else if last == "cfg_attr" {
            let tts: Vec<TokenTree> = list.tokens.clone().into_iter().collect();
            let is_comma = |t: &TokenTree| matches!(t, TokenTree::Punct(p) if p.as_char() == ',');
            for c in tts.split(is_comma).skip(1) {
                if let Ok(m) = syn::parse2::<Meta>(c.iter().cloned().collect()) {
                    self.audit_meta(&m);
                }
            }
        }
    }

    fn check_fn(&mut self, attrs: &[Attribute], sig: &Signature, block: Option<&Block>) -> bool {
        let prev = self.in_test;
        self.in_test |= has_cfg_test(attrs);
        let is_u = matches!(sig.safety, Safety::Unsafe(_));
        self.out.prod_unsafe_count += usize::from(!self.in_test && is_u);
        if let Some(blk) = block
            && self.is_py
            && !self.in_test
            && sig.abi.as_ref().is_some_and(|a| {
                a.name
                    .as_ref()
                    .is_none_or(|l| matches!(l.value().as_str(), "C" | "C-unwind"))
            })
        {
            let ok = |p: &SynPath| {
                last_id(p).is_some_and(|id| id == "ffi_guard" || id == "ffi_guard_no_err")
            };
            let guarded = match blk.stmts.as_slice() {
                [Stmt::Macro(m)] => ok(&m.mac.path),
                [Stmt::Expr(Expr::Macro(m), _)] => ok(&m.mac.path),
                _ => false,
            };
            if !guarded {
                let id = &sig.ident;
                self.err(format!("extern \"C\" fn `{id}` missing `ffi_guard!`"));
            }
        }
        let params = sig.inputs.iter().filter_map(|a| match a {
            FnArg::Typed(pt) if matches!(*pt.ty, Type::Ptr(_)) => pat_ident(&pt.pat),
            FnArg::Typed(_) | FnArg::Receiver(_) => None,
        });
        self.raw_ptrs.push(params.collect());
        prev
    }

    fn walk_lock(&mut self, attrs: &[Attribute], head: &Expr, args: &Punctuated<Expr, Token![,]>) {
        attrs.iter().for_each(|a| self.visit_attribute(a));
        self.visit_expr(head);
        self.lock_depth += 1;
        args.iter().for_each(|a| self.visit_expr(a));
        self.lock_depth -= 1;
    }

    fn check_py_expr(&mut self, expr: &Expr) -> bool {
        if let Expr::Call(c) = expr
            && let Expr::Path(ep) = &*c.func
        {
            let p = path_str(&ep.path);
            if p.contains("OnceLock") || p.contains("LazyLock") {
                self.walk_lock(&c.attrs, &c.func, &c.args);
                return true;
            }
        } else if let Expr::MethodCall(mc) = expr {
            let m = mc.method.to_string();
            let bad = matches!(m.as_str(), "addr" | "expose_provenance" | "expose_addr");
            if self.lock_depth > 0 && bad {
                self.err(format!("forbidden `.{m}()` in static/OnceLock/LazyLock"));
            }
            if matches!(m.as_str(), "get_or_init" | "get_or_try_init" | "set") {
                self.walk_lock(&mc.attrs, &mc.receiver, &mc.args);
                return true;
            }
        } else if let Expr::Cast(cast) = expr
            && self.lock_depth > 0
            && let Type::Path(tp) = &*cast.ty
            && last_id(&tp.path).is_some_and(|id| INT_TYS.contains(&id.to_string().as_str()))
            && is_raw_ptr_expr(&cast.expr, &self.raw_ptrs)
        {
            self.err("forbidden raw pointer-to-integer cast in static/OnceLock/LazyLock");
        }
        false
    }
}

impl<'ast> Visit<'ast> for AstAuditor<'_> {
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        self.audit_meta(&attr.meta);
        if !self.in_test
            && !TARGET_ARCH_CFG_ALLOWLIST.contains(&self.rel)
            && let Some(id) = last_id(attr.path())
            && (id == "cfg" || id == "cfg_attr")
            && let Meta::List(l) = &attr.meta
            && has_ident(l.tokens.clone(), "target_arch")
        {
            self.err(format!("forbidden `#[{id}(...target_arch...)]`"));
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        if last_id(&mac.path).is_some_and(|id| id == "cfg")
            && has_ident(mac.tokens.clone(), "target_arch")
        {
            self.err("forbidden `cfg!(...target_arch...)`");
        }
        visit::visit_macro(self, mac);
    }

    fn visit_item(&mut self, item: &'ast Item) {
        let prev = self.in_test;
        self.in_test |= has_cfg_test(item_attrs(item));
        if let Item::Static(i) = item {
            if matches!(i.mutability, StaticMutability::Mut(_)) {
                self.err(format!("forbidden `static mut {}`", i.ident));
            }
            i.attrs.iter().for_each(|a| self.visit_attribute(a));
            self.visit_type(&i.ty);
            let track = usize::from(self.is_py && !self.in_test);
            self.lock_depth += track;
            self.visit_expr(&i.expr);
            self.lock_depth -= track;
        } else if let Item::Fn(i) = item {
            let id = &i.sig.ident;
            let is_pm = i.attrs.iter().any(|a| {
                last_id(a.path())
                    .is_some_and(|s| PROC_MACRO_ATTRS.contains(&s.to_string().as_str()))
            });
            if self.rel.starts_with("crates/v16-macros/src/")
                && is_pm
                && id.to_string().starts_with("v16_")
            {
                self.err(format!("forbidden `v16_` prefix on proc-macro `{id}`"));
            }
            let p = self.check_fn(&i.attrs, &i.sig, Some(&i.block));
            visit::visit_item_fn(self, i);
            self.raw_ptrs.pop();
            self.in_test = p;
        } else {
            if !self.in_test {
                if let Item::ForeignMod(i) = item {
                    self.out.prod_unsafe_count += usize::from(i.unsafety.is_some());
                    if !FOREIGN_MOD_ALLOWLIST.contains(&self.rel) {
                        self.err("forbidden `extern { ... }` block outside allowlist");
                    }
                } else if let Item::Impl(i) = item {
                    self.out.prod_unsafe_count += usize::from(i.unsafety.is_some());
                } else if let Item::Trait(i) = item {
                    self.out.prod_unsafe_count += usize::from(i.unsafety.is_some());
                } else if let Item::Enum(i) = item
                    && i.ident == "PrimOp"
                {
                    self.err("forbidden manual `enum PrimOp` (use `define_ops!`)");
                }
            }
            if let Item::Macro(i) = item
                && last_id(&i.mac.path).is_some_and(|id| id == "macro_rules")
                && let Some(id) = &i.ident
                && id.to_string().starts_with("v16_")
            {
                self.err(format!("forbidden `v16_` prefix on `macro_rules! {id}`"));
            }
            visit::visit_item(self, item);
        }
        self.in_test = prev;
    }

    fn visit_impl_item_fn(&mut self, i: &'ast ImplItemFn) {
        let p = self.check_fn(&i.attrs, &i.sig, Some(&i.block));
        visit::visit_impl_item_fn(self, i);
        self.raw_ptrs.pop();
        self.in_test = p;
    }

    fn visit_trait_item_fn(&mut self, i: &'ast TraitItemFn) {
        let p = self.check_fn(&i.attrs, &i.sig, i.default.as_ref());
        visit::visit_trait_item_fn(self, i);
        self.raw_ptrs.pop();
        self.in_test = p;
    }

    fn visit_local(&mut self, local: &'ast Local) {
        if let Some(name) = pat_ident(&local.pat) {
            let typed = matches!(&local.pat, Pat::Type(pt) if matches!(*pt.ty, Type::Ptr(_)));
            let init = local
                .init
                .as_ref()
                .is_some_and(|i| is_raw_ptr_expr(&i.expr, &self.raw_ptrs));
            if (typed || init)
                && let Some(scope) = self.raw_ptrs.last_mut()
            {
                scope.insert(name);
            }
        }
        visit::visit_local(self, local);
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        self.out.prod_unsafe_count += usize::from(!self.in_test && matches!(expr, Expr::Unsafe(_)));
        if self.is_py && !self.in_test && self.check_py_expr(expr) {
            return;
        }
        visit::visit_expr(self, expr);
    }
}

fn has_safety_comment_above(
    lines: &[&str],
    unsafe_line: usize,
    unsafe_col: usize,
    allow_doc_safety: bool,
) -> bool {
    let prefix = lines[unsafe_line][..unsafe_col].trim_start();
    if prefix.starts_with("#[") {
        return false;
    }
    let mut in_comment = false;
    for j in (0..unsafe_line).rev() {
        let t = lines[j].trim();
        if t.starts_with("//") {
            let lower = t.to_ascii_lowercase();
            if lower.contains("safety:")
                || (allow_doc_safety && t.starts_with("///") && lower.contains("# safety"))
            {
                return true;
            }
            in_comment = true;
            continue;
        }
        if in_comment || t.is_empty() || t.starts_with('#') {
            return false;
        }
        if t.ends_with([';', '{', '}', ']']) {
            return false;
        }
    }
    false
}

/// Cross-platform safety-comment check over ALL production `unsafe { ... }` blocks, `unsafe impl`,
/// `unsafe fn`, and `unsafe trait` items (including `#[cfg(macos/aarch64)]`), skipping `#[cfg(test)]`.
fn audit_unsafe_safety_comments(rel: &str, src: &str) -> Vec<String> {
    let lines: Vec<&str> = src.lines().collect();
    let b = src.as_bytes();
    let mut errs = Vec::new();
    let (mut i, mut line, mut line_start) = (0usize, 0usize, 0usize);
    let (mut brace_depth, mut pending_cfg_test, mut skip_test_depth) =
        (0usize, false, None::<usize>);

    let advance = |to: usize, idx: &mut usize, ln: &mut usize, ls: &mut usize| {
        while *idx < to {
            if b[*idx] == b'\n' {
                *ln += 1;
                *ls = *idx + 1;
            }
            *idx += 1;
        }
    };
    let skip_ws_and_comments = |mut k: usize| -> usize {
        while k < b.len() {
            if b[k].is_ascii_whitespace() {
                k += 1;
            } else if b[k..].starts_with(b"//") {
                k += b[k..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .unwrap_or(b.len() - k);
            } else if b[k..].starts_with(b"/*") {
                k += 2;
                let mut d = 1usize;
                while k < b.len() && d > 0 {
                    if b[k..].starts_with(b"/*") {
                        d += 1;
                        k += 2;
                    } else if b[k..].starts_with(b"*/") {
                        d -= 1;
                        k += 2;
                    } else {
                        k += 1;
                    }
                }
            } else {
                break;
            }
        }
        k
    };
    let skip_string = |mut k: usize| -> usize {
        let q = b[k];
        k += 1;
        while k < b.len() && b[k] != q {
            k += if b[k] == b'\\' { 2 } else { 1 };
        }
        (k + 1).min(b.len())
    };
    let try_skip_raw_string = |k: usize| -> Option<usize> {
        let mut p = k;
        if b.get(p) == Some(&b'b') || b.get(p) == Some(&b'c') {
            p += 1;
        }
        if b.get(p) != Some(&b'r') {
            return None;
        }
        p += 1;
        let hashes = b[p..].iter().take_while(|&&c| c == b'#').count();
        p += hashes;
        if b.get(p) != Some(&b'"') {
            return None;
        }
        p += 1;
        while p < b.len() {
            if b[p] == b'"'
                && b[p + 1..]
                    .iter()
                    .take(hashes)
                    .filter(|&&c| c == b'#')
                    .count()
                    == hashes
            {
                return Some(p + 1 + hashes);
            }
            p += 1;
        }
        Some(b.len())
    };

    while i < b.len() {
        let next = skip_ws_and_comments(i);
        if next > i {
            advance(next, &mut i, &mut line, &mut line_start);
            continue;
        }
        if let Some(end) = try_skip_raw_string(i) {
            advance(end, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b'"' || ((b[i] == b'b' || b[i] == b'c') && b.get(i + 1) == Some(&b'"')) {
            let start = if b[i] == b'"' { i } else { i + 1 };
            let end = skip_string(start);
            advance(end, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b'\'' {
            // Distinguish char literal ('x', '\n', '\x20') from lifetime ('a, 'static).
            if b.get(i + 1) == Some(&b'\\') {
                let end = skip_string(i);
                advance(end, &mut i, &mut line, &mut line_start);
                continue;
            }
            if b.get(i + 2) == Some(&b'\'') {
                advance(i + 3, &mut i, &mut line, &mut line_start);
                continue;
            }
            advance(i + 1, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b'#' && b.get(i + 1) == Some(&b'[') {
            let start = i + 2;
            let (mut k, mut depth) = (start, 1usize);
            while k < b.len() && depth > 0 {
                let s = skip_ws_and_comments(k);
                if s > k {
                    k = s;
                    continue;
                }
                if let Some(end) = try_skip_raw_string(k) {
                    k = end;
                    continue;
                }
                if b[k] == b'"' {
                    k = skip_string(k);
                    continue;
                }
                if b[k] == b'[' {
                    depth += 1;
                } else if b[k] == b']' {
                    depth -= 1;
                }
                k += 1;
            }
            if skip_test_depth.is_none()
                && k > start
                && let Ok(meta) = syn::parse_str::<Meta>(&src[start..k - 1])
                && meta.path().is_ident("cfg")
                && meta_is_cfg_test(&meta)
            {
                pending_cfg_test = true;
            }
            advance(k, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b'{' {
            if pending_cfg_test && skip_test_depth.is_none() {
                skip_test_depth = Some(brace_depth);
                pending_cfg_test = false;
            }
            brace_depth += 1;
            advance(i + 1, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            if skip_test_depth == Some(brace_depth) {
                skip_test_depth = None;
            }
            advance(i + 1, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i] == b';' {
            pending_cfg_test = false;
            advance(i + 1, &mut i, &mut line, &mut line_start);
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            let col = i - line_start;
            let mut k = i + 1;
            while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                k += 1;
            }
            if &src[start..k] == "unsafe" && skip_test_depth.is_none() && !pending_cfg_test {
                let after = skip_ws_and_comments(k);
                let mut kind_and_doc: Option<(&str, bool)> = None;
                if b.get(after) == Some(&b'{') {
                    kind_and_doc = Some(("`unsafe` block", false));
                } else if b
                    .get(after)
                    .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
                {
                    let mut e = after + 1;
                    while e < b.len() && (b[e].is_ascii_alphanumeric() || b[e] == b'_') {
                        e += 1;
                    }
                    match &src[after..e] {
                        "impl" => kind_and_doc = Some(("`unsafe impl`", false)),
                        "fn" => kind_and_doc = Some(("`unsafe fn`", true)),
                        "trait" => kind_and_doc = Some(("`unsafe trait`", true)),
                        "extern" => {
                            let mut p = skip_ws_and_comments(e);
                            if b.get(p) == Some(&b'"') {
                                p = skip_ws_and_comments(skip_string(p));
                            }
                            if src[p..].starts_with("fn")
                                && !b
                                    .get(p + 2)
                                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                            {
                                kind_and_doc = Some(("`unsafe extern fn`", true));
                            }
                        }
                        _ => {}
                    }
                }
                if let Some((kind, allow_doc)) = kind_and_doc
                    && !has_safety_comment_above(&lines, line, col, allow_doc)
                {
                    errs.push(format!(
                        "{rel}:{}: undocumented {kind} missing adjacent safety comment",
                        line + 1
                    ));
                }
            }
            advance(k, &mut i, &mut line, &mut line_start);
            continue;
        }
        advance(i + 1, &mut i, &mut line, &mut line_start);
    }
    errs
}

fn audit_rust_source(rel: &str, src: &str) -> FileAudit {
    let file = syn::parse_file(src).unwrap_or_else(|e| panic!("syn parse {rel}: {e}"));
    let mut auditor = AstAuditor {
        rel,
        is_py: rel.starts_with("crates/v16-py/src/"),
        in_test: false,
        lock_depth: 0,
        raw_ptrs: vec![BTreeSet::new()],
        out: FileAudit::default(),
    };
    let has_forbid = file.attrs.iter().any(|a| {
        matches!(a.style, AttrStyle::Inner(_))
            && last_id(a.path()).is_some_and(|id| id == "forbid")
            && matches!(&a.meta, Meta::List(l) if lint_names(l)
                .iter()
                .any(|n| n.strip_prefix("rust::").unwrap_or(n) == "unsafe_code"))
    });
    if FORBID_UNSAFE_FILES.contains(&rel) && !has_forbid {
        auditor.err("missing required `#![forbid(unsafe_code)]`");
    }
    auditor.visit_file(&file);
    auditor.out
}

fn ratchet_u64(json: &str, key: &str) -> usize {
    let val = JsonParser::parse_strict(json).expect("parse bench/ratchet.json");
    let JsonVal::Object(entries) = val else {
        panic!("bad bench/ratchet.json root");
    };
    let v = entries
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("missing `{key}` in bench/ratchet.json"));
    json_exact_usize(v, key).expect("ratchet integer")
}

fn toml_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let is_id = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
    for (i, _) in line.match_indices('=') {
        if line[..i].trim_end().rsplit(|c| !is_id(c)).next() == Some(key) {
            let v = line[i + 1..].trim_start();
            let q = v.chars().next().filter(|&c| c == '"' || c == '\'')?;
            return v[1..].split_once(q).map(|(s, _)| s);
        }
    }
    None
}

fn audit_cargo_toml(crate_name: Option<&str>, rel: &str, toml_src: &str) -> Vec<String> {
    let (mut deps, mut errors, mut in_dep) = (BTreeSet::new(), Vec::new(), None::<bool>);
    let dep_kw = |s: &&str| {
        matches!(
            *s,
            "dependencies" | "dev-dependencies" | "build-dependencies"
        )
    };
    for (idx, raw) in toml_src.lines().enumerate() {
        let (b, mut q, mut i) = (raw.as_bytes(), 0u8, 0);
        while i < b.len() && !(q == 0 && b[i] == b'#') {
            if q == b'"' && b[i] == b'\\' {
                i += 2;
                continue;
            }
            q = match b[i] {
                c @ (b'"' | b'\'') if q == 0 => c,
                c if c == q => 0,
                _ => q,
            };
            i += 1;
        }
        let line = raw[..i].trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && !line.starts_with("[[") {
            let segs: Vec<&str> = line[1..line.len() - 1].split('.').map(str::trim).collect();
            in_dep = segs.iter().position(dep_kw).map(|p| {
                if let Some(d) = segs.get(p + 1) {
                    deps.insert(d.trim_matches(['"', '\'']).to_owned());
                }
                p + 1 == segs.len()
            });
            continue;
        }
        if toml_kv(line, "panic") == Some("abort") {
            errors.push(format!("{rel}:{}: forbidden `panic = \"abort\"`", idx + 1));
        }
        if in_dep == Some(true)
            && let Some((lhs, _)) = line.split_once('=')
        {
            let k = lhs.split('.').next().unwrap_or(lhs).trim();
            deps.insert(k.trim_matches(['"', '\'']).to_owned());
        }
        if in_dep.is_some()
            && let Some(pkg) = toml_kv(line, "package")
        {
            deps.insert(pkg.to_owned());
        }
    }
    if let Some(k) = crate_name {
        let py_dep = |d: &&String| d.starts_with("pyo3") || *d == "cc" || *d == "v16-py";
        if PURE_PYFREE_CRATES.contains(&k) {
            for d in deps.iter().filter(py_dep) {
                errors.push(format!("{rel}: `{k}` must not depend on `{d}`"));
            }
        }
        if k != "v16-codepool" && deps.contains("libc") {
            errors.push(format!("{rel}: `libc` confined to `v16-codepool` (`{k}`)"));
        }
    }
    errors
}

fn audit_py(src: &str) -> FileAudit {
    audit_rust_source("crates/v16-py/src/dispatch.rs", src)
}

fn assert_hit(audit: &FileAudit, needle: &str) {
    let ok = audit.errors.iter().any(|e| e.contains(needle));
    assert!(ok, "missing {needle:?} in {:?}", audit.errors);
}

fn assert_clean(audit: &FileAudit) {
    assert!(audit.errors.is_empty(), "errors: {:?}", audit.errors);
}

fn split_ident_tokens(ident: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = ident.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
        let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
        let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
        let prev_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
        if !cur.is_empty()
            && c.is_ascii_uppercase()
            && (prev_lower || prev_digit || (prev_upper && next_lower))
        {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(c.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_format_width_cross_product(variant: &str) -> bool {
    let toks = split_ident_tokens(variant);
    let low = variant.to_ascii_lowercase().replace('_', "");
    let has_container = toks
        .iter()
        .any(|t| CONTAINER_FORMAT_TOKENS.contains(&t.as_str()))
        || low.contains("memview")
        || low.contains("memoryview")
        || low.contains("bytearray");
    let has_scalar = toks
        .iter()
        .any(|t| SCALAR_WIDTH_TOKENS.contains(&t.as_str()));
    has_container && has_scalar
}

fn is_op_type_cross_product(ident: &str) -> bool {
    let toks = split_ident_tokens(ident);
    let has_verb = toks.iter().any(|t| OP_VERB_TOKENS.contains(&t.as_str()));
    let has_width = toks.iter().any(|t| {
        matches!(
            t.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f16" | "f32" | "f64"
        )
    });
    has_verb && has_width
}

fn collect_type_paths(ty: &Type, out: &mut Vec<Vec<String>>) {
    match ty {
        Type::Path(tp) => {
            let segs: Vec<String> = tp
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect();
            if !segs.is_empty() {
                out.push(segs);
            }
            if let Some(seg) = tp.path.segments.last()
                && let syn::PathArguments::AngleBracketed(ab) = &seg.arguments
            {
                for arg in &ab.args {
                    if let syn::GenericArgument::Type(inner) = arg {
                        collect_type_paths(inner, out);
                    }
                }
            }
        }
        Type::Array(a) => collect_type_paths(&a.elem, out),
        Type::Slice(s) => collect_type_paths(&s.elem, out),
        Type::Tuple(t) => {
            for elem in &t.elems {
                collect_type_paths(elem, out);
            }
        }
        Type::Reference(r) => collect_type_paths(&r.elem, out),
        Type::FnPtr(_)
        | Type::Group(_)
        | Type::ImplTrait(_)
        | Type::Infer(_)
        | Type::Macro(_)
        | Type::Never(_)
        | Type::Paren(_)
        | Type::Ptr(_)
        | Type::TraitObject(_)
        | Type::Verbatim(_)
        | _ => {}
    }
}

fn extract_define_ops_names(ts: TokenStream) -> Vec<String> {
    let mut out = Vec::new();
    let mut at_head = true;
    for tt in ts {
        match tt {
            TokenTree::Punct(p) if p.as_char() == ';' => at_head = true,
            TokenTree::Ident(id) if at_head => {
                out.push(id.to_string());
                at_head = false;
            }
            TokenTree::Ident(_)
            | TokenTree::Group(_)
            | TokenTree::Punct(_)
            | TokenTree::Literal(_) => {
                at_head = false;
            }
        }
    }
    out
}

fn crate_key_for_rel(rel: &str) -> &str {
    let mut it = rel.split('/');
    match (it.next(), it.next()) {
        (Some("crates"), Some(k)) => k,
        _ => rel,
    }
}

fn file_mod_path_for_rel(rel: &str) -> Vec<String> {
    let inner = rel.split_once("/src/").map(|(_, rest)| rest).unwrap_or(rel);
    let stripped = inner.strip_suffix(".rs").unwrap_or(inner);
    let mut segs: Vec<String> = stripped
        .split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if segs
        .last()
        .is_some_and(|s| matches!(s.as_str(), "lib" | "main" | "mod"))
    {
        segs.pop();
    }
    segs
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct QualKey {
    rel: String,
    mod_path: Vec<String>,
    name: String,
}

impl QualKey {
    fn crate_key(&self) -> &str {
        crate_key_for_rel(&self.rel)
    }

    fn display(&self) -> String {
        if self.mod_path.is_empty() {
            format!("{}: {}", self.rel, self.name)
        } else {
            format!("{}: {}::{}", self.rel, self.mod_path.join("::"), self.name)
        }
    }
}

fn audit_orthogonal_enum(key: &QualKey, en: &syn::ItemEnum, errors: &mut Vec<String>) {
    let loc = key.display();
    let n = en.variants.len();
    if n > MAX_ORTHOGONAL_TAG_VARIANTS {
        errors.push(format!(
            "[basis-cap] {loc}: `enum` has {n} variants > {MAX_ORTHOGONAL_TAG_VARIANTS}"
        ));
    }
    for v in &en.variants {
        let vid = v.ident.to_string();
        if is_format_width_cross_product(&vid) || is_op_type_cross_product(&vid) {
            errors.push(format!(
                "[cross-product] {loc}::{vid} encodes a Format×Width or Op×Type cross-product"
            ));
        }
    }
}

fn collect_ortho_items(
    rel: &str,
    mod_path: &mut Vec<String>,
    items: &[Item],
    enums: &mut BTreeMap<QualKey, syn::ItemEnum>,
    aliases: &mut BTreeMap<QualKey, Type>,
    sig_structs: &mut Vec<(QualKey, syn::ItemStruct)>,
    prim_ops: &mut Vec<(String, String)>,
) {
    for item in items {
        if has_cfg_test(item_attrs(item)) {
            continue;
        }
        match item {
            Item::Mod(m) => {
                if let Some((_, inner)) = &m.content {
                    mod_path.push(m.ident.to_string());
                    collect_ortho_items(
                        rel,
                        mod_path,
                        inner,
                        enums,
                        aliases,
                        sig_structs,
                        prim_ops,
                    );
                    mod_path.pop();
                }
            }
            Item::Enum(en) => {
                let key = QualKey {
                    rel: rel.to_owned(),
                    mod_path: mod_path.clone(),
                    name: en.ident.to_string(),
                };
                enums.insert(key, en.clone());
            }
            Item::Type(ty_item) => {
                let key = QualKey {
                    rel: rel.to_owned(),
                    mod_path: mod_path.clone(),
                    name: ty_item.ident.to_string(),
                };
                aliases.insert(key, (*ty_item.ty).clone());
            }
            Item::Struct(st) if st.ident == "SigKey" => {
                let key = QualKey {
                    rel: rel.to_owned(),
                    mod_path: mod_path.clone(),
                    name: st.ident.to_string(),
                };
                sig_structs.push((key, st.clone()));
            }
            Item::Macro(mac) if last_id(&mac.mac.path).is_some_and(|id| id == "define_ops") => {
                for op_name in extract_define_ops_names(mac.mac.tokens.clone()) {
                    prim_ops.push((rel.to_owned(), op_name));
                }
            }
            Item::Const(_)
            | Item::ExternCrate(_)
            | Item::Fn(_)
            | Item::ForeignMod(_)
            | Item::Impl(_)
            | Item::Macro(_)
            | Item::Static(_)
            | Item::Struct(_)
            | Item::Trait(_)
            | Item::TraitAlias(_)
            | Item::Union(_)
            | Item::Use(_)
            | Item::Verbatim(_)
            | _ => {}
        }
    }
}

fn resolve_qual_key(
    origin: &QualKey,
    segs: &[String],
    enums: &BTreeMap<QualKey, syn::ItemEnum>,
    aliases: &BTreeMap<QualKey, Type>,
) -> Option<QualKey> {
    let has_key = |k: &QualKey| enums.contains_key(k) || aliases.contains_key(k);
    if segs.is_empty() {
        return None;
    }
    let name = segs.last()?.clone();
    let prefix = &segs[..segs.len() - 1];
    if let Some(first) = prefix.first()
        && matches!(first.as_str(), "self" | "super" | "crate")
    {
        let mut mp = if first == "crate" {
            Vec::new()
        } else {
            origin.mod_path.clone()
        };
        for s in prefix {
            match s.as_str() {
                "self" | "crate" => {}
                "super" => {
                    mp.pop();
                }
                seg => mp.push(seg.to_owned()),
            }
        }
        let cand = QualKey {
            rel: origin.rel.clone(),
            mod_path: mp.clone(),
            name: name.clone(),
        };
        if has_key(&cand) {
            return Some(cand);
        }
        let ckey = origin.crate_key();
        let exact: Vec<&QualKey> = enums
            .keys()
            .chain(aliases.keys())
            .filter(|k| k.crate_key() == ckey && k.name == name && k.mod_path == mp)
            .collect();
        if exact.len() == 1 {
            return Some(exact[0].clone());
        }
        return None;
    }
    // 1. Same file + same/ancestor module + explicit prefix.
    for depth in (0..=origin.mod_path.len()).rev() {
        let mut mp = origin.mod_path[..depth].to_vec();
        mp.extend(prefix.iter().cloned());
        let cand = QualKey {
            rel: origin.rel.clone(),
            mod_path: mp,
            name: name.clone(),
        };
        if has_key(&cand) {
            return Some(cand);
        }
    }
    // 2. Fallback strictly within the same crate (never overwrite across files or crates).
    let ckey = origin.crate_key();
    let matches: Vec<&QualKey> = enums
        .keys()
        .chain(aliases.keys())
        .filter(|k| k.crate_key() == ckey && k.name == name && k.mod_path.ends_with(prefix))
        .collect();
    (matches.len() == 1).then(|| matches[0].clone())
}

fn audit_orthogonality_types(files: &[(&str, &str)]) -> (bool, bool, Vec<String>) {
    let mut enums: BTreeMap<QualKey, syn::ItemEnum> = BTreeMap::new();
    let mut aliases: BTreeMap<QualKey, Type> = BTreeMap::new();
    let mut sig_structs: Vec<(QualKey, syn::ItemStruct)> = Vec::new();
    let mut prim_ops: Vec<(String, String)> = Vec::new();

    for &(rel, src) in files {
        let file = syn::parse_file(src).unwrap_or_else(|e| panic!("syn parse {rel}: {e}"));
        let mut mod_path = file_mod_path_for_rel(rel);
        collect_ortho_items(
            rel,
            &mut mod_path,
            &file.items,
            &mut enums,
            &mut aliases,
            &mut sig_structs,
            &mut prim_ops,
        );
    }

    let mut errors = Vec::new();
    let mut checked_enums = BTreeSet::new();
    let mut seen_val_type = false;
    let mut seen_sig_key = false;

    for (key, en) in &enums {
        if matches!(key.name.as_str(), "ValType" | "ValRep" | "SigKey") {
            if key.name == "ValType" {
                seen_val_type = true;
            }
            if key.name == "SigKey" {
                seen_sig_key = true;
            }
            if checked_enums.insert(key.clone()) {
                audit_orthogonal_enum(key, en, &mut errors);
            }
        }
    }

    for (key, st) in &sig_structs {
        seen_sig_key = true;
        let mut work: Vec<(QualKey, Vec<String>)> = Vec::new();
        for f in &st.fields {
            if let Some(fid) = &f.ident
                && is_format_width_cross_product(&fid.to_string())
            {
                errors.push(format!(
                    "[cross-product] {}: field `{fid}` encodes a Format×Width cross-product",
                    key.display()
                ));
            }
            let mut paths = Vec::new();
            collect_type_paths(&f.ty, &mut paths);
            for p in paths {
                work.push((key.clone(), p));
            }
        }
        let mut visited_aliases = BTreeSet::new();
        while let Some((origin, segs)) = work.pop() {
            if let Some(target) = resolve_qual_key(&origin, &segs, &enums, &aliases) {
                if let Some(en) = enums.get(&target) {
                    if checked_enums.insert(target.clone()) {
                        audit_orthogonal_enum(&target, en, &mut errors);
                    }
                } else if let Some(ty) = aliases.get(&target)
                    && visited_aliases.insert(target.clone())
                {
                    let mut next_paths = Vec::new();
                    collect_type_paths(ty, &mut next_paths);
                    for np in next_paths {
                        work.push((target.clone(), np));
                    }
                }
            }
        }
    }

    for (rel, op_name) in prim_ops {
        if is_format_width_cross_product(&op_name) || is_op_type_cross_product(&op_name) {
            errors.push(format!(
                "[cross-product] {rel}: `define_ops!` op `{op_name}` encodes a Format×Width or Op×Type cross-product"
            ));
        }
    }

    (seen_val_type, seen_sig_key, errors)
}

const INERT_MOD_ATTRS: &[&str] = &["allow", "expect", "warn", "deny", "forbid", "doc"];
const MAX_RUST_TEST_NAME: usize = 40;

fn is_stdlib_rs(rel: &str) -> bool {
    let Some(rest) = rel.strip_prefix("crates/") else {
        return false;
    };
    let Some((_, tail)) = rest.split_once("/src/") else {
        return false;
    };
    tail.ends_with(".rs") && (tail.starts_with("stdlib/") || tail.starts_with("stdlib_"))
}

fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let nxt = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'/' && nxt == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && nxt == b'*' {
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if bytes[i] == quote {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&src[start..i]);
            continue;
        }
        let ch = src[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_strict_cfg_test_attr(attr: &Attribute) -> bool {
    if !matches!(attr.style, AttrStyle::Outer) {
        return false;
    }
    let Meta::List(list) = &attr.meta else {
        return false;
    };
    if list.path.leading_colon.is_some() || list.path.segments.len() != 1 {
        return false;
    }
    let seg = list.path.segments[0].ident.to_string();
    seg == "cfg"
        && list
            .tokens
            .to_string()
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            == "test"
}

fn is_inert_mod_attr(attr: &Attribute) -> bool {
    let path = attr.meta.path();
    if path.leading_colon.is_some() || path.segments.len() != 1 {
        return false;
    }
    let seg = path.segments[0].ident.to_string();
    if seg.starts_with("r#") {
        return false;
    }
    match attr.style {
        AttrStyle::Outer | AttrStyle::Inner(_) => INERT_MOD_ATTRS.contains(&seg.as_str()),
    }
}

fn is_excluded_cfg_test_mod(item: &Item) -> bool {
    let Item::Mod(m) = item else {
        return false;
    };
    m.content.is_some()
        && m.attrs.iter().any(is_strict_cfg_test_attr)
        && m.attrs
            .iter()
            .all(|a| is_strict_cfg_test_attr(a) || is_inert_mod_attr(a))
}

fn record_span_lines(span: proc_macro2::Span, src_lines: &[&str], out: &mut BTreeSet<usize>) {
    let start = span.start().line.max(1);
    let end = span.end().line.min(src_lines.len());
    for ln in start..=end {
        if !src_lines[ln - 1].trim().is_empty() {
            out.insert(ln);
        }
    }
}

fn is_doc_sugar_start(span: proc_macro2::Span, src_lines: &[&str]) -> bool {
    let st = span.start();
    let Some(line) = st.line.checked_sub(1).and_then(|i| src_lines.get(i)) else {
        return false;
    };
    let Some((byte_off, _)) = line.char_indices().nth(st.column) else {
        return false;
    };
    let rest = &line[byte_off..];
    rest.starts_with("///")
        || rest.starts_with("//!")
        || rest.starts_with("/**")
        || rest.starts_with("/*!")
}

fn collect_token_lines(ts: TokenStream, src_lines: &[&str], out: &mut BTreeSet<usize>) {
    for tt in ts {
        match tt {
            TokenTree::Group(g) => {
                if is_doc_sugar_start(g.span_open(), src_lines) {
                    continue;
                }
                record_span_lines(g.span_open(), src_lines, out);
                collect_token_lines(g.stream(), src_lines, out);
                record_span_lines(g.span_close(), src_lines, out);
            }
            TokenTree::Ident(id) => {
                if !is_doc_sugar_start(id.span(), src_lines) {
                    record_span_lines(id.span(), src_lines, out);
                }
            }
            TokenTree::Punct(p) => {
                if !is_doc_sugar_start(p.span(), src_lines) {
                    record_span_lines(p.span(), src_lines, out);
                }
            }
            TokenTree::Literal(lit) => {
                if !is_doc_sugar_start(lit.span(), src_lines) {
                    record_span_lines(lit.span(), src_lines, out);
                }
            }
        }
    }
}

/// Exact `syn`/`proc-macro2` production SLOC counter: returns `(code_all, code_prod, excluded)`.
fn count_rust_prod_sloc(src: &str, rel: &str) -> Result<(usize, usize, usize), String> {
    let file = syn::parse_file(src).map_err(|e| format!("anti-magic[sloc-parse] {rel}: {e}"))?;
    let raw_ts: TokenStream = src
        .parse()
        .map_err(|e| format!("anti-magic[sloc-parse] {rel}: {e}"))?;
    let src_lines: Vec<&str> = src.lines().collect();
    // `is_doc_sugar_start` skips `///`/`//!` doc-comment sugar while keeping literal contents intact.
    let mut all_code = BTreeSet::new();
    collect_token_lines(raw_ts, &src_lines, &mut all_code);
    let mut prod_lines = BTreeSet::new();
    let mut test_lines = BTreeSet::new();
    for attr in &file.attrs {
        collect_token_lines(attr.to_token_stream(), &src_lines, &mut prod_lines);
    }
    for item in &file.items {
        let target = if is_excluded_cfg_test_mod(item) {
            &mut test_lines
        } else {
            &mut prod_lines
        };
        collect_token_lines(item.to_token_stream(), &src_lines, target);
    }
    let code_prod = prod_lines.intersection(&all_code).count();
    let code_all = all_code.len();
    Ok((code_all, code_prod, code_all - code_prod))
}

fn norm_ident_str(raw: &str) -> &str {
    raw.strip_prefix("r#").unwrap_or(raw)
}

fn meta_is_test_attr(meta: &Meta) -> bool {
    let Some(last) = last_id(meta.path()) else {
        return false;
    };
    let seg = last.to_string();
    let name = norm_ident_str(&seg);
    if name == "test" {
        return true;
    }
    if name == "cfg_attr"
        && let Meta::List(list) = meta
        && let Ok(args) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
    {
        return args.iter().skip(1).any(meta_is_test_attr);
    }
    false
}

fn has_banned_test_name_pattern(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if let Some(pos) = lower.find("_and_")
        && lower[pos + 5..].contains("_and_")
    {
        return true;
    }
    if lower.starts_with("adversarial_catches_") || lower.starts_with("test_adversarial_catches_") {
        return true;
    }
    let check_tag = |prefix: &str, needle: &str| {
        let mut rest = lower.as_str();
        while let Some(idx) = rest.find(prefix) {
            let at_boundary = idx == 0 || rest.as_bytes()[idx - 1] == b'_';
            let after = &rest[idx + prefix.len()..];
            if at_boundary && after.contains(needle) {
                return true;
            }
            rest = &rest[idx + 1..];
        }
        false
    };
    check_tag("review", "_p") || check_tag("addendum", "_bug")
}

fn audit_rust_test_name(rel: &str, ln: usize, raw_name: &str, out: &mut Vec<String>) {
    let name = norm_ident_str(raw_name);
    let char_len = name.chars().count();
    if char_len > MAX_RUST_TEST_NAME {
        out.push(format!(
            "test-naming[too-long] {rel}:{ln}: {name} (len={char_len} > {MAX_RUST_TEST_NAME})"
        ));
    }
    if name.split('_').filter(|p| !p.is_empty()).count() < 2 {
        out.push(format!(
            "test-naming[too-short] {rel}:{ln}: {name} (use <subject>_<behavior> with >=2 components)"
        ));
    }
    if has_banned_test_name_pattern(name) {
        out.push(format!(
            "test-naming[banned-pattern] {rel}:{ln}: {name} (avoid chained _and_ or process tags)"
        ));
    }
}

struct TestNameVisitor<'a> {
    rel: &'a str,
    errors: &'a mut Vec<String>,
}

impl TestNameVisitor<'_> {
    fn check_fn(&mut self, attrs: &[Attribute], ident: &Ident) {
        if attrs.iter().any(|a| meta_is_test_attr(&a.meta)) {
            audit_rust_test_name(
                self.rel,
                ident.span().start().line,
                &ident.to_string(),
                self.errors,
            );
        }
    }
}

impl<'ast> Visit<'ast> for TestNameVisitor<'_> {
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.check_fn(&node.attrs, &node.sig.ident);
        visit::visit_item_fn(self, node);
    }

    fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
        self.check_fn(&node.attrs, &node.sig.ident);
        visit::visit_impl_item_fn(self, node);
    }

    fn visit_trait_item_fn(&mut self, node: &'ast TraitItemFn) {
        self.check_fn(&node.attrs, &node.sig.ident);
        visit::visit_trait_item_fn(self, node);
    }
}

fn check_rust_test_names(src: &str, rel: &str) -> Result<Vec<String>, String> {
    let file = syn::parse_file(src).map_err(|e| format!("test-naming[parse] {rel}: {e}"))?;
    let mut errors = Vec::new();
    let mut v = TestNameVisitor {
        rel,
        errors: &mut errors,
    };
    v.visit_file(&file);
    Ok(errors)
}

const CORE_MODULES: &[&str] = &[
    "v16-codepool",
    "v16-macros",
    "v16-ir",
    "v16-codegen",
    "v16-py/rust",
    "v16-py/c_island",
];
const ALL_MODULES: &[&str] = &[
    "v16-codepool",
    "v16-macros",
    "v16-ir",
    "v16-codegen",
    "v16-py/rust",
    "v16-py/c_island",
    "stdlib_math",
];
const ALLOWED_C_ISLAND: &[&str] = &["v16_py_island.h", "py315.c"];
// Strictly monotonic allowlist of existing py315.c functions without direct `_Py`/`->` tokens
// in their own body (static helpers + hot-cache/public-API wrappers awaiting P1-C Rust migration).
const GRANDFATHERED_PUBLIC_C_HELPERS: &[&str] = &[
    "append_dict_values",
    "box_deopt_slot",
    "box_hot_scalar",
    "box_hot_tuple",
    "current_tstate",
    "dict_watcher_trampoline",
    "func_watcher_trampoline",
    "hot_slot_idx",
    "map_binop",
    "set_op",
    "trampoline_wide",
    "unbox_bigint_slow",
    "v16_abi_layout_hash",
    "v16_dict_key_ascii",
    "v16_enter_fast",
    "v16_fn_set_vectorcall",
    "v16_fn_stock_vectorcall",
    "v16_hot_bump",
    "v16_hot_epoch",
    "v16_hot_init",
    "v16_register_watchers",
    "v16_unbox_scalar",
    "vectorcall_trampoline",
];

// Strictly RFC 8259 JSON parser for test-time bench/ratchet.json checks: v16-macros avoids
// adding serde_json to Cargo.lock / proc-macro dependencies solely for governance tests.
#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Int(String),
    Float,
    Str(String),
    Array,
    Object(Vec<(String, JsonVal)>),
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn parse_strict(src: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            b: src.as_bytes(),
            i: 0,
        };
        p.ws();
        let val = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!(
                "anti-magic[ratchet-schema]: trailing content at byte {}",
                p.i
            ));
        }
        Ok(val)
    }

    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("anti-magic[ratchet-schema]: truncated \\u escape".to_string());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4])
            .map_err(|_| "anti-magic[ratchet-schema]: invalid \\u escape".to_string())?;
        if !s.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!("anti-magic[ratchet-schema]: bad hex escape \\u{s}"));
        }
        self.i += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| format!("anti-magic[ratchet-schema]: bad hex escape \\u{s}"))
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("anti-magic[ratchet-schema]: expected string".to_string());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c < 0x20 {
                return Err("anti-magic[ratchet-schema]: unescaped control char".to_string());
            }
            if c == b'\\' {
                self.i += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "anti-magic[ratchet-schema]: truncated escape".to_string())?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u = self.hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&u) {
                            if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                return Err(
                                    "anti-magic[ratchet-schema]: lone high surrogate".to_string()
                                );
                            }
                            self.i += 2;
                            let lo = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(
                                    "anti-magic[ratchet-schema]: invalid low surrogate".to_string()
                                );
                            }
                            let cp =
                                0x10000 + (((u - 0xD800) as u32) << 10) + ((lo - 0xDC00) as u32);
                            char::from_u32(cp).ok_or_else(|| {
                                "anti-magic[ratchet-schema]: bad surrogate".to_string()
                            })?
                        } else if (0xDC00..=0xDFFF).contains(&u) {
                            return Err(
                                "anti-magic[ratchet-schema]: lone low surrogate".to_string()
                            );
                        } else {
                            char::from_u32(u as u32).ok_or_else(|| {
                                "anti-magic[ratchet-schema]: bad codepoint".to_string()
                            })?
                        };
                        out.push(ch);
                    }
                    _ => {
                        return Err(format!(
                            "anti-magic[ratchet-schema]: invalid escape \\{}",
                            esc as char
                        ));
                    }
                }
            } else {
                let s = std::str::from_utf8(&self.b[self.i..])
                    .map_err(|_| "anti-magic[ratchet-schema]: invalid utf-8".to_string())?;
                let ch = s.chars().next().expect("non-empty utf8");
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("anti-magic[ratchet-schema]: unterminated string".to_string())
    }

    fn number(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        let neg = self.peek() == Some(b'-');
        if neg {
            self.i += 1;
        }
        let int_start = self.i;
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                self.i += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return Err("anti-magic[ratchet-schema]: invalid number".to_string()),
        }
        if self.i == int_start {
            return Err("anti-magic[ratchet-schema]: invalid number".to_string());
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.i += 1;
            let f_start = self.i;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
            if self.i == f_start {
                return Err("anti-magic[ratchet-schema]: invalid fraction".to_string());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let e_start = self.i;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
            if self.i == e_start {
                return Err("anti-magic[ratchet-schema]: invalid exponent".to_string());
            }
        }
        Ok(if is_float || neg {
            JsonVal::Float
        } else {
            let raw = std::str::from_utf8(&self.b[start..self.i])
                .expect("ascii number")
                .to_string();
            JsonVal::Int(raw)
        })
    }

    fn value(&mut self) -> Result<JsonVal, String> {
        self.ws();
        match self.peek() {
            Some(b'"') => Ok(JsonVal::Str(self.string()?)),
            Some(b'{') => {
                self.i += 1;
                self.ws();
                let mut entries = Vec::new();
                let mut seen = BTreeSet::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(JsonVal::Object(entries));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        return Err(format!("anti-magic[ratchet-schema]: missing ':' after {k}"));
                    }
                    self.i += 1;
                    let v = self.value()?;
                    if !seen.insert(k.clone()) {
                        return Err(format!("anti-magic[ratchet-schema]: duplicate key {k}"));
                    }
                    entries.push((k, v));
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(JsonVal::Object(entries));
                        }
                        _ => {
                            return Err(
                                "anti-magic[ratchet-schema]: expected ',' or '}'".to_string()
                            );
                        }
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(JsonVal::Array);
                }
                loop {
                    let _ = self.value()?;
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(JsonVal::Array);
                        }
                        _ => {
                            return Err(
                                "anti-magic[ratchet-schema]: expected ',' or ']'".to_string()
                            );
                        }
                    }
                }
            }
            Some(b't') if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(JsonVal::Bool)
            }
            Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(JsonVal::Bool)
            }
            Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            other => Err(format!(
                "anti-magic[ratchet-schema]: unexpected token {other:?} at byte {}",
                self.i
            )),
        }
    }
}

fn find_json<'a>(entries: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn json_exact_usize(val: &JsonVal, ctx: &str) -> Result<usize, String> {
    match val {
        JsonVal::Int(s) => s
            .parse::<usize>()
            .map_err(|_| format!("anti-magic[ratchet-schema]: bad int {ctx}={s}")),
        other @ (JsonVal::Null
        | JsonVal::Bool
        | JsonVal::Float
        | JsonVal::Str(_)
        | JsonVal::Array
        | JsonVal::Object(_)) => Err(format!(
            "anti-magic[ratchet-schema]: non-integer {ctx}={other:?}"
        )),
    }
}

fn parse_grant_ceilings(
    grant_val: &JsonVal,
    caps: &BTreeMap<String, usize>,
) -> Result<BTreeMap<String, usize>, String> {
    if matches!(grant_val, JsonVal::Null) {
        return Ok(BTreeMap::new());
    }
    let JsonVal::Object(entries) = grant_val else {
        return Err("anti-magic[ratchet-schema]: sloc_council must be null or object".to_string());
    };
    match find_json(entries, "stage") {
        Some(st) if json_exact_usize(st, "sloc_council.stage")? == 1 => {}
        other => {
            return Err(format!(
                "anti-magic[ratchet-schema]: sloc_council stage must be 1, got {other:?}"
            ));
        }
    }
    let Some(JsonVal::Object(changes)) = find_json(entries, "changes") else {
        return Err("anti-magic[ratchet-schema]: sloc_council missing changes object".to_string());
    };
    if changes.is_empty() {
        return Err("anti-magic[ratchet-schema]: sloc_council.changes is empty".to_string());
    }
    let mut out = BTreeMap::new();
    for (mod_name, ch_val) in changes {
        if !ALL_MODULES.contains(&mod_name.as_str()) {
            return Err(format!(
                "anti-magic[ratchet-schema]: unknown Grant module {mod_name}"
            ));
        }
        if mod_name == "v16-py/c_island" {
            return Err(
                "anti-magic[ratchet-schema]: v16-py/c_island cannot be raised via sloc_council"
                    .to_string(),
            );
        }
        let JsonVal::Object(ch_entries) = ch_val else {
            return Err(format!(
                "anti-magic[ratchet-schema]: changes.{mod_name} must be object"
            ));
        };
        if ch_entries.len() != 2 {
            return Err(format!(
                "anti-magic[ratchet-schema]: changes.{mod_name} must have exact keys {{from, to}}"
            ));
        }
        let from_v = find_json(ch_entries, "from").ok_or_else(|| {
            format!("anti-magic[ratchet-schema]: changes.{mod_name} missing from")
        })?;
        let to_v = find_json(ch_entries, "to")
            .ok_or_else(|| format!("anti-magic[ratchet-schema]: changes.{mod_name} missing to"))?;
        let c_from = json_exact_usize(from_v, &format!("changes.{mod_name}.from"))?;
        let c_to = json_exact_usize(to_v, &format!("changes.{mod_name}.to"))?;
        if c_from != caps[mod_name] || c_to <= c_from {
            return Err(format!(
                "anti-magic[ratchet-schema]: changes.{mod_name} bounds {c_from}->{c_to} mismatch base {}",
                caps[mod_name]
            ));
        }
        out.insert(mod_name.clone(), c_to);
    }
    Ok(out)
}

#[derive(Debug)]
struct RatchetCaps {
    caps: BTreeMap<String, usize>,
    grants: BTreeMap<String, usize>,
    core_cap: usize,
    std_cap: usize,
}

fn ratchet_module_caps(json: &str) -> Result<RatchetCaps, String> {
    let JsonVal::Object(top) = JsonParser::parse_strict(json)? else {
        return Err("anti-magic[ratchet-schema]: expected root JSON object".to_string());
    };
    match find_json(&top, "schema") {
        Some(JsonVal::Str(v)) if v == "v16.ratchet.v2" => {}
        other => {
            return Err(format!(
                "anti-magic[ratchet-schema]: expected schema=\"v16.ratchet.v2\", got {other:?}"
            ));
        }
    }
    let Some(JsonVal::Object(mc_entries)) = find_json(&top, "module_caps") else {
        return Err("anti-magic[ratchet-schema]: missing module_caps object".to_string());
    };
    let mut caps: BTreeMap<String, usize> = BTreeMap::new();
    for (key, val_j) in mc_entries {
        let val = json_exact_usize(val_j, &format!("module_caps.{key}"))?;
        caps.insert(key.clone(), val);
    }
    let expected: BTreeSet<String> = ALL_MODULES.iter().map(|s| (*s).to_string()).collect();
    let got: BTreeSet<String> = caps.keys().cloned().collect();
    if got != expected {
        return Err(format!(
            "anti-magic[ratchet-schema]: module_caps keys mismatch: got={got:?} expected={expected:?}"
        ));
    }
    let core_cap: usize = CORE_MODULES.iter().map(|m| caps[*m]).sum();
    let std_cap = caps["stdlib_math"];
    if let Some(mc) = find_json(&top, "max_core_sloc") {
        let got_core = json_exact_usize(mc, "max_core_sloc")?;
        if got_core != core_cap {
            return Err(format!(
                "anti-magic[ratchet-schema]: max_core_sloc {got_core} != sum(CORE) {core_cap}"
            ));
        }
    }
    if let Some(ms) = find_json(&top, "max_stdlib_sloc") {
        let got_std = json_exact_usize(ms, "max_stdlib_sloc")?;
        if got_std != std_cap {
            return Err(format!(
                "anti-magic[ratchet-schema]: max_stdlib_sloc {got_std} != stdlib_math {std_cap}"
            ));
        }
    }
    let grant_caps = match find_json(&top, "sloc_council") {
        Some(gc) => parse_grant_ceilings(gc, &caps)?,
        None => BTreeMap::new(),
    };
    Ok(RatchetCaps {
        caps,
        grants: grant_caps,
        core_cap,
        std_cap,
    })
}

fn strip_c_comments_and_literals(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        let rest = &b[i..];
        if rest.starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if rest.starts_with(b"/*") {
            let mut j = i + 2;
            while j + 1 < b.len() && !(b[j] == b'*' && b[j + 1] == b'/') {
                if b[j] == b'\n' {
                    out.push(b'\n');
                }
                j += 1;
            }
            out.push(b' ');
            i = (j + 2).min(b.len());
        } else if matches!(b[i], b'"' | b'\'') {
            let q = b[i];
            let lit_start = i;
            out.push(q);
            i += 1;
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' && i + 1 < b.len() {
                    if b[i + 1] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 1;
                }
            }
            // Preserve exact `"C"` solely right after `extern ` so `extern "C"` passes while `"C++"` fails.
            let is_extern_c_lit = q == b'"'
                && b.get(lit_start..i.saturating_add(1).min(b.len())) == Some(b"\"C\"")
                && out[..out.len() - 1]
                    .trim_ascii_end()
                    .strip_suffix(b"extern")
                    .is_some_and(|pre| {
                        pre.last()
                            .is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
                    });
            if is_extern_c_lit {
                out.push(b'C');
            }
            if i < b.len() {
                out.push(q);
                i += 1;
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).expect("valid utf-8")
}

fn audit_header_no_fn_bodies(rel: &str, raw: &str, errors: &mut Vec<String>) {
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let clean = strip_c_comments_and_literals(&joined);
    for (idx, line) in clean.lines().enumerate() {
        let s = line.trim_start();
        let Some(rest) = s.strip_prefix('#') else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(after_def) = rest.strip_prefix("define") else {
            continue;
        };
        if !after_def
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_whitespace())
        {
            continue;
        }
        let body = after_def.trim_start();
        let is_fn_like = body
            .split_once('(')
            .is_some_and(|(name, _)| !name.is_empty() && !name.contains(char::is_whitespace));
        let has_stmt_expr = body.contains("({") || body.contains('{');
        let has_code_stmt = is_fn_like
            && (body.contains(';')
                || body
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .any(|w| matches!(w, "return" | "if" | "while" | "for" | "switch" | "do")));
        if has_stmt_expr || has_code_stmt {
            errors.push(format!(
                "c-island[header-body]: {rel}:{}: macro code body forbidden in header",
                idx + 1
            ));
        }
    }
    let (mut cur, mut depth) = (String::new(), 0usize);
    for line in clean.lines().filter(|l| !l.trim_start().starts_with('#')) {
        for ch in line.chars().chain(['\n']) {
            match ch {
                '{' if depth == 0 => {
                    let d = cur.trim();
                    if d.is_empty() {
                        errors.push(format!(
                            "c-island[header-body]: {rel}: K&R or bare function body forbidden in header"
                        ));
                        depth = 1;
                    } else if d != "extern \"C\"" {
                        if d.starts_with("extern ") {
                            errors.push(format!(
                                "c-island[header-body]: {rel}: only extern \"C\" linkage block allowed: {d}"
                            ));
                        } else if d.contains('(') {
                            errors.push(format!(
                                "c-island[header-body]: {rel}: function body forbidden in header: {d}"
                            ));
                        }
                        depth = 1;
                    }
                    cur.clear();
                }
                '{' => depth += 1,
                '}' if depth > 0 => depth -= 1,
                '}' => cur.clear(),
                ';' if depth == 0 => cur.clear(),
                _ if depth == 0 => cur.push(ch),
                _ => {}
            }
        }
    }
}

fn has_py_internal_use(body: &str) -> bool {
    let bytes = body.as_bytes();
    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let dk_prefixes = [
        b"DK_IS_".as_slice(),
        b"DK_ENTRIES",
        b"DK_MASK",
        b"DK_LOG_SIZE",
        b"DK_SIZE",
        b"DK_IXSIZE",
        b"DK_REFCOUNT",
        b"DK_KEYS_",
    ];
    let mut i = 0usize;
    while i < bytes.len() {
        let word_start = i == 0 || !is_id(bytes[i - 1]);
        if word_start && bytes[i..].starts_with(b"_Py") {
            let mut j = i + 3;
            while j < bytes.len() && is_id(bytes[j]) {
                j += 1;
            }
            let mut k = j;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < bytes.len() && matches!(bytes[k], b'(' | b'[' | b'*') {
                return true;
            }
            let pre = body[..i].trim_end();
            if pre
                .strip_suffix('(')
                .is_some_and(|p| p.trim_end().ends_with("sizeof"))
            {
                return true;
            }
        }
        if word_start && dk_prefixes.iter().any(|pfx| bytes[i..].starts_with(pfx)) {
            return true;
        }
        if word_start
            && bytes[i..].starts_with(b"PY_GIL_DISABLED")
            && !bytes.get(i + 15).copied().is_some_and(is_id)
        {
            return true;
        }
        i += 1;
    }
    false
}

fn audit_public_c_helpers(rel: &str, raw: &str, errors: &mut Vec<String>) {
    let internal_markers = [
        "->ob_",
        "->ma_",
        "->co_",
        "->func_",
        "->vectorcall",
        "->eval_breaker",
        "->instr_ptr",
        "->interp",
        "->m_ml",
    ];
    let stripped = strip_c_comments_and_literals(&raw.replace("\\\r\n", "").replace("\\\n", ""));
    let clean: String = stripped
        .lines()
        .map(|ln| {
            if ln.trim_start().starts_with('#') {
                "\n"
            } else {
                ln
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let bytes = clean.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut stmt_start = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if depth == 0 {
                    let header = clean[stmt_start..i].trim();
                    let body_start = i + 1;
                    let mut j = body_start;
                    let mut bd = 1usize;
                    while j < bytes.len() && bd > 0 {
                        if bytes[j] == b'{' {
                            bd += 1;
                        } else if bytes[j] == b'}' {
                            bd -= 1;
                        }
                        j += 1;
                    }
                    if header.is_empty() {
                        errors.push(format!(
                            "c-island[public-api-in-c]: {rel}: K&R or bare function body forbidden"
                        ));
                    } else if let Some((before, _)) = header.split_once('(')
                        && !before.contains('=')
                        && !header.trim_start().starts_with("typedef")
                        && let Some(name) = before
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .rfind(|w| !w.is_empty())
                    {
                        let body = &clean[body_start..j.saturating_sub(1)];
                        let uses_internal = has_py_internal_use(body)
                            || internal_markers.iter().any(|m| body.contains(m));
                        if !uses_internal && !GRANDFATHERED_PUBLIC_C_HELPERS.contains(&name) {
                            errors.push(format!(
                                "c-island[public-api-in-c]: {rel}: `{name}` uses only public API; implement in Rust via pyo3-ffi"
                            ));
                        }
                    }
                    i = j;
                    stmt_start = i;
                    continue;
                }
                depth += 1;
            }
            b'}' => depth = depth.saturating_sub(1),
            b';' if depth == 0 => stmt_start = i + 1,
            _ => {}
        }
        i += 1;
    }
}

fn audit_c_island_dir(dir: &Path, root: &Path) -> (Vec<String>, usize) {
    let mut errors = Vec::new();
    let mut sloc = 0usize;
    let Ok(rd) = fs::read_dir(dir) else {
        errors.push(format!(
            "c-island[whitelist]: cannot read {}",
            dir.display()
        ));
        return (errors, 0);
    };
    let mut seen = BTreeSet::new();
    let mut paths = Vec::new();
    for entry in rd {
        let entry = entry.expect("c_island dir entry");
        let path = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let ft = fs::symlink_metadata(&path)
            .expect("c_island metadata")
            .file_type();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if ft.is_symlink() || !ft.is_file() {
            errors.push(format!(
                "c-island[whitelist]: {rel}: symlinks and subdirectories forbidden"
            ));
            continue;
        }
        if !ALLOWED_C_ISLAND.contains(&name) {
            errors.push(format!(
                "c-island[whitelist]: {rel}: unexpected file (allowed: {ALLOWED_C_ISLAND:?})"
            ));
            continue;
        }
        seen.insert(name.to_string());
        paths.push((name.to_string(), rel, path));
    }
    paths.sort();
    for req in ALLOWED_C_ISLAND {
        if !seen.contains(*req) {
            errors.push(format!("c-island[whitelist]: missing required file {req}"));
        }
    }
    for (name, rel, path) in paths {
        let src = fs::read_to_string(path).expect("read c_island file");
        let clean = strip_c_comments(&src);
        sloc += clean.lines().filter(|ln| !ln.trim().is_empty()).count();
        if name == "v16_py_island.h" {
            audit_header_no_fn_bodies(&rel, &src, &mut errors);
        } else {
            audit_public_c_helpers(&rel, &src, &mut errors);
        }
    }
    (errors, sloc)
}

#[test]
fn workspace_sloc_and_rust_test_names() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repo root");
    let ratchet = fs::read_to_string(root.join("bench/ratchet.json")).expect("read ratchet.json");
    let mut errors = Vec::new();
    let RatchetCaps {
        caps,
        grants: grant_caps,
        core_cap: max_core,
        std_cap: max_stdlib,
    } = match ratchet_module_caps(&ratchet) {
        Ok(parsed) => parsed,
        Err(e) => {
            panic!("{e}");
        }
    };
    let eff_cap = |m: &str| grant_caps.get(m).copied().unwrap_or(caps[m]);
    let eff_core: usize = CORE_MODULES.iter().map(|m| eff_cap(m)).sum();
    let eff_std = eff_cap("stdlib_math");
    let mut mod_sloc: BTreeMap<String, usize> = ALL_MODULES
        .iter()
        .map(|m| ((*m).to_string(), 0usize))
        .collect();
    let mut core_sloc = 0usize;
    let mut stdlib_sloc = 0usize;
    let mut excl_core = 0usize;
    let mut excl_stdlib = 0usize;
    let mut crate_excl: BTreeMap<String, usize> = BTreeMap::new();

    for cdir in sorted_dir(&root.join("crates")) {
        if !cdir.is_dir() {
            continue;
        }
        let cname = cdir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let rust_mod_key = if cname == "v16-py" {
            "v16-py/rust".to_string()
        } else {
            cname.clone()
        };
        let mut src_rs = Vec::new();
        walk_rs(&cdir.join("src"), root, &mut src_rs);
        for (rel, path) in src_rs {
            let src = fs::read_to_string(path).expect("read rs");
            match count_rust_prod_sloc(&src, &rel) {
                Ok((_, prod, excl)) => {
                    if is_stdlib_rs(&rel) {
                        stdlib_sloc += prod;
                        excl_stdlib += excl;
                        *mod_sloc.entry("stdlib_math".to_string()).or_insert(0) += prod;
                    } else {
                        core_sloc += prod;
                        excl_core += excl;
                        *crate_excl.entry(cname.clone()).or_insert(0) += excl;
                        if mod_sloc.contains_key(&rust_mod_key) {
                            *mod_sloc.entry(rust_mod_key.clone()).or_insert(0) += prod;
                        } else {
                            errors.push(format!(
                                "anti-magic[module-cap]: unmapped crate {cname} ({rel})"
                            ));
                        }
                    }
                }
                Err(e) => errors.push(e),
            }
        }
        if cname == "v16-py" {
            let (c_errs, c_sloc) = audit_c_island_dir(&cdir.join("c_island"), root);
            errors.extend(c_errs);
            core_sloc += c_sloc;
            *mod_sloc.entry("v16-py/c_island".to_string()).or_insert(0) += c_sloc;
        } else if cdir.join("c_island").exists() {
            errors.push(format!(
                "c-island[whitelist]: unexpected c_island/ under {cname}"
            ));
        }
        let mut all_rs = Vec::new();
        walk_rs(&cdir, root, &mut all_rs);
        for (rel, path) in all_rs {
            let src = fs::read_to_string(path).expect("read crate rs");
            match check_rust_test_names(&src, &rel) {
                Ok(errs) => errors.extend(errs),
                Err(e) => errors.push(e),
            }
        }
    }
    for m in ALL_MODULES {
        let used = mod_sloc[*m];
        let cap = eff_cap(m);
        if used > cap {
            errors.push(format!(
                "anti-magic[module-sloc]: {m} {used} > module_caps[{m}] {cap}"
            ));
        }
    }
    if core_sloc > eff_core {
        errors.push(format!(
            "anti-magic[core-sloc]: {core_sloc} > derived core cap {eff_core}"
        ));
    }
    if stdlib_sloc > eff_std {
        errors.push(format!(
            "anti-magic[stdlib-sloc]: {stdlib_sloc} > stdlib_math cap {eff_std}"
        ));
    }
    let excl_by_crate = crate_excl
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    let mods_summary = ALL_MODULES
        .iter()
        .map(|m| format!("{m}={}/{}", mod_sloc[*m], caps[*m]))
        .collect::<Vec<_>>()
        .join(",");
    // Emit authoritative measurement before asserting policy verdicts so `--sloc` keeps exact
    // production counts even when over a module cap, while skipping partial totals on parse errors.
    if !errors
        .iter()
        .any(|e| e.starts_with("anti-magic[sloc-parse]"))
    {
        eprintln!(
            "governance_sloc: core={core_sloc}/{max_core} stdlib={stdlib_sloc}/{max_stdlib} cfg_test_ex={excl_core} core / {excl_stdlib} stdlib crates_excl={excl_by_crate} mods={mods_summary}"
        );
    }
    assert!(
        errors.is_empty(),
        "syn governance violations (core={core_sloc}/{max_core} stdlib={stdlib_sloc}/{max_stdlib} excl={excl_core}/{excl_stdlib} mods={mods_summary}):\n{}",
        errors.join("\n")
    );
}

fn expect_rejected<T: std::fmt::Debug>(
    kind: &str,
    label: &str,
    input: &str,
    result: Result<T, String>,
) -> Result<(), String> {
    match result {
        Err(_) => Ok(()),
        Ok(val) => Err(format!(
            "MISS [{kind}/{label}]: expected Err, got Ok({val:?}) input={input:?}"
        )),
    }
}

#[test]
fn ratchet_v2_and_c_island_rules() {
    let ok_json = r#"{
        "schema": "v16.ratchet.v2",
        "module_caps": {
            "v16-codepool": 100, "v16-macros": 50, "v16-ir": 200,
            "v16-codegen": 300, "v16-py/rust": 400, "v16-py/c_island": 50,
            "stdlib_math": 75
        },
        "sloc_council": null,
        "max_core_sloc": 1100,
        "max_stdlib_sloc": 75
    }"#;
    let RatchetCaps {
        grants,
        core_cap,
        std_cap,
        ..
    } = ratchet_module_caps(ok_json).expect("valid v2 ratchet");
    assert_eq!((core_cap, std_cap, grants.len()), (1100, 75, 0));
    let grant_json = ok_json.replace(
        "\"sloc_council\": null",
        "\"sloc_council\": {\"stage\": 1, \"changes\": {\"v16-ir\": {\"from\": 200, \"to\": 260}}}",
    );
    let RatchetCaps { grants: g2, .. } = ratchet_module_caps(&grant_json).expect("valid Grant");
    assert_eq!(g2.get("v16-ir").copied(), Some(260));
    let escaped_ok = ok_json
        .replace("\"v16.ratchet.v2\"", "\"v16.ratchet\\u002ev2\"")
        .replace("\"v16-ir\"", "\"v16\\u002dir\"")
        .replace(
            "\"sloc_council\": null",
            "\"sloc\\u005fcouncil\": {\"stage\": 1, \"changes\": {\"v16\\u002dir\": {\"from\": 200, \"to\": 260}}}",
        )
        + "\n";
    let RatchetCaps {
        grants: g_esc,
        core_cap: c_esc,
        std_cap: s_esc,
        ..
    } = ratchet_module_caps(&escaped_ok).expect("escaped JSON valid");
    assert_eq!(
        (c_esc, s_esc, g_esc.get("v16-ir").copied()),
        (1100, 75, Some(260)),
        "escaped JSON mismatch: input={escaped_ok:?} got=(core={c_esc}, std={s_esc}, grants={g_esc:?})"
    );
    let u_src = "{\"note\": \"\\uD83D\\uDE00\", \"max\\u005fcore_sloc\": 1100}";
    let u_got = ratchet_u64(u_src, "max_core_sloc");
    assert_eq!(
        u_got, 1100,
        "escaped ratchet_u64 mismatch: input={u_src:?} expected=1100 got={u_got}"
    );
    // Isolate JSON decoding from schema validation (LWee2/LWeez): malformed escapes in notes field.
    for (esc_name, esc_val) in [
        ("bad_escape", "v16\\qratchet"),
        ("lone_surrogate", "v16\\uD800"),
        ("plus_hex_escape", "v16.ratchet\\u+02ev2"),
        ("minus_hex_escape", "v16.ratchet\\u-02ev2"),
    ] {
        let raw_esc = ok_json.replace(
            "\"sloc_council\": null,",
            &format!("\"notes\": \"{esc_val}\", \"sloc_council\": null,"),
        );
        expect_rejected(
            "json-decode",
            esc_name,
            &raw_esc,
            JsonParser::parse_strict(&raw_esc),
        )
        .unwrap_or_else(|m| panic!("{m}"));
    }
    for (name, bad) in [
        ("v1", ok_json.replace("v16.ratchet.v2", "v16.ratchet.v1")),
        ("core_mismatch", ok_json.replace("1100", "1101")),
        (
            "std_mismatch",
            ok_json.replace("\"max_stdlib_sloc\": 75", "\"max_stdlib_sloc\": 76"),
        ),
        ("missing_mod", ok_json.replace("\"v16-macros\": 50,", "")),
        (
            "extra_mod",
            ok_json.replace("\"stdlib_math\": 75", "\"stdlib_math\": 75, \"extra\": 1"),
        ),
        ("neg_cap", ok_json.replace("50,", "-1,")),
        ("float_cap", ok_json.replace("50,", "50.0,")),
        ("exp_cap", ok_json.replace("50,", "5e1,")),
        ("leading_zero", ok_json.replace("50,", "050,")),
        ("bool_cap", ok_json.replace("50,", "true,")),
        ("trailing_garbage", format!("{ok_json} extra")),
        (
            "dup_top_key",
            ok_json.replace("\"max_core_sloc\": 1100,", "\"max_core_sloc\": 9999, \"max_core_sloc\": 1100,"),
        ),
        (
            "dup_escaped_key",
            ok_json.replace("\"max_core_sloc\": 1100,", "\"max\\u005fcore_sloc\": 9999, \"max_core_sloc\": 1100,"),
        ),
        (
            "dup_escaped_mod",
            ok_json.replace("\"v16-ir\": 200,", "\"v16\\u002dir\": 200, \"v16-ir\": 200,"),
        ),
        (
            "c_island_grant",
            ok_json.replace(
                "\"sloc_council\": null",
                "\"sloc_council\": {\"stage\": 1, \"changes\": {\"v16-py/c_island\": {\"from\": 50, \"to\": 60}}}",
            ),
        ),
    ] {
        expect_rejected("ratchet", name, &bad, ratchet_module_caps(&bad))
            .unwrap_or_else(|m| panic!("{m}"));
    }
    let sim_ratchet = expect_rejected("ratchet", "sim", ok_json, Ok("accepted"));
    let sim_ratchet_msg = sim_ratchet.expect_err("simulated ratchet miss must error");
    assert!(
        sim_ratchet_msg.contains("v16.ratchet.v2") && sim_ratchet_msg.contains("Ok(\"accepted\")"),
        "incomplete ratchet miss diagnostic: {sim_ratchet_msg}"
    );
    let mut hdr_errs = Vec::new();
    audit_header_no_fn_bodies(
        "v16_py_island.h",
        "#define V16_CAP (UINT64_C(1) << 0)\nextern \"C\" {\nint v16_ok(int x);\nstruct S { int a; };\n}\n",
        &mut hdr_errs,
    );
    assert!(hdr_errs.is_empty(), "unexpected hdr errors: {hdr_errs:?}");
    for (label, bad_hdr) in [
        (
            "inline_fn",
            "static inline int v16_bad(void) { return 0; }\n",
        ),
        (
            "extern_c_fn",
            "extern \"C\" int v16_sneaky(void) { return 0; }\n",
        ),
        (
            "stmt_expr_mac",
            "#define V16_MAC(x) ({ int y = (x); y + 1; })\n",
        ),
        ("extern_cpp_fn", "extern \"C++\" {\nint v16_ok(int x);\n}\n"),
        (
            "kr_hdr_body",
            "int v16_kr(void *x);\nint v16_kr(x) void *x; { return 0; }\n",
        ),
        ("fn_mac_if", "#define V16_BAD(x) if (x) abort()\n"),
        ("fn_mac_ret", "#define V16_MAC(x) return (x);\\\n"),
    ] {
        let mut e = Vec::new();
        audit_header_no_fn_bodies("v16_py_island.h", bad_hdr, &mut e);
        let res = if e.is_empty() {
            Ok("accepted")
        } else {
            Err(e.join("; "))
        };
        expect_rejected("header-body", label, bad_hdr, res).unwrap_or_else(|m| panic!("{m}"));
    }
    let sim_hdr = expect_rejected("header-body", "sim", "int v16_bad(void) {}", Ok("accepted"));
    let sim_hdr_msg = sim_hdr.expect_err("simulated header miss must error");
    assert!(
        sim_hdr_msg.contains("int v16_bad(void) {}") && sim_hdr_msg.contains("Ok(\"accepted\")"),
        "incomplete header miss diagnostic: {sim_hdr_msg}"
    );
    let mut pub_errs = Vec::new();
    audit_public_c_helpers(
        "py315.c",
        "int v16_hot_epoch(void) { return 0; }\n\
         int v16_watch_dict(int id, void *d) { return PyDict_Watch(id, d); }\n\
         int v16_has_int(void *x) { return _PyLong_Sign(x); }\n\
         int v16_dk_ok(void *k) { return DK_IS_UNICODE(k); }\n\
         int v16_pure_new(void *x) { return PyList_Size(x); }\n\
         static int sneaky_pub(void *x) { return PyList_Size(x); }\n\
         int v16_spoof(void *x) { (void)\"_Py\"; return PyList_Size(x); }\n\
         int v16_var_spoof(void *x) { int _Py = 0; (void)_Py; return PyList_Size(x); }\n\
         int v16_sdk_spoof(void) { enum { SDK_VERSION = 1 }; return PyLong_FromLong(SDK_VERSION); }\n\
         int v16_gil_spoof(void) { int MY_PY_GIL_DISABLED = 1; return MY_PY_GIL_DISABLED; }\n\
         int v16_kr(x) void *x; { return PyList_Size(x); }\n\
         int v16_desync(void) { char c = '{'; (void)c; return _Py_X(); }\n\
         int v16_after(void *x) { return PyList_Size(x); }\n",
        &mut pub_errs,
    );
    for want in [
        "v16_watch_dict",
        "v16_pure_new",
        "sneaky_pub",
        "v16_spoof",
        "v16_var_spoof",
        "v16_sdk_spoof",
        "v16_gil_spoof",
        "K&R",
        "v16_after",
    ] {
        assert!(
            pub_errs.iter().any(|m| m.contains(want)),
            "missing public-api-in-c hit [{want}]: {pub_errs:?}"
        );
    }
    assert!(
        !pub_errs.iter().any(|m| m.contains("v16_hot_epoch")
            || m.contains("v16_has_int")
            || m.contains("v16_dk_ok")
            || m.contains("v16_desync")),
        "unexpected false positive in public-api-in-c: {pub_errs:?}"
    );
}

#[test]
fn cfg_test_mod_sloc_accounting() {
    let core_src = concat!(
        "// SPDX-License-Identifier: MIT\n",
        "pub fn before_tests() -> u32 { 1 }\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    mod inner {\n",
        "        fn helper() -> &'static str {\n",
        "            let _ = (\"}\", r#\"}\"# , br#\"}\"# , cr#\"}\"# , '}', b'}', ('\\'', '}'));\n",
        "            /* } /* nested } */ still comment */\n",
        "            // }\n",
        "            \"ok\"\n",
        "        }\n",
        "    }\n",
        "    #[cfg(test)]\n",
        "    mod nested_cfg {\n",
        "        #[test]\n",
        "        fn nested_check_ok() { assert_eq!(1, 1); }\n",
        "    }\n",
        "    #[test]\n",
        "    fn cfg_mod_passes() { assert_eq!(inner::helper(), \"ok\"); }\n",
        "}\n",
        "pub fn after_tests() -> u32 { 2 }\n",
        "#[cfg(test)]\n",
        "mod decl_only;\n",
        "pub fn after_decl() -> u32 { 3 }\n",
        "#[cfg(test)]\n",
        "fn standalone_helper() -> u32 { 4 }\n",
        "#[cfg(not(test))]\n",
        "mod prod_only {\n",
        "    pub fn prod_fn() -> u32 { 5 }\n",
        "}\n",
        "#[cfg(any(test, feature = \"extra\"))]\n",
        "mod any_cfg {\n",
        "    pub fn any_fn() -> u32 { 6 }\n",
        "}\n",
        "#[cfg(all(test, unix))]\n",
        "mod all_cfg {\n",
        "    pub fn all_fn() -> u32 { 7 }\n",
        "}\n",
        "#[cfg(test)]\n",
        "#[cfg(not(test))]\n",
        "mod mixed_cfg {\n",
        "    pub fn mixed_fn() -> u32 { 8 }\n",
        "}\n",
        "#[cfg(test)]\n",
        "#[cfg_attr(not(test), path = \"prod.rs\")]\n",
        "mod mixed_cfg_attr {\n",
        "    pub fn attr_fn() -> u32 { 9 }\n",
        "}\n",
        "#[cfg(test)]\n",
        "#[core::cfg_attr(not(test), path = \"prod.rs\")]\n",
        "mod qual_cfg_attr {\n",
        "    pub fn q_fn() -> u32 { 11 }\n",
        "}\n",
        "#[cfg(test)]\n",
        "#[allow(dead_code)]\n",
        "mod allowed_tests {\n",
        "    #[test]\n",
        "    fn allowed_check_ok() { assert!(true); }\n",
        "}\n",
        "pub fn tail_fn() -> u32 { 10 }\n",
        "pub fn inline_prefix() {} #[cfg(test)] mod inline_t { #[test] fn inline_check_ok() {} } pub fn inline_suffix() {}\n",
    );
    let (_, prod, excl) = count_rust_prod_sloc(core_src, "cfg_sloc.rs").expect("parse ok");
    assert_eq!((prod, excl), (36, 22));
    let std_src = concat!(
        "// SPDX-License-Identifier: MIT\n",
        "pub fn std_prod() -> u32 { 1 }\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    #[test]\n",
        "    fn std_check_ok() { assert_eq!(1, 1); }\n",
        "}\n",
    );
    let (_, sp, se) = count_rust_prod_sloc(std_src, "stdlib_cfg.rs").expect("parse ok");
    assert_eq!((sp, se), (1, 5));
    // Multiline string literals containing `///` or `//!` lines stay counted as production SLOC,
    // while real `///` and `//!` doc comments remain excluded.
    let doc_lit_src = concat!(
        "//! module doc\n",
        "/// item doc\n",
        "pub const TEXT: &str = r#\"\n",
        "///payload\n",
        "//!inner\n",
        "\"#;\n",
    );
    let (_, dp, de) = count_rust_prod_sloc(doc_lit_src, "doc_lit.rs").expect("parse ok");
    assert_eq!(
        (dp, de),
        (4, 0),
        "multiline literal doc-prefix lines dropped"
    );
    // Exact 3-line point regression: exceeding a ceiling by the literal line must fail.
    let three_line = "pub const TEXT: &str = r#\"\n///payload\n\"#;\n";
    let (_, tp, te) = count_rust_prod_sloc(three_line, "three_line.rs").expect("parse ok");
    assert_eq!((tp, te), (3, 0));
    assert!(tp > 2, "over-limit literal total slipped under ceiling=2");
    // Match body opening on the closing line of a multiline string containing `///` / `//!`.
    for (name, src, want) in [
        (
            "match-line-doc",
            concat!(
                "pub fn value() -> u8 {\n",
                "    match \"first\n",
                "///last\" {\n",
                "        _ => 1,\n",
                "    }\n",
                "}\n",
            ),
            6,
        ),
        (
            "match-inner-doc",
            concat!(
                "pub fn value() -> u8 {\n",
                "    match \"first\n",
                "//!last\" {\n",
                "        _ => 1,\n",
                "    }\n",
                "}\n",
            ),
            6,
        ),
        (
            "match-raw-doc",
            concat!(
                "pub fn value() -> u8 {\n",
                "    match r#\"first\n",
                "///last\"# {\n",
                "        _ => 1,\n",
                "    }\n",
                "}\n",
            ),
            6,
        ),
        (
            "block-doc-outer-inner",
            concat!(
                "/*! inner single */\n",
                "/*!\n",
                " * inner multi\n",
                " */\n",
                "/** outer single */\n",
                "/**\n",
                " * outer multi\n",
                " */\n",
                "pub fn f() -> u8 { /** inline */ 1 }\n",
                "pub const S: &str = \"/** marker */ /*! inner */\";\n",
            ),
            2,
        ),
    ] {
        let (_, prod, excl) = count_rust_prod_sloc(src, name).expect("parse ok");
        assert_eq!((prod, excl), (want, 0), "{name}: got ({prod}, {excl})");
    }
    // Inner `//!` and `/*! ... */` docs inside a `#[cfg(test)]` module keep the whole module excluded.
    let inner_doc_mod = concat!(
        "#[cfg(test)]\n",
        "mod extra_t {\n",
        "    //! Tests for the representation.\n",
        "    /*! Block inner doc. */\n",
        "    #[test]\n",
        "    fn ok_t() { assert_eq!(1, 1); }\n",
        "}\n",
    );
    let (_, ip, ie) = count_rust_prod_sloc(inner_doc_mod, "inner_doc_mod.rs").expect("parse ok");
    assert_eq!((ip, ie), (0, 5), "inner doc moved #[cfg(test)] mod to prod");
    // Both outer #[allow(dead_code)] and inner #![allow(dead_code)] keep a 6-line test mod excluded.
    let outer_allow_mod = concat!(
        "#[cfg(test)]\n",
        "#[allow(dead_code)]\n",
        "mod allowed_tests {\n",
        "    #[test]\n",
        "    fn allowed_check_ok() { assert!(true); }\n",
        "}\n",
    );
    let inner_allow_mod = concat!(
        "#[cfg(test)]\n",
        "mod allowed_tests {\n",
        "    #![allow(dead_code)]\n",
        "    #[test]\n",
        "    fn allowed_check_ok() { assert!(true); }\n",
        "}\n",
    );
    for (name, src) in [
        ("outer_allow_mod.rs", outer_allow_mod),
        ("inner_allow_mod.rs", inner_allow_mod),
    ] {
        let (_, prod, excl) = count_rust_prod_sloc(src, name).expect("parse ok");
        assert_eq!((prod, excl), (0, 6), "{name}: got ({prod}, {excl})");
    }
}

#[test]
fn c_comment_markers_in_literals_kept() {
    let src = concat!(
        "const char *m_blk = \"/*\";\n",
        "int after_blk = 1;\n",
        "const char *m_line = \"//\";\n",
        "int after_line = 2;\n",
        "int m_ch = '/';\n",
        "int m_multi = '/*';\n",
        "int after_ch = 3;\n",
        "/* real block comment\n",
        "   continued */\n",
        "// real line comment\n",
        "int tail = 4;\n",
    );
    let stripped = strip_c_comments(src);
    let live = stripped.lines().filter(|ln| !ln.trim().is_empty()).count();
    assert_eq!(live, 8, "stripped={stripped:?}");
}

#[test]
fn cfg_test_quote_span_isolated() {
    let src = concat!(
        "// SPDX-License-Identifier: MIT\n",
        "pub const QUOTE: char = '\"';\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    #[test]\n",
        "    fn quote_matches() { assert_eq!(super::QUOTE, '\"'); }\n",
        "}\n",
        "pub const OPEN: &str = \"/*\";\n",
        "pub fn live() -> u32 { let _ = ([1]); 42 }\n",
    );
    let (_, prod, excl) = count_rust_prod_sloc(src, "quote_span.rs").expect("parse ok");
    assert_eq!((prod, excl), (3, 5));
}

#[test]
fn sloc_rejects_bad_and_sneaky_cfg() {
    for (name, bad) in [
        (
            "unbalanced-open",
            "#[cfg(test)]\nmod tests {\n fn f() { let x = 1;\n}\n",
        ),
        ("extra-close", "#[cfg(test)]\nmod tests {}\n}\n"),
        (
            "unclosed-str",
            "#[cfg(test)]\nmod tests {}\nconst S: &str = \"unclosed;\n",
        ),
        (
            "unclosed-raw",
            "#[cfg(test)]\nmod tests {}\nconst S: &str = r#\"unclosed;\n",
        ),
        ("unclosed-cmt", "#[cfg(test)]\nmod tests {}\n/* unclosed\n"),
        (
            "cross-pk",
            "#[cfg(test)]\nmod tests { fn f() { let _ = ([)]; } }\n",
        ),
        (
            "cross-bp",
            "#[cfg(test)]\nmod tests { fn f() { let _ = {(}); } }\n",
        ),
        ("unclosed-paren", "#[cfg(test)]\nmod tests {}\nfn f(\n"),
    ] {
        let err = count_rust_prod_sloc(bad, name).expect_err(name);
        assert!(err.contains("anti-magic[sloc-parse]"), "{name}: {err}");
    }
    for (name, sneaky) in [
        (
            "raw-allow",
            "#[r#allow]\n#[cfg(test)]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
        (
            "cfg-not",
            "#[cfg(not(test))]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
        (
            "cfg-any",
            "#[cfg(any(test, feature = \"prod\"))]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
        ("cfg-fn", "#[cfg(test)]\nfn huge() { let _ = 1; }\n"),
        (
            "mixed-cfg",
            "#[cfg(test)]\n#[cfg(not(test))]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
        (
            "macro-paren",
            "unwrap_mod!(#[cfg(test)] mod p { pub fn x() -> u32 { 1 } });\n",
        ),
        (
            "macro-brace",
            "unwrap_mod! { #[cfg(test)] mod p { pub fn x() -> u32 { 1 } } }\n",
        ),
        (
            "macro-bracket",
            "unwrap_mod![#[cfg(test)] mod p { pub fn x() -> u32 { 1 } }];\n",
        ),
        (
            "custom-attr",
            "#[custom_attr]\n#[cfg(test)]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
        (
            "qual-allow",
            "#[evil::allow]\n#[cfg(test)]\nmod prod { pub fn x() -> u32 { 1 } }\n",
        ),
    ] {
        let (_, prod, excl) = count_rust_prod_sloc(sneaky, name).expect(name);
        assert!(prod > 0 && excl == 0, "{name}: prod={prod} excl={excl}");
    }
}

#[test]
fn rust_test_naming_rules() {
    let ok_src = concat!(
        "// #[test] fn adversarial_catches_index() {}\n",
        "const DOC: &str = \"#[test] fn smoke() {}\";\n",
        "#[test]\n#[should_panic(expected = \"missing [0]\")]\nfn parser_rejects_empty() {}\n",
        "#[test]\nfn caf\u{00e9}_parses() {}\n",
        "#[cfg_attr(all(test, unix), test)]\nfn unix_guard_passes() {}\n",
        "#[cfg_attr(all(test, unix), inline)]\nfn smoke() {}\n",
    );
    assert_eq!(
        check_rust_test_names(ok_src, "ok.rs").expect("parse ok"),
        Vec::<String>::new()
    );
    for (src, tag) in [
        (
            "#[test]\nfn this_rust_test_name_exceeds_forty_one_chr() {}\n",
            "too-long",
        ),
        (
            "#[test]\nfn adversarial_catches_foo() {}\n",
            "banned-pattern",
        ),
        (
            "#[test]\nfn r#adversarial_catches_foo() {}\n",
            "banned-pattern",
        ),
        (
            "#[test]\n#[should_panic(expected = \"missing [0]\")]\nfn adversarial_catches_index() {}\n",
            "banned-pattern",
        ),
        ("#[test]\nfn smoke() {}\n", "too-short"),
        (
            "#[test]\nfn adversarial_catches_caf\u{00e9}() {}\n",
            "banned-pattern",
        ),
        (
            "#[test]\nfn caf\u{00e9}_parser_name_exceeds_forty_one_chars_x() {}\n",
            "too-long",
        ),
        (
            "#[cfg_attr(all(test, unix), test)]\nfn adversarial_catches_index() {}\n",
            "banned-pattern",
        ),
        (
            "#[test]\nfn parser_cafe\u{0301}_and_empty_and_invalid() {}\n",
            "banned-pattern",
        ),
        (
            "#[r#test]\nfn adversarial_catches_index() {}\n",
            "banned-pattern",
        ),
        (
            "#[cfg_attr(all(test, unix), r#test)]\nfn adversarial_catches_index() {}\n",
            "banned-pattern",
        ),
    ] {
        let errs = check_rust_test_names(src, "bad.rs").expect("parse ok");
        assert!(
            errs.iter().any(|e| e.contains(tag)),
            "{src:?}: got {errs:?}"
        );
    }
    // Verify `walk_rs` scans nested `src/target/` directories (never skipped like Cargo's top-level target/).
    struct CleanupDir {
        dir: PathBuf,
        created_parent: Option<PathBuf>,
    }
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
            if let Some(parent) = &self.created_parent {
                let _ = fs::remove_dir(parent);
            }
        }
    }
    let parent = std::env::var_os("CARGO_TARGET_DIR")
        .or_else(|| std::env::var_os("TMPDIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .ancestors()
                .nth(2)
                .expect("repo root")
                .join("target")
        });
    let created_parent = (!parent.exists()).then(|| parent.clone());
    let base = parent.join(format!("gov_walk_target_{}", std::process::id()));
    let _guard = CleanupDir {
        dir: base.clone(),
        created_parent,
    };
    let nested = base.join("crates/v16-codegen/src/target");
    fs::create_dir_all(&nested).expect("mkdir nested target");
    let bad_rs = nested.join("mod.rs");
    fs::write(
        &bad_rs,
        "// SPDX-License-Identifier: MIT\n#[test]\nfn smoke() {}\n",
    )
    .expect("write");
    let mut found = Vec::new();
    walk_rs(&base.join("crates/v16-codegen"), &base, &mut found);
    assert_eq!(
        found.len(),
        1,
        "walk_rs skipped nested src/target/mod.rs: {found:?}"
    );
}

#[test]
fn workspace_ast_and_cargo_dag_governance() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repo root");
    let read = |p: PathBuf| fs::read_to_string(p).expect("read file");
    let ratchet = read(root.join("bench/ratchet.json"));
    let mut errors = audit_cargo_toml(None, "Cargo.toml", &read(root.join("Cargo.toml")));
    let mut unsafe_by_crate: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_forbid = BTreeSet::new();
    let mut all_rs: Vec<(String, String)> = Vec::new();

    for cdir in sorted_dir(&root.join("crates")) {
        if !cdir.is_dir() {
            continue;
        }
        let krate = cdir.file_name().unwrap().to_string_lossy().into_owned();
        let mut files = Vec::new();
        walk_rs(&cdir.join("src"), root, &mut files);
        for (rel, path) in files {
            if FORBID_UNSAFE_FILES.contains(&rel.as_str()) {
                seen_forbid.insert(rel.clone());
            }
            let src = read(path);
            let audit = audit_rust_source(&rel, &src);
            errors.extend(audit.errors);
            errors.extend(audit_unsafe_safety_comments(&rel, &src));
            *unsafe_by_crate.entry(krate.clone()).or_insert(0) += audit.prod_unsafe_count;
            all_rs.push((rel, src));
        }
        let manifest = cdir.join("Cargo.toml");
        if manifest.is_file() {
            let rel = format!("crates/{krate}/Cargo.toml");
            errors.extend(audit_cargo_toml(Some(&krate), &rel, &read(manifest)));
        }
    }
    let rs_refs: Vec<(&str, &str)> = all_rs
        .iter()
        .map(|(r, s)| (r.as_str(), s.as_str()))
        .collect();
    let (seen_val_type, seen_sig_key, ortho_errs) = audit_orthogonality_types(&rs_refs);
    if !seen_val_type {
        errors.push("missing `enum ValType` in workspace crates".to_owned());
    }
    if !seen_sig_key {
        errors.push("missing `SigKey` in workspace crates".to_owned());
    }
    errors.extend(ortho_errs);
    for &req in FORBID_UNSAFE_FILES {
        if !seen_forbid.contains(req) {
            errors.push(format!("{req}: missing #![forbid(unsafe_code)] file"));
        }
    }
    let budgets = [
        ("v16-codepool", "max_unsafe_codepool"),
        ("v16-py", "max_unsafe_py"),
    ];
    for (krate, key) in budgets {
        let n = *unsafe_by_crate.get(krate).unwrap_or(&0);
        let lim = ratchet_u64(&ratchet, key);
        if n > lim {
            errors.push(format!("{krate}: production unsafe count {n} > {lim}"));
        }
    }
    assert!(
        errors.is_empty(),
        "governance violations ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn define_ops_count_and_names() {
    macro_rules! ops {
        ($($cat:ident / $eff:ident : [$($n:ident),*]);* $(;)?) => {
            v16_macros::define_ops! { $($($n {}, category: $cat, effect: $eff;)*)* }
        };
    }
    mod one_op {
        v16_macros::define_ops! { OnlyOp { val: u64 }, category: ScalarAlgebra, effect: Pure; }
    }
    assert_eq!(one_op::PRIM_OP_COUNT, 1);
    assert_eq!(one_op::PRIM_OP_NAMES, &["OnlyOp"]);

    mod max_ops {
        ops! {
            ScalarAlgebra/Pure: [Op01, Op02, Op03, Op04, Op05, Op06, Op07, Op08];
            Speculation/MayDeopt: [Op09, Op10, Op11, Op12];
            Memory/MemWrite: [Op13, Op14, Op15, Op16];
            Ownership/MayRunPython: [Op17, Op18, Op19, Op20];
            Control/Pure: [Op21, Op22, Op23, Op24];
            Stream/Pure: [Op25, Op26, Op27, Op28, Op29, Op30, Op31, Op32];
        }
    }
    assert_eq!(max_ops::PRIM_OP_COUNT, 32);
    assert_eq!(max_ops::PRIM_OP_NAMES.len(), 32);
}

#[test]
fn rejects_cfg_target_arch_and_attr() {
    let audit = audit_py(concat!(
        "fn sneak() -> u32 { match cfg!(target_arch = \"aarch64\") { true => 1, false => 2 } }\n",
        "#[cfg(target_arch = \"x86_64\")] fn bad_attr() {}\n",
    ));
    assert_hit(&audit, "cfg!(...target_arch...)");
    assert_hit(&audit, "#[cfg(...target_arch...)]");
}

#[test]
fn rejects_bare_unsafe_extern() {
    let audit = audit_py("unsafe extern { fn _PyEval_EvalFrameDefault(); }");
    assert_hit(&audit, "extern { ... }");
    assert_eq!(audit.prod_unsafe_count, 1);
}

#[test]
fn rejects_unguarded_extern_c() {
    assert_hit(
        &audit_py(r#"extern "C" fn cb() -> i32 { 0 }"#),
        "extern \"C\" fn `cb`",
    );
    let partial =
        r#"extern "C-unwind" fn partial_cb() -> i32 { let _x = 1; ffi_guard!(0, { 42 }) }"#;
    assert_hit(&audit_py(partial), "partial_cb");
    assert_clean(&audit_py(
        r#"extern "C" fn ok_cb() -> i32 { ffi_guard_no_err!(0, { 1 }) }"#,
    ));
}

#[test]
fn rejects_forbidden_allow_attrs() {
    let audit = audit_py(concat!(
        "#[allow(unsafe_code)] fn a() {}\n",
        "#[allow(clippy::undocumented_unsafe_blocks)] fn b() {}\n",
        "#[allow(clippy::disallowed_types)] fn c() {}\n",
        "#[allow(clippy::disallowed_methods, reason = \"sneak\")] fn d() {}\n",
        "#[cfg_attr(all(), allow(unsafe_code))] fn e() {}\n",
    ));
    assert_eq!(audit.errors.len(), 5, "errors: {:?}", audit.errors);
    let wx = r#"#[allow(clippy::disallowed_methods, reason = "sole W^X")] fn seal() {}"#;
    assert_clean(&audit_rust_source("crates/v16-codepool/src/os_wx.rs", wx));
}

#[test]
fn rejects_rustfmt_skip() {
    let audit = audit_py(concat!(
        "#![rustfmt::skip]\n",
        "#[rustfmt::skip] fn a() {}\n",
        "#[::rustfmt::skip] fn b() {}\n",
        "#[cfg_attr(all(), rustfmt::skip)] fn c() {}\n",
        "#[cfg_attr(all(), inline, rustfmt::skip)] fn d() {}\n",
        "#[cfg_attr(all(), cfg_attr(all(), rustfmt::skip))] fn e() {}\n",
        "#[cfg_attr(all(), unsafe(no_mangle), rustfmt::skip)] fn f() {}\n",
        "fn g() { #[rustfmt::skip] let _x = 1; }\n",
        "#[cfg(test)] mod t { #[rustfmt::skip] fn h() {} }\n",
    ));
    assert_eq!(audit.errors.len(), 9, "errors: {:?}", audit.errors);
    assert!(audit.errors.iter().all(|e| e.contains("rustfmt::skip")));
}

#[test]
fn rejects_oncelock_and_raw_ptrs() {
    let audit = audit_py(concat!(
        "static RAW: usize = foo.as_ptr() as usize;\n",
        "static LAZY: LazyLock<usize> = LazyLock::new(|| bar.as_ptr().addr());\n",
        "fn l1(o: &D) { C.get_or_init(|| o.as_ptr() as usize); }\n",
        "fn l2(p: *mut PyObject) { C.get_or_init(|| p as usize); }\n",
        "fn l3(x: &u8) { C.get_or_init(|| x as *const u8 as usize); }\n",
        "fn l4(o: &D) { C.get_or_init(|| { let p = o.as_ptr(); p as usize }); }\n",
    ));
    assert_eq!(audit.errors.len(), 6, "errors: {:?}", audit.errors);
}

#[test]
fn rejects_static_mut_and_forbid() {
    let src = concat!(
        "#[proc_macro] pub fn v16_bad(_: TokenStream) -> TokenStream { todo!() }\n",
        "static mut G: u64 = 0;\n",
        "pub enum PrimOp { A }\n",
    );
    let audit = audit_rust_source("crates/v16-macros/src/lib.rs", src);
    assert_hit(&audit, "forbid(unsafe_code)");
    assert_hit(&audit, "v16_bad");
    assert_hit(&audit, "static mut G");
    assert_hit(&audit, "manual `enum PrimOp`");
}

#[test]
fn rejects_cargo_dag_and_panic() {
    let bad = "[dependencies]\npy = { package = \"pyo3\", version = \"0.30\" }\nlibc = \"0.2\"\n[profile.release]\npanic = \"abort\"\n";
    let errs = audit_cargo_toml(Some("v16-ir"), "crates/v16-ir/Cargo.toml", bad);
    assert_eq!(errs.len(), 3, "errors: {errs:?}");
}

#[test]
fn counts_non_test_unsafe_only() {
    let src = concat!(
        "#[cfg(not(test))] fn prod() { unsafe {} }\n",
        "#[cfg(test)] mod t { #[cfg(target_arch = \"x86_64\")] fn f() { unsafe extern \"C\" { fn u(); } unsafe { u(); } } }\n",
    );
    let audit = audit_rust_source("crates/v16-codepool/src/lib.rs", src);
    assert_clean(&audit);
    assert_eq!(audit.prod_unsafe_count, 1);
}

#[test]
fn rejects_undocumented_unsafe() {
    let bad = concat!(
        "#[cfg(target_os = \"macos\")]\n",
        "fn darwin_undoc() { unsafe { foo(); } }\n",
        "#[cfg(target_arch = \"aarch64\")]\n",
        "fn arm_undoc() {\n    unsafe {\n        bar();\n    }\n}\n",
        "#[cfg(target_os = \"macos\")]\n",
        "fn attr_between_safety_and_unsafe() {\n",
        "    // SAFETY: separated by allow attribute (fails macOS clippy)\n",
        "    #[allow(clippy::disallowed_methods, reason = \"x\")]\n",
        "    let _p = unsafe { mmap() };\n",
        "}\n",
        "fn block_comment_bypass() {\n",
        "    let _ = /* SAFETY: fake */ unsafe { foo() };\n",
        "}\n",
        "fn string_literal_bypass() {\n",
        "    let _ = \"SAFETY:\"; unsafe { foo() }\n",
        "}\n",
        "#[cfg(target_os = \"macos\")]\n",
        "unsafe impl Send for Foo {}\n",
        "#[cfg(target_arch = \"aarch64\")]\n",
        "pub unsafe fn undoc_fn() {}\n",
        "pub unsafe extern \"C\" fn undoc_extern_fn() {}\n",
    );
    let errs = audit_unsafe_safety_comments("crates/v16-codepool/src/os_wx.rs", bad);
    assert_eq!(
        errs.len(),
        8,
        "expected 8 undocumented unsafe errors: {errs:?}"
    );

    let good = concat!(
        "#[cfg(target_os = \"macos\")]\n",
        "fn darwin_ok() {\n",
        "    // SAFETY: documented directly above unsafe block\n",
        "    let _p = unsafe {\n",
        "        #[allow(clippy::disallowed_methods, reason = \"sole MAP_JIT site\")]\n",
        "        let q = mmap();\n",
        "        q\n",
        "    };\n",
        "    let _s = \"unsafe { not_code }\";\n",
        "}\n",
        "// SAFETY: immutable RX mapping\n",
        "unsafe impl Send for Foo {}\n",
        "/// # Safety\n",
        "/// Caller ensures pointer is valid.\n",
        "pub unsafe fn doc_fn() {}\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    fn test_only() { unsafe { foo(); } }\n",
        "    unsafe impl Sync for Foo {}\n",
        "}\n",
    );
    let ok_errs = audit_unsafe_safety_comments("crates/v16-codepool/src/os_wx.rs", good);
    assert!(ok_errs.is_empty(), "unexpected errors: {ok_errs:?}");
}

#[test]
fn rejects_valtype_bloat_and_format_matrix() {
    let bloated = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj, T5, T6, T7, T8, T9 }\n",
        "pub struct SigKey(pub u64);\n",
    );
    let (_, _, errs) = audit_orthogonality_types(&[("crates/v16-ir/src/rep.rs", bloated)]);
    assert!(
        errs.iter().any(|e| e.contains("9 variants > 8")),
        "expected ValType > 8 cap error: {errs:?}"
    );

    let cross_val = concat!(
        "pub enum ValType { I64, F64, Bool, MvF64, MemViewF32, ListF64 }\n",
        "pub struct SigKey(pub u64);\n",
    );
    let (_, _, errs) = audit_orthogonality_types(&[("crates/v16-ir/src/rep.rs", cross_val)]);
    assert_eq!(
        errs.len(),
        3,
        "expected 3 Format×Width errors on ValType: {errs:?}"
    );

    let indirect_sig = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub enum ArgKind { ScalarI64, MvF64, ListF64 }\n",
        "pub struct SigKey { pub args: [ArgKind; 4] }\n",
    );
    let (_, _, errs) =
        audit_orthogonality_types(&[("crates/v16-py/src/dispatch.rs", indirect_sig)]);
    assert_eq!(
        errs.len(),
        2,
        "expected 2 indirect SigKey Format×Width errors: {errs:?}"
    );

    let clean = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub struct SigKey { pub tags: u64, pub shape_hash: u64 }\n",
    );
    let (seen_v, seen_s, errs) = audit_orthogonality_types(&[("crates/v16-ir/src/rep.rs", clean)]);
    assert!(
        seen_v && seen_s && errs.is_empty(),
        "unexpected errors: {errs:?}"
    );

    // (a) type Alias = ArgKind chased transitively from SigKey
    let alias_sig = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub enum RawKind { ScalarI64, MvF64 }\n",
        "pub type AliasA = RawKind;\n",
        "pub type AliasB = AliasA;\n",
        "pub struct SigKey { pub k: AliasB }\n",
    );
    let (_, _, errs) = audit_orthogonality_types(&[("crates/v16-py/src/dispatch.rs", alias_sig)]);
    assert!(
        errs.iter()
            .any(|e| e.contains("[cross-product]") && e.contains("MvF64")),
        "expected alias-resolved cross-product error: {errs:?}"
    );

    // (b) inline mod recursion
    let inline_mod = concat!(
        "pub mod inner {\n",
        "    pub enum ValType { A, B, C, D, E, F, G, H, I }\n",
        "}\n",
        "pub struct SigKey(pub u64);\n",
    );
    let (seen_v, _, errs) = audit_orthogonality_types(&[("crates/v16-ir/src/lib.rs", inline_mod)]);
    assert!(
        seen_v
            && errs
                .iter()
                .any(|e| e.contains("[basis-cap]") && e.contains("9 variants > 8")),
        "expected inline mod ValType cap error: seen_v={seen_v} errs={errs:?}"
    );

    // (c) cross-file same-name enum collision must NOT overwrite or false-positive
    let file_a = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub enum ArgKind { OkInt, OkFloat }\n",
        "pub struct SigKey { pub a: ArgKind }\n",
    );
    let file_b = "pub enum ArgKind { MvF64, ListF64 }\n";
    let (_, _, errs) = audit_orthogonality_types(&[
        ("crates/v16-py/src/a.rs", file_a),
        ("crates/v16-py/src/b.rs", file_b),
    ]);
    assert!(
        errs.is_empty(),
        "unrelated same-name enum in another file caused false positive: {errs:?}"
    );

    // (d) define_ops! Format×Width / Op×Type cross-product rejection
    let bad_ops = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub struct SigKey(pub u64);\n",
        "define_ops! {\n",
        "    Param { idx: u16 }, category: ScalarAlgebra, effect: Pure;\n",
        "    MvF64 {}, category: Memory, effect: Pure;\n",
        "    AddI64Ovf {}, category: ScalarAlgebra, effect: MayDeopt;\n",
        "}\n",
    );
    let (_, _, errs) = audit_orthogonality_types(&[("crates/v16-ir/src/op.rs", bad_ops)]);
    assert_eq!(
        errs.len(),
        2,
        "expected 2 define_ops! cross-product errors: {errs:?}"
    );

    // (e) cross-file `crate::types::ArgKind` resolution with canonical file mod paths
    let lib_rs = concat!(
        "pub enum ValType { I64, F64, Bool, PyObj }\n",
        "pub struct SigKey { pub a: crate::types::ArgKind }\n",
    );
    let types_rs = "pub enum ArgKind { V1, V2, V3, V4, V5, V6, V7, V8, V9 }\n";
    let (_, _, errs) = audit_orthogonality_types(&[
        ("crates/v16-py/src/lib.rs", lib_rs),
        ("crates/v16-py/src/types.rs", types_rs),
    ]);
    assert!(
        errs.iter().any(|e| e.contains("[basis-cap]")
            && e.contains("types::ArgKind")
            && e.contains("9 variants > 8")),
        "expected cross-file crate::types::ArgKind basis-cap error: {errs:?}"
    );

    let foo_bar_rs = "pub enum SubKind { MvF64 }\n";
    let foo_mod_rs = "pub struct SigKey { pub s: self::bar::SubKind }\n";
    let (_, _, errs) = audit_orthogonality_types(&[
        (
            "crates/v16-ir/src/rep.rs",
            "pub enum ValType { I64, F64, Bool }\n",
        ),
        ("crates/v16-py/src/foo/mod.rs", foo_mod_rs),
        ("crates/v16-py/src/foo/bar.rs", foo_bar_rs),
    ]);
    assert!(
        errs.iter()
            .any(|e| e.contains("[cross-product]") && e.contains("foo::bar::SubKind::MvF64")),
        "expected self::bar::SubKind cross-product error: {errs:?}"
    );
}
