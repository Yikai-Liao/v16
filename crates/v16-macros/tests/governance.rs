// SPDX-License-Identifier: MIT
//! Structural `syn = "3"` AST and Cargo-DAG governance authority.
//!
//! Enforces Rust crate boundaries, `unsafe` budgets, FFI containment, `ffi_guard!` coverage,
//! `target_arch` confinement, macro hygiene, and static-cache pointer safety in `< 10 ms`.

#![cfg(not(miri))]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
use syn::visit::{self, Visit};
use syn::{
    AttrStyle, Attribute, Block, Expr, ExprCast, ExprMethodCall, FnArg, ImplItemFn, Item,
    ItemEnum, ItemFn, ItemForeignMod, ItemImpl, ItemMacro, ItemMod, ItemStatic, ItemTrait, Local,
    Macro, Meta, Pat, Path as SynPath, Safety, Signature, StaticMutability, Stmt, TraitItemFn,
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

const ALWAYS_BANNED_ALLOWS: &[&str] = &[
    "unsafe_code",
    "clippy::undocumented_unsafe_blocks",
    "clippy::disallowed_types",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn collect_rs_files(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|ent| ent.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_rs_files(&path, root, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let rel = path
                .strip_prefix(root)
                .expect("under root")
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn collect_crate_src_files(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut crate_dirs: Vec<PathBuf> = fs::read_dir(root.join("crates"))
        .expect("read crates/")
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();
    for cdir in crate_dirs {
        collect_rs_files(&cdir.join("src"), root, &mut out);
    }
    out
}

fn crate_of_rel(rel: &str) -> Option<&str> {
    let rest = rel.strip_prefix("crates/")?;
    rest.split('/').next()
}

fn syn_path_str(path: &SynPath) -> String {
    path.segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect::<Vec<_>>()
        .join("::")
}

fn token_stream_contains_ident(ts: TokenStream, target: &str) -> bool {
    for tt in ts {
        match tt {
            TokenTree::Ident(id) => {
                if id == target {
                    return true;
                }
            }
            TokenTree::Group(g) => {
                if token_stream_contains_ident(g.stream(), target) {
                    return true;
                }
            }
            TokenTree::Punct(_) | TokenTree::Literal(_) => {}
        }
    }
    false
}

/// Returns true for `#[cfg(test)]` or `#[cfg(all(test, ...))]` (never `#[cfg(not(test))]`).
fn is_cfg_test_attr(attr: &Attribute) -> bool {
    if !attr.path().is_ident("cfg") {
        return false;
    }
    let Meta::List(list) = &attr.meta else {
        return false;
    };
    cfg_tokens_require_test(list.tokens.clone())
}

fn cfg_tokens_require_test(tokens: TokenStream) -> bool {
    let mut found = false;
    let parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("test") && meta.input.is_empty() {
            found = true;
            return Ok(());
        }
        if meta.path.is_ident("all") {
            let content;
            syn::parenthesized!(content in meta.input);
            if cfg_tokens_require_test(content.parse()?) {
                found = true;
            }
            return Ok(());
        }
        // Consume any remaining meta arguments cleanly without skipping `not(test)`.
        if meta.input.peek(syn::token::Paren) {
            let content;
            syn::parenthesized!(content in meta.input);
            let _: TokenStream = content.parse()?;
        } else if meta.input.peek(syn::Token![=]) {
            let _: syn::Token![=] = meta.input.parse()?;
            let _: syn::Lit = meta.input.parse()?;
        }
        Ok(())
    });
    let _ = syn::parse::Parser::parse2(parser, tokens);
    found
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(is_cfg_test_attr)
}

fn has_forbid_unsafe_code(file: &syn::File) -> bool {
    for attr in &file.attrs {
        if !matches!(attr.style, AttrStyle::Inner(_)) {
            continue;
        }
        let Some(last) = attr.path().segments.last() else {
            continue;
        };
        if last.ident != "forbid" {
            continue;
        }
        let mut ok = false;
        let _ = attr.parse_nested_meta(|meta| {
            let name = syn_path_str(&meta.path);
            let norm = name.strip_prefix("rust::").unwrap_or(&name);
            if norm == "unsafe_code" {
                ok = true;
            }
            if meta.input.peek(syn::Token![=]) {
                let _ = meta.value()?.parse::<syn::Lit>()?;
            }
            Ok(())
        });
        if ok {
            return true;
        }
    }
    false
}

fn is_c_abi(sig: &Signature) -> bool {
    let Some(abi) = &sig.abi else {
        return false;
    };
    match &abi.name {
        None => true, // bare `extern fn` defaults to C ABI
        Some(lit) => matches!(lit.value().as_str(), "C" | "C-unwind"),
    }
}

fn body_wrapped_in_ffi_guard(block: &Block) -> bool {
    if block.stmts.len() != 1 {
        return false;
    }
    let mac = match &block.stmts[0] {
        Stmt::Macro(sm) => &sm.mac,
        Stmt::Expr(Expr::Macro(em), _) => &em.mac,
        Stmt::Local(_) | Stmt::Item(_) | Stmt::Expr(_, _) => return false,
    };
    mac.path
        .segments
        .last()
        .is_some_and(|s| s.ident == "ffi_guard" || s.ident == "ffi_guard_no_err")
}

fn is_int_type(ty: &Type) -> bool {
    if let Type::Path(tp) = ty
        && let Some(seg) = tp.path.segments.last()
    {
        return matches!(
            seg.ident.to_string().as_str(),
            "usize" | "u64" | "isize" | "i64" | "u128" | "i128"
        );
    }
    false
}

fn is_raw_ptr_type(ty: &Type) -> bool {
    matches!(ty, Type::Ptr(_))
}

fn expr_casts_to_raw_ptr(expr: &Expr) -> bool {
    if let Expr::Cast(c) = expr {
        return is_raw_ptr_type(&c.ty) || expr_casts_to_raw_ptr(&c.expr);
    }
    if let Expr::Paren(p) = expr {
        return expr_casts_to_raw_ptr(&p.expr);
    }
    if let Expr::Group(g) = expr {
        return expr_casts_to_raw_ptr(&g.expr);
    }
    false
}

fn expr_is_ident_in(expr: &Expr, vars: &BTreeSet<String>) -> Option<String> {
    if let Expr::Path(ep) = expr
        && ep.qself.is_none()
        && let Some(id) = ep.path.get_ident()
    {
        let s = id.to_string();
        if vars.contains(&s) {
            return Some(s);
        }
    }
    if let Expr::Paren(p) = expr {
        return expr_is_ident_in(&p.expr, vars);
    }
    None
}

fn expr_calls_as_ptr(expr: &Expr) -> bool {
    if let Expr::MethodCall(mc) = expr {
        return matches!(mc.method.to_string().as_str(), "as_ptr" | "as_mut_ptr");
    }
    if let Expr::Call(call) = expr
        && let Expr::Path(ep) = &*call.func
        && let Some(seg) = ep.path.segments.last()
    {
        return matches!(seg.ident.to_string().as_str(), "as_ptr" | "as_mut_ptr");
    }
    if let Expr::Paren(p) = expr {
        return expr_calls_as_ptr(&p.expr);
    }
    false
}

fn pat_ident_name(pat: &Pat) -> Option<String> {
    if let Pat::Ident(pi) = pat {
        return Some(pi.ident.to_string());
    }
    if let Pat::Type(pt) = pat {
        return pat_ident_name(&pt.pat);
    }
    None
}

fn collect_raw_ptr_params(sig: &Signature) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    for arg in &sig.inputs {
        if let FnArg::Typed(pt) = arg
            && is_raw_ptr_type(&pt.ty)
            && let Some(name) = pat_ident_name(&pt.pat)
        {
            vars.insert(name);
        }
    }
    vars
}

#[derive(Default)]
struct FileAudit {
    prod_unsafe_count: usize,
    errors: Vec<String>,
}

struct AstAuditor<'a> {
    rel: &'a str,
    is_v16_py: bool,
    is_v16_macros: bool,
    in_test: bool,
    in_static_or_lock_init: usize,
    raw_ptr_vars: Vec<BTreeSet<String>>,
    out: FileAudit,
}

impl<'a> AstAuditor<'a> {
    fn new(rel: &'a str) -> Self {
        Self {
            rel,
            is_v16_py: rel.starts_with("crates/v16-py/src/"),
            is_v16_macros: rel.starts_with("crates/v16-macros/src/"),
            in_test: false,
            in_static_or_lock_init: 0,
            raw_ptr_vars: vec![BTreeSet::new()],
            out: FileAudit::default(),
        }
    }

    fn err(&mut self, msg: impl Into<String>) {
        self.out.errors.push(format!("{}: {}", self.rel, msg.into()));
    }

    fn check_banned_allow(&mut self, attr_name: &str, lint: &str) {
        let norm = lint.strip_prefix("rust::").unwrap_or(lint);
        if ALWAYS_BANNED_ALLOWS.contains(&norm) {
            self.err(format!("forbidden `#[{attr_name}({lint})]`"));
        } else if norm == "clippy::disallowed_methods"
            && !DISALLOWED_METHODS_ALLOWLIST.contains(&self.rel)
        {
            self.err(format!(
                "forbidden `#[{attr_name}({lint})]` outside {:?}",
                DISALLOWED_METHODS_ALLOWLIST
            ));
        }
    }

    fn check_cfg_attr_allows(&mut self, tokens: TokenStream) {
        let tts: Vec<TokenTree> = tokens.into_iter().collect();
        for w in tts.windows(2) {
            if let [TokenTree::Ident(id), TokenTree::Group(g)] = w {
                let name = id.to_string();
                if name == "allow" || name == "expect" {
                    let mut lints = Vec::new();
                    let parser = syn::meta::parser(|meta| {
                        if meta.path.is_ident("reason") {
                            if meta.input.peek(syn::Token![=]) {
                                let _ = meta.value()?.parse::<syn::Lit>()?;
                            }
                            return Ok(());
                        }
                        lints.push(syn_path_str(&meta.path));
                        if meta.input.peek(syn::Token![=]) {
                            let _ = meta.value()?.parse::<syn::Lit>()?;
                        }
                        Ok(())
                    });
                    let _ = syn::parse::Parser::parse2(parser, g.stream());
                    for lint in lints {
                        self.check_banned_allow(&name, &lint);
                    }
                }
            }
        }
    }

    fn check_ffi_fn(&mut self, sig: &Signature, block: &Block) {
        if self.is_v16_py && !self.in_test && is_c_abi(sig) && !body_wrapped_in_ffi_guard(block) {
            self.err(format!(
                "extern \"C\" fn `{}` must wrap its entire body in `ffi_guard!` or `ffi_guard_no_err!`",
                sig.ident
            ));
        }
    }
}

impl<'ast> Visit<'ast> for AstAuditor<'_> {
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        let Some(last) = attr.path().segments.last() else {
            return;
        };
        let attr_name = last.ident.to_string();

        // Rule (c): Ban #[allow(...)] / #[expect(...)] for critical safety lints (incl. inside cfg_attr).
        if attr_name == "allow" || attr_name == "expect" {
            let mut found_lints = Vec::new();
            let _ = attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("reason") {
                    if meta.input.peek(syn::Token![=]) {
                        let _ = meta.value()?.parse::<syn::Lit>()?;
                    }
                    return Ok(());
                }
                found_lints.push(syn_path_str(&meta.path));
                if meta.input.peek(syn::Token![=]) {
                    let _ = meta.value()?.parse::<syn::Lit>()?;
                }
                Ok(())
            });
            for lint in found_lints {
                self.check_banned_allow(&attr_name, &lint);
            }
        } else if attr_name == "cfg_attr"
            && let Meta::List(list) = &attr.meta
        {
            self.check_cfg_attr_allows(list.tokens.clone());
        }

        // Rule (f): Ban #[cfg(...target_arch...)] / #[cfg_attr(...target_arch...)] outside allowlist.
        if !self.in_test
            && (attr_name == "cfg" || attr_name == "cfg_attr")
            && !TARGET_ARCH_CFG_ALLOWLIST.contains(&self.rel)
            && let Meta::List(list) = &attr.meta
            && token_stream_contains_ident(list.tokens.clone(), "target_arch")
        {
            self.err(format!(
                "forbidden `#[{attr_name}(...target_arch...)]` outside {:?}",
                TARGET_ARCH_CFG_ALLOWLIST
            ));
        }

        visit::visit_attribute(self, attr);
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        // Rule (f): `cfg!(...target_arch...)` forbidden everywhere in crates/*/src/.
        if mac.path.segments.last().is_some_and(|s| s.ident == "cfg")
            && token_stream_contains_ident(mac.tokens.clone(), "target_arch")
        {
            self.err("forbidden `cfg!(...target_arch...)` (use TargetArch::host() or allowed #[cfg])");
        }
        visit::visit_macro(self, mac);
    }

    fn visit_item(&mut self, item: &'ast Item) {
        let item_attrs: Option<&[Attribute]> = match item {
            Item::Const(i) => Some(&i.attrs),
            Item::Enum(i) => Some(&i.attrs),
            Item::ExternCrate(i) => Some(&i.attrs),
            Item::Fn(i) => Some(&i.attrs),
            Item::ForeignMod(i) => Some(&i.attrs),
            Item::Impl(i) => Some(&i.attrs),
            Item::Macro(i) => Some(&i.attrs),
            Item::Mod(i) => Some(&i.attrs),
            Item::Static(i) => Some(&i.attrs),
            Item::Struct(i) => Some(&i.attrs),
            Item::Trait(i) => Some(&i.attrs),
            Item::TraitAlias(i) => Some(&i.attrs),
            Item::Type(i) => Some(&i.attrs),
            Item::Union(i) => Some(&i.attrs),
            Item::Use(i) => Some(&i.attrs),
            Item::Verbatim(_) => None,
            _ => None,
        };
        let enters_test = item_attrs.is_some_and(has_cfg_test);
        let prev = self.in_test;
        if enters_test {
            self.in_test = true;
        }
        visit::visit_item(self, item);
        self.in_test = prev;
    }

    fn visit_item_mod(&mut self, i: &'ast ItemMod) {
        visit::visit_item_mod(self, i);
    }

    fn visit_item_static(&mut self, i: &'ast ItemStatic) {
        // Rule (b): Zero `static mut` anywhere in crates/*/src/.
        if matches!(i.mutability, StaticMutability::Mut(_)) {
            self.err(format!("forbidden `static mut {}`", i.ident));
        }
        for attr in &i.attrs {
            self.visit_attribute(attr);
        }
        self.visit_type(&i.ty);
        if self.is_v16_py && !self.in_test {
            self.in_static_or_lock_init += 1;
            self.visit_expr(&i.expr);
            self.in_static_or_lock_init -= 1;
        } else {
            self.visit_expr(&i.expr);
        }
    }

    fn visit_item_foreign_mod(&mut self, i: &'ast ItemForeignMod) {
        if !self.in_test {
            if i.unsafety.is_some() {
                self.out.prod_unsafe_count += 1;
            }
            // Rule (d): ForeignMod restricted strictly to island.rs, os_wx.rs, eh_frame.rs.
            if !FOREIGN_MOD_ALLOWLIST.contains(&self.rel) {
                self.err(format!(
                    "forbidden `extern {{ ... }}` block outside {:?}",
                    FOREIGN_MOD_ALLOWLIST
                ));
            }
        }
        visit::visit_item_foreign_mod(self, i);
    }

    fn visit_item_enum(&mut self, i: &'ast ItemEnum) {
        // Rule (g): Zero manual `enum PrimOp` outside `define_ops!`.
        if !self.in_test && i.ident == "PrimOp" {
            self.err("forbidden manual `enum PrimOp` (must be generated solely by `define_ops!`)");
        }
        visit::visit_item_enum(self, i);
    }

    fn visit_item_macro(&mut self, i: &'ast ItemMacro) {
        // Rule (g): Zero `v16_` macro_rules! names.
        if i.mac.path.segments.last().is_some_and(|s| s.ident == "macro_rules")
            && let Some(id) = &i.ident
            && id.to_string().starts_with("v16_")
        {
            self.err(format!("forbidden `v16_` prefix on `macro_rules! {id}`"));
        }
        visit::visit_item_macro(self, i);
    }

    fn visit_item_fn(&mut self, i: &'ast ItemFn) {
        if !self.in_test && matches!(i.sig.safety, Safety::Unsafe(_)) {
            self.out.prod_unsafe_count += 1;
        }
        // Rule (g): Zero `v16_` proc-macro names in crates/v16-macros/src/.
        if self.is_v16_macros {
            let is_proc_macro = i.attrs.iter().any(|a| {
                a.path().segments.last().is_some_and(|s| {
                    matches!(
                        s.ident.to_string().as_str(),
                        "proc_macro" | "proc_macro_derive" | "proc_macro_attribute"
                    )
                })
            });
            if is_proc_macro && i.sig.ident.to_string().starts_with("v16_") {
                self.err(format!("forbidden `v16_` prefix on proc-macro `{}`", i.sig.ident));
            }
        }
        // Rule (e): Mandatory ffi_guard! / ffi_guard_no_err! on extern "C" fn in v16-py.
        self.check_ffi_fn(&i.sig, &i.block);

        self.raw_ptr_vars.push(collect_raw_ptr_params(&i.sig));
        visit::visit_item_fn(self, i);
        self.raw_ptr_vars.pop();
    }

    fn visit_impl_item_fn(&mut self, i: &'ast ImplItemFn) {
        let prev = self.in_test;
        if has_cfg_test(&i.attrs) {
            self.in_test = true;
        }
        if !self.in_test && matches!(i.sig.safety, Safety::Unsafe(_)) {
            self.out.prod_unsafe_count += 1;
        }
        self.check_ffi_fn(&i.sig, &i.block);
        self.raw_ptr_vars.push(collect_raw_ptr_params(&i.sig));
        visit::visit_impl_item_fn(self, i);
        self.raw_ptr_vars.pop();
        self.in_test = prev;
    }

    fn visit_trait_item_fn(&mut self, i: &'ast TraitItemFn) {
        let prev = self.in_test;
        if has_cfg_test(&i.attrs) {
            self.in_test = true;
        }
        if !self.in_test && matches!(i.sig.safety, Safety::Unsafe(_)) {
            self.out.prod_unsafe_count += 1;
        }
        if let Some(block) = &i.default {
            self.check_ffi_fn(&i.sig, block);
        }
        visit::visit_trait_item_fn(self, i);
        self.in_test = prev;
    }

    fn visit_item_impl(&mut self, i: &'ast ItemImpl) {
        if !self.in_test && i.unsafety.is_some() {
            self.out.prod_unsafe_count += 1;
        }
        visit::visit_item_impl(self, i);
    }

    fn visit_item_trait(&mut self, i: &'ast ItemTrait) {
        if !self.in_test && i.unsafety.is_some() {
            self.out.prod_unsafe_count += 1;
        }
        visit::visit_item_trait(self, i);
    }

    fn visit_local(&mut self, local: &'ast Local) {
        // Track local raw-pointer / `.as_ptr()` bindings inside functions/closures.
        if let Some(name) = pat_ident_name(&local.pat) {
            let typed_ptr = matches!(&local.pat, Pat::Type(pt) if is_raw_ptr_type(&pt.ty));
            let init_ptr = local.init.as_ref().is_some_and(|init| {
                expr_calls_as_ptr(&init.expr) || expr_casts_to_raw_ptr(&init.expr)
            });
            if (typed_ptr || init_ptr)
                && let Some(scope) = self.raw_ptr_vars.last_mut()
            {
                scope.insert(name);
            }
        }
        visit::visit_local(self, local);
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        if let Expr::Unsafe(_) = expr
            && !self.in_test
        {
            self.out.prod_unsafe_count += 1;
        }
        // Detect `LazyLock::new(...)` / `OnceLock::from(...)` calls in v16-py.
        if self.is_v16_py
            && !self.in_test
            && let Expr::Call(call) = expr
            && let Expr::Path(ep) = &*call.func
        {
            let path_s = syn_path_str(&ep.path);
            if path_s.contains("OnceLock") || path_s.contains("LazyLock") {
                for attr in &call.attrs {
                    self.visit_attribute(attr);
                }
                self.visit_expr(&call.func);
                self.in_static_or_lock_init += 1;
                for arg in &call.args {
                    self.visit_expr(arg);
                }
                self.in_static_or_lock_init -= 1;
                return;
            }
        }
        visit::visit_expr(self, expr);
    }

    fn visit_expr_method_call(&mut self, mc: &'ast ExprMethodCall) {
        let method = mc.method.to_string();
        if self.is_v16_py && !self.in_test {
            if self.in_static_or_lock_init > 0
                && matches!(method.as_str(), "addr" | "expose_provenance" | "expose_addr")
            {
                self.err(format!(
                    "forbidden raw pointer `.{method}()` inside static / OnceLock / LazyLock initializer"
                ));
            }
            if matches!(method.as_str(), "get_or_init" | "get_or_try_init" | "set") {
                for attr in &mc.attrs {
                    self.visit_attribute(attr);
                }
                self.visit_expr(&mc.receiver);
                self.in_static_or_lock_init += 1;
                for arg in &mc.args {
                    self.visit_expr(arg);
                }
                self.in_static_or_lock_init -= 1;
                return;
            }
        }
        visit::visit_expr_method_call(self, mc);
    }

    fn visit_expr_cast(&mut self, cast: &'ast ExprCast) {
        // Rule (h): Ban raw pointer-to-integer casts in static / OnceLock / LazyLock initializers.
        if self.is_v16_py && !self.in_test && self.in_static_or_lock_init > 0 && is_int_type(&cast.ty)
        {
            let bad = expr_calls_as_ptr(&cast.expr)
                || expr_casts_to_raw_ptr(&cast.expr)
                || self
                    .raw_ptr_vars
                    .iter()
                    .rev()
                    .any(|scope| expr_is_ident_in(&cast.expr, scope).is_some());
            if bad {
                self.err(
                    "forbidden raw pointer-to-integer cast inside static / OnceLock / LazyLock initializer",
                );
            }
        }
        visit::visit_expr_cast(self, cast);
    }
}

fn audit_rust_source(rel: &str, src: &str) -> FileAudit {
    let file = syn::parse_file(src).unwrap_or_else(|e| panic!("syn failed to parse {rel}: {e}"));
    let mut auditor = AstAuditor::new(rel);
    if FORBID_UNSAFE_FILES.contains(&rel) && !has_forbid_unsafe_code(&file) {
        auditor.err("missing required `#![forbid(unsafe_code)]`");
    }
    auditor.visit_file(&file);
    auditor.out
}

/// Minimal structural JSON extractor for top-level integer keys in `bench/ratchet.json`.
fn parse_ratchet_u64(json_src: &str, key: &str) -> usize {
    let bytes = json_src.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;

    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let read_str = |idx: &mut usize| -> String {
        assert_eq!(bytes[*idx], b'"');
        *idx += 1;
        let mut s = String::new();
        while *idx < bytes.len() {
            let c = bytes[*idx];
            *idx += 1;
            if c == b'\\' && *idx < bytes.len() {
                s.push(bytes[*idx] as char);
                *idx += 1;
                continue;
            }
            if c == b'"' {
                break;
            }
            s.push(c as char);
        }
        s
    };

    while i < bytes.len() {
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let s = read_str(&mut i);
                skip_ws(&mut i);
                if depth == 1 && i < bytes.len() && bytes[i] == b':' {
                    i += 1;
                    skip_ws(&mut i);
                    if s == key {
                        let start = i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        let num = &json_src[start..i];
                        return num
                            .parse::<usize>()
                            .unwrap_or_else(|e| panic!("invalid integer for {key}: {num:?} ({e})"));
                    }
                }
            }
            _ => i += 1,
        }
    }
    panic!("missing top-level integer key `{key}` in bench/ratchet.json");
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_sq = false;
    let mut in_dq = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_dq && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_sq {
            in_dq = !in_dq;
        } else if ch == '\'' && !in_dq {
            in_sq = !in_sq;
        } else if ch == '#' && !in_sq && !in_dq {
            return &line[..idx];
        }
    }
    line
}

fn parse_cargo_deps_and_panic_abort(rel: &str, toml_src: &str) -> (BTreeSet<String>, Vec<String>) {
    let mut deps = BTreeSet::new();
    let mut errors = Vec::new();
    let mut section = String::new();

    for (line_idx, raw_line) in toml_src.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && !line.starts_with("[[") {
            section = line[1..line.len() - 1].trim().to_owned();
            // Handle dotted dependency table like `[dependencies.pyo3]` or `[target.'...'.dependencies.foo]`.
            let segs: Vec<&str> = section.split('.').map(str::trim).collect();
            for (pos, &seg) in segs.iter().enumerate() {
                if matches!(seg, "dependencies" | "dev-dependencies" | "build-dependencies")
                    && let Some(dep) = segs.get(pos + 1)
                {
                    deps.insert(dep.trim_matches(|c| c == '"' || c == '\'').to_owned());
                }
            }
            continue;
        }

        // Check `panic = "abort"` (also inside inline tables like `{ panic = "abort" }`).
        if let Some((lhs, rhs)) = line.split_once('=') {
            let key = lhs.trim();
            let val = rhs.trim();
            if key == "panic" && matches!(val.trim_matches(|c| c == '"' || c == '\''), "abort") {
                errors.push(format!("{rel}:{line_no}: forbidden `panic = \"abort\"`"));
            }
            if val.contains("panic")
                && (val.contains("\"abort\"") || val.contains("'abort'"))
            {
                errors.push(format!("{rel}:{line_no}: forbidden inline `panic = \"abort\"`"));
            }

            let is_dep_section = section
                .split('.')
                .next_back()
                .is_some_and(|s| matches!(s.trim(), "dependencies" | "dev-dependencies" | "build-dependencies"));
            let is_named_dep_table = section.split('.').any(|s| {
                matches!(
                    s.trim(),
                    "dependencies" | "dev-dependencies" | "build-dependencies"
                )
            }) && !is_dep_section;

            if is_dep_section {
                let dep_key = key.split('.').next().unwrap_or(key).trim();
                deps.insert(dep_key.trim_matches(|c| c == '"' || c == '\'').to_owned());
                if key.split('.').next_back().is_some_and(|s| s.trim() == "package") {
                    deps.insert(val.trim_matches(|c| c == '"' || c == '\'').to_owned());
                }
                if let Some(pkg) = extract_inline_package_name(val) {
                    deps.insert(pkg);
                }
            } else if is_named_dep_table && key == "package" {
                deps.insert(val.trim_matches(|c| c == '"' || c == '\'').to_owned());
            }
        }
    }

    (deps, errors)
}

fn extract_inline_package_name(val: &str) -> Option<String> {
    let idx = val.find("package")?;
    let after = val[idx + "package".len()..].trim_start();
    let after_eq = after.strip_prefix('=')?.trim_start();
    let quote = after_eq.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &after_eq[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_owned())
}

fn audit_cargo_dag(crate_name: &str, rel: &str, toml_src: &str) -> Vec<String> {
    let (deps, mut errors) = parse_cargo_deps_and_panic_abort(rel, toml_src);
    if PURE_PYFREE_CRATES.contains(&crate_name) {
        for dep in &deps {
            if dep.starts_with("pyo3") || dep == "cc" || dep == "v16-py" {
                errors.push(format!(
                    "{rel}: crate `{crate_name}` must not depend on `{dep}`"
                ));
            }
        }
    }
    if crate_name != "v16-codepool" && deps.contains("libc") {
        errors.push(format!(
            "{rel}: `libc` dependency is confined strictly to `v16-codepool` (found in `{crate_name}`)"
        ));
    }
    errors
}

#[test]
fn workspace_ast_and_cargo_dag_governance() {
    let root = repo_root();
    let ratchet_src = fs::read_to_string(root.join("bench/ratchet.json"))
        .expect("read bench/ratchet.json");
    let max_unsafe_codepool = parse_ratchet_u64(&ratchet_src, "max_unsafe_codepool");
    let max_unsafe_py = parse_ratchet_u64(&ratchet_src, "max_unsafe_py");

    let mut errors = Vec::new();
    let mut unsafe_by_crate: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_forbid_files = BTreeSet::new();

    for (rel, path) in collect_crate_src_files(&root) {
        if FORBID_UNSAFE_FILES.contains(&rel.as_str()) {
            seen_forbid_files.insert(rel.clone());
        }
        let src = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let audit = audit_rust_source(&rel, &src);
        errors.extend(audit.errors);
        if let Some(crate_name) = crate_of_rel(&rel) {
            *unsafe_by_crate.entry(crate_name.to_owned()).or_insert(0) += audit.prod_unsafe_count;
        }
    }

    for &required in FORBID_UNSAFE_FILES {
        if !seen_forbid_files.contains(required) {
            errors.push(format!("{required}: required #![forbid(unsafe_code)] file not found"));
        }
    }

    let codepool_unsafe = *unsafe_by_crate.get("v16-codepool").unwrap_or(&0);
    if codepool_unsafe > max_unsafe_codepool {
        errors.push(format!(
            "v16-codepool: production unsafe count {codepool_unsafe} > max_unsafe_codepool {max_unsafe_codepool}"
        ));
    }
    let py_unsafe = *unsafe_by_crate.get("v16-py").unwrap_or(&0);
    if py_unsafe > max_unsafe_py {
        errors.push(format!(
            "v16-py: production unsafe count {py_unsafe} > max_unsafe_py {max_unsafe_py}"
        ));
    }

    // Audit root Cargo.toml and every crates/*/Cargo.toml.
    let root_cargo = fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let (_, root_errs) = parse_cargo_deps_and_panic_abort("Cargo.toml", &root_cargo);
    errors.extend(root_errs);

    let mut crate_dirs: Vec<PathBuf> = fs::read_dir(root.join("crates"))
        .expect("read crates/")
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();
    for cdir in crate_dirs {
        let manifest = cdir.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let crate_name = cdir.file_name().expect("crate dir").to_string_lossy().into_owned();
        let rel = format!("crates/{crate_name}/Cargo.toml");
        let toml_src = fs::read_to_string(&manifest).expect("read crate Cargo.toml");
        errors.extend(audit_cargo_dag(&crate_name, &rel, &toml_src));
    }

    assert!(
        errors.is_empty(),
        "governance AST/DAG violations ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn define_ops_macro_exports_count_and_names_at_bounds() {
    mod one_op {
        v16_macros::define_ops! {
            OnlyOp { val: u64 }, category: ScalarAlgebra, effect: Pure;
        }
    }
    assert_eq!(one_op::PRIM_OP_COUNT, 1);
    assert_eq!(one_op::PRIM_OP_NAMES, &["OnlyOp"]);

    mod max_ops {
        v16_macros::define_ops! {
            Op01 {}, category: ScalarAlgebra, effect: Pure;
            Op02 {}, category: ScalarAlgebra, effect: Pure;
            Op03 {}, category: ScalarAlgebra, effect: Pure;
            Op04 {}, category: ScalarAlgebra, effect: Pure;
            Op05 {}, category: ScalarAlgebra, effect: Pure;
            Op06 {}, category: ScalarAlgebra, effect: Pure;
            Op07 {}, category: ScalarAlgebra, effect: Pure;
            Op08 {}, category: ScalarAlgebra, effect: Pure;
            Op09 {}, category: Speculation, effect: MayDeopt;
            Op10 {}, category: Speculation, effect: MayDeopt;
            Op11 {}, category: Speculation, effect: MayDeopt;
            Op12 {}, category: Speculation, effect: MayDeopt;
            Op13 {}, category: Memory, effect: MemWrite;
            Op14 {}, category: Memory, effect: MemWrite;
            Op15 {}, category: Memory, effect: MemWrite;
            Op16 {}, category: Memory, effect: MemWrite;
            Op17 {}, category: Ownership, effect: MayRunPython;
            Op18 {}, category: Ownership, effect: MayRunPython;
            Op19 {}, category: Ownership, effect: MayRunPython;
            Op20 {}, category: Ownership, effect: MayRunPython;
            Op21 {}, category: Control, effect: Pure;
            Op22 {}, category: Control, effect: Pure;
            Op23 {}, category: Control, effect: Pure;
            Op24 {}, category: Control, effect: Pure;
            Op25 {}, category: Stream, effect: Pure;
            Op26 {}, category: Stream, effect: Pure;
            Op27 {}, category: Stream, effect: Pure;
            Op28 {}, category: Stream, effect: Pure;
            Op29 {}, category: Stream, effect: Pure;
            Op30 {}, category: Stream, effect: Pure;
            Op31 {}, category: Stream, effect: Pure;
            Op32 {}, category: Stream, effect: Pure;
        }
    }
    assert_eq!(max_ops::PRIM_OP_COUNT, 32);
    assert_eq!(max_ops::PRIM_OP_NAMES.len(), 32);
}

#[test]
fn adversarial_catches_match_cfg_target_arch_and_unallowed_cfg_attr() {
    let snippet = r#"
        fn sneak() -> u32 {
            match cfg!(target_arch = "aarch64") {
                true => 1,
                false => 2,
            }
        }
        #[cfg(target_arch = "x86_64")]
        fn bad_attr() {}
    "#;
    let audit = audit_rust_source("crates/v16-py/src/dispatch.rs", snippet);
    assert!(
        audit.errors.iter().any(|e| e.contains("cfg!(...target_arch...)")),
        "missed match cfg!(target_arch): {:?}",
        audit.errors
    );
    assert!(
        audit.errors.iter().any(|e| e.contains("#[cfg(...target_arch...)]")),
        "missed #[cfg(target_arch)] outside allowlist: {:?}",
        audit.errors
    );
}

#[test]
fn adversarial_catches_bare_unsafe_extern_foreign_mod() {
    let snippet = r#"
        unsafe extern {
            fn _PyEval_EvalFrameDefault();
        }
    "#;
    let audit = audit_rust_source("crates/v16-py/src/dispatch.rs", snippet);
    assert!(
        audit.errors.iter().any(|e| e.contains("extern { ... }")),
        "missed bare unsafe extern: {:?}",
        audit.errors
    );
    assert_eq!(audit.prod_unsafe_count, 1);
}

#[test]
fn adversarial_catches_unguarded_and_partially_guarded_extern_c_callbacks() {
    let unguarded = r#"
        extern "C" fn cb() -> i32 { 0 }
    "#;
    let a1 = audit_rust_source("crates/v16-py/src/dispatch.rs", unguarded);
    assert!(
        a1.errors.iter().any(|e| e.contains("extern \"C\" fn `cb`")),
        "missed unguarded extern C callback: {:?}",
        a1.errors
    );

    let partial = r#"
        extern "C-unwind" fn partial_cb() -> i32 {
            let _x = 1;
            ffi_guard!(0, { 42 })
        }
    "#;
    let a2 = audit_rust_source("crates/v16-py/src/dispatch.rs", partial);
    assert!(
        a2.errors.iter().any(|e| e.contains("partial_cb")),
        "missed partially guarded extern C-unwind callback: {:?}",
        a2.errors
    );

    let guarded = r#"
        extern "C" fn ok_cb() -> i32 {
            ffi_guard_no_err!(0, { 1 })
        }
    "#;
    let a3 = audit_rust_source("crates/v16-py/src/dispatch.rs", guarded);
    assert!(a3.errors.is_empty(), "false positive on guarded cb: {:?}", a3.errors);
}

#[test]
fn adversarial_catches_forbidden_allows_and_allows_os_wx_disallowed_methods() {
    let bad = r#"
        #[allow(unsafe_code)]
        fn a() {}
        #[allow(clippy::undocumented_unsafe_blocks)]
        fn b() {}
        #[allow(clippy::disallowed_types)]
        fn c() {}
        #[allow(clippy::disallowed_methods, reason = "sneak")]
        fn d() {}
        #[cfg_attr(all(), allow(unsafe_code))]
        fn e() {}
    "#;
    let audit = audit_rust_source("crates/v16-py/src/dispatch.rs", bad);
    assert_eq!(audit.errors.len(), 5, "expected 5 allow violations: {:?}", audit.errors);

    let ok_wx = r#"
        #[allow(clippy::disallowed_methods, reason = "sole W^X mapping site")]
        fn seal() {}
    "#;
    let wx_audit = audit_rust_source("crates/v16-codepool/src/os_wx.rs", ok_wx);
    assert!(wx_audit.errors.is_empty(), "unexpected os_wx error: {:?}", wx_audit.errors);
}

#[test]
fn adversarial_catches_oncelock_and_static_raw_ptr_casts() {
    let bad = r#"
        static RAW: usize = foo.as_ptr() as usize;
        static LAZY: LazyLock<usize> = LazyLock::new(|| bar.as_ptr().addr());
        fn leak1(obj: &Dummy) {
            CACHE.get_or_init(|| obj.as_ptr() as usize);
        }
        fn leak2(p: *mut PyObject) {
            CACHE.get_or_init(|| p as usize);
        }
        fn leak3(x: &u8) {
            CACHE.get_or_init(|| x as *const u8 as usize);
        }
        fn leak4(obj: &Dummy) {
            CACHE.get_or_init(|| {
                let p = obj.as_ptr();
                p as usize
            });
        }
    "#;
    let audit = audit_rust_source("crates/v16-py/src/dispatch.rs", bad);
    assert_eq!(
        audit.errors.len(),
        6,
        "expected all 6 static/OnceLock/LazyLock raw ptr casts caught: {:?}",
        audit.errors
    );
}

#[test]
fn adversarial_catches_static_mut_manual_primop_v16_macro_and_missing_forbid() {
    let bad_macro = r#"
        #[proc_macro]
        pub fn v16_bad(_: TokenStream) -> TokenStream { todo!() }
        static mut GLOBAL: u64 = 0;
        pub enum PrimOp { A }
    "#;
    let audit = audit_rust_source("crates/v16-macros/src/lib.rs", bad_macro);
    assert!(audit.errors.iter().any(|e| e.contains("forbid(unsafe_code)")));
    assert!(audit.errors.iter().any(|e| e.contains("v16_bad")));
    assert!(audit.errors.iter().any(|e| e.contains("static mut GLOBAL")));
    assert!(audit.errors.iter().any(|e| e.contains("manual `enum PrimOp`")));
}

#[test]
fn adversarial_catches_cargo_dag_aliases_and_panic_abort() {
    let bad_ir = r#"
        [dependencies]
        py = { package = "pyo3", version = "0.30" }
        libc = "0.2"
        [profile.release]
        panic = "abort"
    "#;
    let errs = audit_cargo_dag("v16-ir", "crates/v16-ir/Cargo.toml", bad_ir);
    assert_eq!(errs.len(), 3, "expected 3 DAG/panic errors: {errs:?}");
}

#[test]
fn skips_cfg_test_but_counts_cfg_not_test_unsafe() {
    let src = r#"
        #[cfg(not(test))]
        fn prod() { unsafe {} }

        #[cfg(test)]
        mod tests {
            #[cfg(target_arch = "x86_64")]
            fn test_only() {
                unsafe extern "C" { fn _Unwind_Backtrace(); }
                unsafe { _Unwind_Backtrace(); }
            }
        }
    "#;
    let audit = audit_rust_source("crates/v16-codepool/src/lib.rs", src);
    assert!(audit.errors.is_empty(), "cfg(test) triggered false positive: {:?}", audit.errors);
    assert_eq!(audit.prod_unsafe_count, 1, "must count cfg(not(test)) unsafe only");
}
