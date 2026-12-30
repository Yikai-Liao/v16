// SPDX-License-Identifier: MIT
//! Structural `syn = "3"` AST and Cargo-DAG governance authority.

#![cfg(not(miri))]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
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
    use TokenTree as TT;
    let ts: TokenStream = json.parse().expect("lex bench/ratchet.json");
    let Some(TT::Group(root)) = ts.into_iter().next() else {
        panic!("bad bench/ratchet.json");
    };
    let tts: Vec<TT> = root.stream().into_iter().collect();
    let want = format!("\"{key}\"");
    for w in tts.windows(3) {
        if let [TT::Literal(k), TT::Punct(c), TT::Literal(v)] = w
            && k.to_string() == want
            && c.as_char() == ':'
        {
            return v.to_string().parse().expect("ratchet integer");
        }
    }
    panic!("missing `{key}` in bench/ratchet.json");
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
            let audit = audit_rust_source(&rel, &read(path));
            errors.extend(audit.errors);
            *unsafe_by_crate.entry(krate.clone()).or_insert(0) += audit.prod_unsafe_count;
        }
        let manifest = cdir.join("Cargo.toml");
        if manifest.is_file() {
            let rel = format!("crates/{krate}/Cargo.toml");
            errors.extend(audit_cargo_toml(Some(&krate), &rel, &read(manifest)));
        }
    }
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
fn define_ops_macro_exports_count_and_names_at_bounds() {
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
fn adversarial_catches_match_cfg_target_arch_and_unallowed_cfg_attr() {
    let audit = audit_py(concat!(
        "fn sneak() -> u32 { match cfg!(target_arch = \"aarch64\") { true => 1, false => 2 } }\n",
        "#[cfg(target_arch = \"x86_64\")] fn bad_attr() {}\n",
    ));
    assert_hit(&audit, "cfg!(...target_arch...)");
    assert_hit(&audit, "#[cfg(...target_arch...)]");
}

#[test]
fn adversarial_catches_bare_unsafe_extern_foreign_mod() {
    let audit = audit_py("unsafe extern { fn _PyEval_EvalFrameDefault(); }");
    assert_hit(&audit, "extern { ... }");
    assert_eq!(audit.prod_unsafe_count, 1);
}

#[test]
fn adversarial_catches_unguarded_and_partially_guarded_extern_c_callbacks() {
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
fn adversarial_catches_forbidden_allows_and_allows_os_wx_disallowed_methods() {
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
fn adversarial_catches_rustfmt_skip_and_cfg_attr_rustfmt_skip() {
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
fn adversarial_catches_oncelock_and_static_raw_ptr_casts() {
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
fn adversarial_catches_static_mut_manual_primop_v16_macro_and_missing_forbid() {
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
fn adversarial_catches_cargo_dag_aliases_and_panic_abort() {
    let bad = "[dependencies]\npy = { package = \"pyo3\", version = \"0.30\" }\nlibc = \"0.2\"\n[profile.release]\npanic = \"abort\"\n";
    let errs = audit_cargo_toml(Some("v16-ir"), "crates/v16-ir/Cargo.toml", bad);
    assert_eq!(errs.len(), 3, "errors: {errs:?}");
}

#[test]
fn skips_cfg_test_but_counts_cfg_not_test_unsafe() {
    let src = concat!(
        "#[cfg(not(test))] fn prod() { unsafe {} }\n",
        "#[cfg(test)] mod t { #[cfg(target_arch = \"x86_64\")] fn f() { unsafe extern \"C\" { fn u(); } unsafe { u(); } } }\n",
    );
    let audit = audit_rust_source("crates/v16-codepool/src/lib.rs", src);
    assert_clean(&audit);
    assert_eq!(audit.prod_unsafe_count, 1);
}
