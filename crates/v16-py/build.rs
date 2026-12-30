// SPDX-License-Identifier: MIT
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Strip C `//` and `/* ... */` comments while preserving line breaks.
fn strip_c_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
        } else if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            out.push(q as char);
            i += 1;
            while i < b.len() {
                let c = b[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < b.len() {
                    out.push(b[i] as char);
                    i += 1;
                    continue;
                }
                if c == q {
                    break;
                }
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle = ident.as_bytes();
    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(ident) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = abs == 0 || !is_id(bytes[abs - 1]);
        let right_ok = end == bytes.len() || !is_id(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Join backslash-newline line continuations into logical preprocessor lines.
fn logical_lines(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut start_line = 1usize;
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        if cur.is_empty() {
            start_line = line_no;
        }
        let trimmed_cr = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some(prefix) = trimmed_cr.strip_suffix('\\') {
            cur.push_str(prefix);
        } else {
            cur.push_str(trimmed_cr);
            out.push((start_line, std::mem::take(&mut cur)));
        }
    }
    if !cur.is_empty() {
        out.push((start_line, cur));
    }
    out
}

fn audit_c_island_sources(island_dir: &Path) {
    let mut entries: Vec<PathBuf> = fs::read_dir(island_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", island_dir.display()))
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("c" | "h")
                )
        })
        .collect();
    entries.sort();

    for path in &entries {
        println!("cargo:rerun-if-changed={}", path.display());
        let raw = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let clean = strip_c_comments(&raw);
        let is_header = path.file_name().and_then(|s| s.to_str()) == Some("v16_py_island.h");

        if contains_ident(&clean, "PY_VERSION_HEX") {
            panic!(
                "{}: PY_VERSION_HEX is forbidden in c_island/ (use one py3XX.c per minor version)",
                path.display()
            );
        }
        if is_header && contains_ident(&clean, "PY_MINOR_VERSION") {
            panic!(
                "{}: PY_MINOR_VERSION is forbidden in v16_py_island.h",
                path.display()
            );
        }

        for (line_no, line) in logical_lines(&clean) {
            let trimmed = line.trim_start();
            if let Some(after_hash) = trimmed.strip_prefix('#') {
                let directive = after_hash.trim_start();
                let mut parts = directive.split_whitespace();
                let kw = parts.next().unwrap_or("");
                if kw == "define"
                    && parts
                        .next()
                        .is_some_and(|t| t == "Py_BUILD_CORE" || t.starts_with("Py_BUILD_CORE("))
                {
                    panic!(
                        "{}:{line_no}: #define Py_BUILD_CORE is forbidden inside c_island/ \
                         (pass -DPy_BUILD_CORE=1 only via build.rs)",
                        path.display()
                    );
                }
                if matches!(kw, "if" | "elif" | "ifdef" | "ifndef")
                    && contains_ident(directive, "PY_MINOR_VERSION")
                {
                    panic!(
                        "{}:{line_no}: preprocessor conditional on PY_MINOR_VERSION is forbidden \
                         in c_island/ (use one py3XX.c per minor version)",
                        path.display()
                    );
                }
            }
        }
    }
}

/// Verify every non-static function declaration in `v16_py_island.h` carries the `v16_` prefix.
fn audit_header_prototypes(header_path: &Path) {
    let raw = fs::read_to_string(header_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", header_path.display()));
    let clean = strip_c_comments(&raw);
    let mut no_pp = String::with_capacity(clean.len());
    for (_, line) in logical_lines(&clean) {
        if line.trim_start().starts_with('#') {
            no_pp.push('\n');
        } else {
            no_pp.push_str(&line);
            no_pp.push('\n');
        }
    }

    // Collect top-level declarations (ignoring `extern "C" { ... }` wrappers and struct/enum bodies).
    let bytes = no_pp.as_bytes();
    let mut i = 0usize;
    let mut cur = String::new();
    let mut fn_decl_count = 0usize;

    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch == '{' {
            let trimmed = cur.trim();
            // `extern "C" {` opens a linkage specification rather than a type/function body.
            if trimmed.starts_with("extern") && trimmed.contains('"') {
                cur.clear();
                i += 1;
                continue;
            }
            // Check inline function definition before skipping body.
            if let Some(name) = extract_non_static_fn_name(trimmed) {
                assert!(
                    name.starts_with("v16_"),
                    "{}: non-static function `{name}` must start with `v16_`",
                    header_path.display()
                );
                fn_decl_count += 1;
            }
            // Skip balanced `{ ... }` body (struct/enum/inline fn).
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            // For `typedef struct { ... } Name;`, consume up to `;` then clear.
            while i < bytes.len() && bytes[i] != b';' && bytes[i] != b'}' {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b';' {
                i += 1;
            }
            cur.clear();
            continue;
        }
        if ch == '}' {
            cur.clear();
            i += 1;
            continue;
        }
        if ch == ';' {
            let decl = cur.trim();
            if let Some(name) = extract_non_static_fn_name(decl) {
                assert!(
                    name.starts_with("v16_"),
                    "{}: non-static function declaration `{name}` must start with `v16_`",
                    header_path.display()
                );
                fn_decl_count += 1;
            }
            cur.clear();
            i += 1;
            continue;
        }
        cur.push(ch);
        i += 1;
    }

    assert!(
        fn_decl_count > 0,
        "{}: failed to find any v16_* function prototypes",
        header_path.display()
    );
}

fn extract_non_static_fn_name(decl: &str) -> Option<String> {
    if decl.is_empty() {
        return None;
    }
    let words: Vec<&str> = decl
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .collect();
    if words.contains(&"typedef") || words.contains(&"static") {
        return None;
    }
    let open_paren = decl.find('(')?;
    let before_paren = decl[..open_paren].trim_end();
    // Extract trailing C identifier directly preceding `(`.
    let name_start = before_paren
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map_or(0, |idx| idx + 1);
    let name = &before_paren[name_start..];
    if name.is_empty() || name.as_bytes()[0].is_ascii_digit() {
        return None;
    }
    Some(name.to_owned())
}

fn check_header_without_py_build_core(include_py: &str) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let probe_c = out_dir.join("check_v16_py_island_header.c");
    fs::write(
        &probe_c,
        "#include \"v16_py_island.h\"\ntypedef int v16_header_syntax_ok;\n",
    )
    .expect("write header probe");

    let compiler = cc::Build::new().get_compiler();
    let mut cmd = compiler.to_command();
    cmd.args([
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wmissing-prototypes",
        "-Werror",
        "-fsyntax-only",
        "-I",
        "c_island",
        "-I",
        include_py,
    ]);
    cmd.arg(&probe_c);

    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run C syntax check on v16_py_island.h: {e}"));
    if !out.status.success() {
        panic!(
            "c_island/v16_py_island.h must compile cleanly WITHOUT -DPy_BUILD_CORE=1 \
             (no CPython internal core header leaks):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

fn main() {
    let cfg = pyo3_build_config::get();
    let ver = cfg.version();
    let island_c = match (ver.major, ver.minor) {
        (3, 15) => "c_island/py315.c",
        (maj, min) => panic!(
            "unsupported CPython version {maj}.{min}; V16 c_island currently supports: 3.15"
        ),
    };

    println!("cargo:rerun-if-changed={island_c}");
    println!("cargo:rerun-if-changed=c_island/v16_py_island.h");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");

    audit_c_island_sources(Path::new("c_island"));
    audit_header_prototypes(Path::new("c_island/v16_py_island.h"));

    let py = cfg
        .executable()
        .expect("pyo3-build-config did not report a Python executable");
    let out = Command::new(py)
        .args(["-c", "import sysconfig; print(sysconfig.get_path('include'))"])
        .output()
        .unwrap_or_else(|e| panic!("failed to run {py}: {e}"));
    assert!(out.status.success(), "python include probe failed for {py}");
    let include_py = String::from_utf8(out.stdout).expect("utf8").trim().to_owned();

    check_header_without_py_build_core(&include_py);

    cc::Build::new()
        .file(island_c)
        .include("c_island")
        .include(&include_py)
        .define("Py_BUILD_CORE", "1")
        .flag("-std=c11")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wmissing-prototypes")
        .flag("-Werror")
        .flag("-fvisibility=hidden")
        .compile("v16_py_island");

    pyo3_build_config::add_extension_module_link_args();
}
