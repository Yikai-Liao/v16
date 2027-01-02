// SPDX-License-Identifier: MIT
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const C11_FLAGS: &[&str] = &[
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Wmissing-prototypes",
    "-Wstrict-prototypes",
    "-Wold-style-definition",
    "-Wshadow",
    "-Werror",
];

fn idents(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

fn strip_c_comments(src: &str) -> String {
    let (b, mut out, mut i) = (src.as_bytes(), Vec::with_capacity(src.len()), 0);
    while i < b.len() {
        let rest = &b[i..];
        if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let end = rest[2..]
                .windows(2)
                .position(|w| w == b"*/")
                .map_or(b.len(), |p| i + 4 + p);
            out.push(b' ');
            out.extend(b[i..end].iter().filter(|&&c| c == b'\n'));
            i = end;
        } else if matches!(b[i], b'"' | b'\'') {
            let (q, start) = (b[i], i);
            i += 1;
            while i < b.len() && b[i] != q {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
            out.extend_from_slice(&b[start..i]);
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).expect("valid utf-8")
}

fn audit_header_macros(path: &Path, raw: &str) {
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let clean = strip_c_comments(&joined);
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
        assert!(
            !has_stmt_expr && !has_code_stmt,
            "{}:{}: macro code body forbidden in header",
            path.display(),
            idx + 1
        );
    }
}

fn audit_no_kr_defs(path: &Path, clean: &str) {
    let p = path.display();
    let (mut cur, mut depth) = (String::new(), 0usize);
    for line in clean.lines().filter(|l| !l.trim_start().starts_with('#')) {
        for ch in line.chars().chain(['\n']) {
            match ch {
                '{' if depth == 0 => {
                    let d = cur.trim();
                    assert!(
                        !d.is_empty(),
                        "{p}: K&R or bare function body forbidden in c_island/"
                    );
                    if d != "extern \"C\"" {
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

fn audit_header_prototypes(path: &Path, clean: &str) {
    let p = path.display();
    let (mut cur, mut depth, mut count) = (String::new(), 0usize, 0usize);
    let mut check = |decl: &str| {
        let Some((before, _)) = decl.split_once('(') else {
            return;
        };
        let words: Vec<&str> = idents(before).collect();
        if !words.contains(&"typedef")
            && !words.contains(&"static")
            && let Some(name) = words.last().filter(|w| !w.as_bytes()[0].is_ascii_digit())
        {
            assert!(name.starts_with("v16_"), "{p}: `{name}` needs `v16_`");
            count += 1;
        }
    };
    for line in clean.lines().filter(|l| !l.trim_start().starts_with('#')) {
        for ch in line.chars().chain(['\n']) {
            match ch {
                '{' if depth == 0 => {
                    let d = cur.trim();
                    assert!(
                        !d.is_empty(),
                        "{p}: K&R or bare function body forbidden in header"
                    );
                    if d != "extern \"C\"" {
                        assert!(
                            !d.starts_with("extern "),
                            "{p}: only extern \"C\" linkage block allowed: {d}"
                        );
                        assert!(
                            !d.contains('('),
                            "{p}: function body forbidden in header: {d}"
                        );
                        check(d);
                        depth = 1;
                    }
                    cur.clear();
                }
                '{' => depth += 1,
                '}' if depth > 0 => depth -= 1,
                '}' => cur.clear(),
                ';' if depth == 0 => {
                    check(&cur);
                    cur.clear();
                }
                _ if depth == 0 => cur.push(ch),
                _ => {}
            }
        }
    }
    assert!(count > 0, "{p}: no v16_* prototypes found");
}

fn audit_c_island(dir: &Path, allowed_c_name: &str) {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir).expect("read c_island/") {
        let entry = entry.expect("c_island dir entry");
        let path = entry.path();
        let ft = fs::symlink_metadata(&path)
            .expect("c_island metadata")
            .file_type();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        assert!(
            !ft.is_symlink() && ft.is_file(),
            "{}: symlinks and subdirectories forbidden in c_island/",
            path.display()
        );
        assert!(
            name == "v16_py_island.h" || name == allowed_c_name,
            "{}: unexpected file in c_island/ (allowed: v16_py_island.h, {allowed_c_name})",
            path.display()
        );
        entries.push(path);
    }
    entries.sort();
    assert!(
        entries.len() == 2,
        "c_island/ must contain exactly v16_py_island.h and {allowed_c_name}, found {}",
        entries.len()
    );

    for path in entries {
        let p = path.display();
        println!("cargo:rerun-if-changed={p}");
        let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {p}: {e}"));
        let clean = strip_c_comments(&raw.replace("\\\r\n", "").replace("\\\n", ""));
        let is_hdr = path.file_name().is_some_and(|n| n == "v16_py_island.h");
        let has = |id: &str| idents(&clean).any(|w| w == id);
        assert!(!has("PY_VERSION_HEX"), "{p}: PY_VERSION_HEX forbidden");
        assert!(
            !(is_hdr && has("PY_MINOR_VERSION")),
            "{p}: PY_MINOR_VERSION forbidden in header"
        );
        for (idx, line) in clean.lines().enumerate() {
            let Some(d) = line.trim_start().strip_prefix('#') else {
                continue;
            };
            let (ln, mut it) = (idx + 1, d.split_whitespace());
            let kw = it.next().unwrap_or("");
            let bad_core = kw == "define"
                && it
                    .next()
                    .is_some_and(|t| t == "Py_BUILD_CORE" || t.starts_with("Py_BUILD_CORE("));
            assert!(!bad_core, "{p}:{ln}: #define Py_BUILD_CORE forbidden");
            let bad_minor = matches!(kw, "if" | "elif" | "ifdef" | "ifndef")
                && idents(d).any(|w| w == "PY_MINOR_VERSION");
            assert!(!bad_minor, "{p}:{ln}: conditional PY_MINOR_VERSION");
        }
        if is_hdr {
            audit_header_macros(&path, &raw);
            audit_header_prototypes(&path, &clean);
        } else {
            audit_no_kr_defs(&path, &clean);
        }
    }
}

fn main() {
    pyo3_build_config::use_pyo3_cfgs();
    let cfg = pyo3_build_config::get();
    let v = cfg.version();
    let island_c = match (v.major, v.minor) {
        (3, 15) => "c_island/py315.c",
        (maj, min) => panic!("unsupported CPython {maj}.{min}; V16 c_island supports: 3.15"),
    };
    let allowed_c_name = island_c.strip_prefix("c_island/").expect("c_island prefix");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    audit_c_island(Path::new("c_island"), allowed_c_name);

    let py = cfg.executable().expect("pyo3-build-config Python missing");
    let script = "import sysconfig; print(sysconfig.get_path('include'))";
    let py_out = Command::new(py).args(["-c", script]).output().expect("py");
    assert!(py_out.status.success(), "python include probe failed");
    let include_py = String::from_utf8(py_out.stdout).expect("utf8");
    let include_py = include_py.trim();

    // Verify v16_py_island.h compiles cleanly as pure C11 WITHOUT -DPy_BUILD_CORE=1.
    let probe = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("header_probe.c");
    let hdr = "#include \"v16_py_island.h\"\ntypedef int v16_hdr_ok;\n";
    fs::write(&probe, hdr).expect("write probe");
    let hdr_out = cc::Build::new()
        .get_compiler()
        .to_command()
        .args(C11_FLAGS)
        .args(["-fsyntax-only", "-I", "c_island", "-I", include_py])
        .arg(&probe)
        .output()
        .expect("header syntax check");
    assert!(
        hdr_out.status.success(),
        "v16_py_island.h failed WITHOUT -DPy_BUILD_CORE=1:\n{}{}",
        String::from_utf8_lossy(&hdr_out.stdout),
        String::from_utf8_lossy(&hdr_out.stderr),
    );

    let mut c = cc::Build::new();
    c.file(island_c)
        .include("c_island")
        .include(include_py)
        .define("Py_BUILD_CORE", "1")
        .flags(C11_FLAGS)
        .flag("-fvisibility=hidden");
    if env::var("PROFILE").as_deref() == Ok("release") {
        c.define("NDEBUG", None);
    }
    c.compile("v16_py_island");
    println!("cargo:rustc-link-lib=m");
    pyo3_build_config::add_extension_module_link_args();
}
