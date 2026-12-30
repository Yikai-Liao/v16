// SPDX-License-Identifier: MIT
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn detect_python() -> String {
    if let Ok(p) = env::var("PYO3_PYTHON")
        && !p.is_empty()
    {
        return p;
    }
    if let Ok(venv) = env::var("VIRTUAL_ENV") {
        let cand = PathBuf::from(venv).join("bin").join("python");
        if cand.is_file() {
            return cand.display().to_string();
        }
    }
    "/home/qiyin/code/v16/.venv/bin/python".to_owned()
}

fn main() {
    println!("cargo:rerun-if-changed=c_island/cpython_core_island.c");
    println!("cargo:rerun-if-changed=c_island/v16_py_island.h");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");

    let py = detect_python();
    let out = Command::new(&py)
        .args(["-c", "import sysconfig; print(sysconfig.get_path('include'))"])
        .output()
        .unwrap_or_else(|e| panic!("failed to run {py}: {e}"));
    assert!(out.status.success(), "python include probe failed");
    let include_py = String::from_utf8(out.stdout).expect("utf8").trim().to_owned();

    cc::Build::new()
        .file("c_island/cpython_core_island.c")
        .include("c_island")
        .include(&include_py)
        .define("Py_BUILD_CORE", "1")
        .flag("-std=c11")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .compile("v16_py_island");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-undefined");
        println!("cargo:rustc-link-arg=dynamic_lookup");
    }
}
