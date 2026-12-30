// SPDX-License-Identifier: MIT
use std::process::Command;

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

    let py = cfg
        .executable()
        .expect("pyo3-build-config did not report a Python executable");
    let out = Command::new(py)
        .args(["-c", "import sysconfig; print(sysconfig.get_path('include'))"])
        .output()
        .unwrap_or_else(|e| panic!("failed to run {py}: {e}"));
    assert!(out.status.success(), "python include probe failed for {py}");
    let include_py = String::from_utf8(out.stdout).expect("utf8").trim().to_owned();

    cc::Build::new()
        .file(island_c)
        .include("c_island")
        .include(&include_py)
        .define("Py_BUILD_CORE", "1")
        .flag("-std=c11")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .compile("v16_py_island");

    pyo3_build_config::add_extension_module_link_args();
}
