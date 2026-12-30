# SPDX-License-Identifier: MIT
"""Self-check proving `tools/repo_guard.py` traps catch canonical regressions on synthetic copies."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPT = REPO_ROOT / "tools" / "repo_guard.py"

CLEAN_POLICY = """\
# SPDX-License-Identifier: MIT
schema = 1
phase = "refactor"
trusted_files = ["policy.toml", "tests/**", "tools/**"]

[license]
spdx = "MIT"
include = ["tests/**/*.py"]
exclude = []

[code]
core = ["crates/*/src/**/*.rs"]
rust = ["crates/*/src/**/*.rs"]
exclude = []
"""

CLEAN_RATCHET = {
    "max_unsafe_codepool": 0,
    "max_unsafe_py": 0,
    "max_core_sloc": 1000,
    "ratchet_mode": "refactor",
    "phase": "mutation-check",
}

CLEAN_FILES = {
    "policy.toml": CLEAN_POLICY,
    "bench/ratchet.json": json.dumps(CLEAN_RATCHET, indent=2) + "\n",
    "pyproject.toml": '[project]\nname = "v16"\nversion = "0.1.0"\n',
    "python/v16/__init__.py": '__version__ = "0.1.0"\n',
    "Cargo.toml": '[workspace]\nmembers = ["crates/v16-ir", "crates/v16-py"]\n[workspace.package]\nversion = "0.1.0"\n',
    "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n#![forbid(unsafe_code)]\nmod op;\n",
    "crates/v16-ir/src/op.rs": (
        "// SPDX-License-Identifier: MIT\n"
        "define_ops! {\n"
        "    Param { index: u16 }, category: ScalarAlgebra, effect: Pure;\n"
        "    Binary { op: u8, lhs: u32, rhs: u32 }, category: ScalarAlgebra, effect: MayDeopt;\n"
        "}\n"
    ),
    "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\npub fn host_ok() -> u32 { 1 }\n",
    "crates/v16-py/src/dispatch.rs": (
        "// SPDX-License-Identifier: MIT\n"
        "pub fn ok_arch() -> u32 {\n"
        "    #[cfg(target_arch = \"x86_64\")] { return 1; }\n"
        "    #[cfg(target_arch = \"aarch64\")] { return 2; }\n"
        "}\n"
    ),
    "crates/v16-py/src/lifter.rs": (
        "// SPDX-License-Identifier: MIT\n"
        "#![forbid(unsafe_code)]\n"
        "pub struct Lifted { pub guards_in_loop: u64 }\n"
        "pub fn lift_ok(n: u64) -> Lifted { Lifted { guards_in_loop: n } }\n"
    ),
    "tests/test_rust_slice1.py": (
        "# SPDX-License-Identifier: MIT\n"
        "import unittest\n"
        "class T(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        info = _v16.inspect(f)\n"
        "        assert_native_witness(self, info)\n"
    ),
}

MUTATIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "arch-fallback-default",
        "rust-safety[no-arch-fallback-default]",
        "crates/v16-py/src/dispatch.rs",
        "pub fn bad_arch() -> TargetArch {\n"
        "    if cfg!(target_arch = \"aarch64\") { TargetArch::AArch64 } else { TargetArch::X86_64 }\n"
        "}\n",
    ),
    (
        "unowned-pyptr-oncelock-cache",
        "rust-safety[no-unowned-pyptr-cache]",
        "crates/v16-py/src/dispatch.rs",
        "use std::sync::OnceLock;\n"
        "static CACHE: OnceLock<usize> = OnceLock::new();\n"
        "pub fn bad_cache(obj: &Dummy) -> &'static usize {\n"
        "    CACHE.get_or_init(|| obj.as_ptr() as usize)\n"
        "}\n",
    ),
    (
        "raw-pyptr-param-cast-oncelock",
        "rust-safety[no-unowned-pyptr-cache]",
        "crates/v16-py/src/dispatch.rs",
        "use std::sync::OnceLock;\n"
        "static RAW_CACHE: OnceLock<usize> = OnceLock::new();\n"
        "pub fn bad_raw_cache(obj: *mut ffi::PyObject) -> &'static usize {\n"
        "    RAW_CACHE.get_or_init(|| obj as usize)\n"
        "}\n",
    ),
    (
        "hardcoded-guards-in-loop-zero",
        "rust-safety[no-hardcoded-zero-telemetry]",
        "crates/v16-py/src/lifter.rs",
        "pub fn lift_bad() -> Lifted { Lifted { guards_in_loop: 0 } }\n",
    ),
    (
        "bare-compiled-only-test",
        "rust-safety[strict-native-witness]",
        "tests/test_rust_slice1.py",
        "    def test_weak(self):\n"
        "        self.assertTrue(_v16.inspect(f)[\"compiled\"])\n",
    ),
    (
        "cartesian-prim-op-suffix",
        "rust-safety[orthogonal-prim-ops]",
        "crates/v16-ir/src/op.rs",
        "// replaced below\n",
    ),
    (
        "banned-runtime-dep-mimalloc",
        "rust-safety[no-banned-runtime-deps]",
        "Cargo.toml",
        '[dependencies]\nmimalloc = "0.1"\n',
    ),
)


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _run_guard(root: Path) -> tuple[int, dict[str, object]]:
    proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(root), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="v16_gate_mut_") as tmp:
        base = Path(tmp) / "baseline"
        _write_tree(base, CLEAN_FILES)
        rc, report = _run_guard(base)
        if rc != 0 or not report.get("ok"):
            sys.stderr.write(f"ERROR: clean synthetic baseline failed repo_guard: {report}\n")
            return 1

        caught = 0
        for name, expected_tag, target_rel, snippet in MUTATIONS:
            mut_root = Path(tmp) / f"mut_{name}"
            files = dict(CLEAN_FILES)
            if name == "cartesian-prim-op-suffix":
                files[target_rel] = (
                    "// SPDX-License-Identifier: MIT\n"
                    "define_ops! {\n"
                    "    Param { index: u16 }, category: ScalarAlgebra, effect: Pure;\n"
                    "    AddI64Ovf { lhs: u32, rhs: u32 }, category: ScalarAlgebra, effect: MayDeopt;\n"
                    "}\n"
                )
            else:
                files[target_rel] = files[target_rel] + "\n" + snippet
            _write_tree(mut_root, files)
            rc, report = _run_guard(mut_root)
            errs = report.get("errors", [])
            assert isinstance(errs, list)
            matched = rc != 0 and any(expected_tag in str(e) for e in errs)
            if not matched:
                sys.stderr.write(
                    f"MISS [{name}]: expected {expected_tag!r} in errors={errs!r} (rc={rc})\n"
                )
                return 1
            caught += 1
            print(f"PASS [{name}] -> caught by {expected_tag}")

    print(f"gate_mutation_check: {caught}/{len(MUTATIONS)} regressions caught")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
