# SPDX-License-Identifier: MIT
"""Executed positive and planted-bug negative self-checks for V16 runtime anti-cheat probes.

Verifies that runtime witness gates, leaderboard native-attribution filters, dual-ISA NOP
detectors, hot-loop smuggled C-call / ssa_id attribution checks (including AArch64 PAC link
branches, x86_64 prefixed calls, boolean-int aliasing, duplicate/dangling SSA IDs, and
stripped ssa_id maps), and the single-writer landing queue fail closed with the expected
diagnostic reason rather than silently degrading into no-ops.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
for _rel in ("", "tests", "bench/tools", "tools"):
    _cand = str((REPO_ROOT / _rel).resolve())
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

import asm_call_patterns
import audit_conformance
import honest_leaderboard
import land_queue
import v16
from _witness import assert_counter_deltas, assert_native_witness
from test_anticheat import _check_pure_loop_zero_c_calls, _check_zero_nop_rows
from v16 import debug


class _ProbeCase(unittest.TestCase):
    """Minimal unittest.TestCase host for invoking witness assertions directly."""

    def runTest(self) -> None:
        return None


def _planted_baseline_spin(n: int) -> int:
    i = 0
    acc = 1
    while i < n:
        acc = (acc + i) ^ 3
        i += 1
    return acc


def _expect_assertion(
    label: str, expected_substr: str, fn: Callable[[], Any], *, detail: str = ""
) -> None:
    try:
        fn()
    except AssertionError as exc:
        msg = str(exc)
        if expected_substr not in msg:
            raise AssertionError(
                f"WRONG_REASON [{label}]: expected substring {expected_substr!r} in AssertionError {msg!r}"
            ) from exc
        print(f"PASS [{label}] -> caught ({expected_substr})")
        return
    ctx = f" ({detail})" if detail else ""
    raise AssertionError(
        f"MISS [{label}]{ctx}: planted defect did NOT raise AssertionError containing {expected_substr!r}"
    )


def _check_witness_and_leaderboard_mutations(base_info: dict[str, Any]) -> int:
    tc = _ProbeCase()
    passed = 0

    assert_native_witness(tc, base_info, min_calls=2, label="baseline")
    if not honest_leaderboard.is_truly_native(
        compiled=bool(base_info["compiled"]),
        native_ok_returns=int(base_info["native_ok_returns"]),
        stock_fallbacks=int(base_info["stock_fallbacks"]),
        deopt_exits=int(base_info["deopt_exits"]),
    ):
        raise AssertionError(f"clean baseline rejected by is_truly_native: {base_info}")
    print("PASS [witness-baseline] -> live native inspect() accepted by witness & leaderboard")
    passed += 1

    spoof_cases: tuple[tuple[str, dict[str, Any], int, str, bool], ...] = (
        ("witness-uncompiled", {"compiled": False}, 1, "not compiled", True),
        ("witness-zero-native-returns", {"native_ok_returns": 0}, 1, "native_ok_returns=0 < min_calls=1", True),
        ("witness-below-min-calls", {"native_ok_returns": 2}, 3, "native_ok_returns=2 < min_calls=3", False),
        ("witness-stock-fallback-leak", {"stock_fallbacks": 1}, 1, "unexpected stock_fallbacks=1", True),
        ("witness-deopt-exit-leak", {"deopt_exits": 1}, 1, "unexpected deopt_exits=1", True),
    )
    for name, patch, min_calls, reason, check_lb in spoof_cases:
        mutated = dict(base_info, **patch)
        _expect_assertion(
            name,
            reason,
            lambda m=mutated, mc=min_calls, nm=name: assert_native_witness(tc, m, min_calls=mc, label=nm),
        )
        if check_lb and honest_leaderboard.is_truly_native(
            compiled=bool(mutated["compiled"]),
            native_ok_returns=int(mutated["native_ok_returns"]),
            stock_fallbacks=int(mutated["stock_fallbacks"]),
            deopt_exits=int(mutated["deopt_exits"]),
        ):
            raise AssertionError(f"MISS [{name}/leaderboard]: is_truly_native accepted {mutated}")
        passed += 1

    before = {"native_ok_returns": 10, "stock_fallbacks": 0, "deopt_exits": 0}
    after_clean = {"native_ok_returns": 15, "stock_fallbacks": 0, "deopt_exits": 0}
    assert_counter_deltas(
        tc,
        before,
        after_clean,
        native_ok_returns=5,
        stock_fallbacks=0,
        deopt_exits=0,
        label="delta-clean",
    )
    delta_mutations: tuple[tuple[str, dict[str, int], str], ...] = (
        ("delta-native-shortfall", {"native_ok_returns": 14, "stock_fallbacks": 0, "deopt_exits": 0}, "native_ok_returns delta 4 != expected 5"),
        ("delta-fallback-drift", {"native_ok_returns": 15, "stock_fallbacks": 1, "deopt_exits": 0}, "stock_fallbacks delta 1 != expected 0"),
        ("delta-deopt-drift", {"native_ok_returns": 15, "stock_fallbacks": 0, "deopt_exits": 1}, "deopt_exits delta 1 != expected 0"),
        ("delta-missing-key", {"native_ok_returns": 15, "stock_fallbacks": 0}, "missing counter key 'deopt_exits'"),
    )
    for name, bad_after, reason in delta_mutations:
        _expect_assertion(
            name,
            reason,
            lambda ba=bad_after, nm=name: assert_counter_deltas(
                tc,
                before,
                ba,
                native_ok_returns=5,
                stock_fallbacks=0,
                deopt_exits=0,
                label=nm,
            ),
        )
        passed += 1
    return passed


def _check_disasm_and_call_smuggling_mutations(base_snap: dict[str, Any]) -> int:
    passed = 0
    flat_ssa = base_snap["flat_ssa"]
    for arch in ("arm64", "x86_64"):
        rows = base_snap[arch]["asm"]
        _check_zero_nop_rows(rows, "clean_spin", arch)
        _check_pure_loop_zero_c_calls(flat_ssa, rows, "clean_spin", arch)
        audit_conformance.assert_no_nop_in_asm(rows, "clean_spin", arch)
    audit_conformance.verify_hot_loop_zero_c_calls(base_snap, "clean_spin")
    print("PASS [disasm-baseline] -> live dual-ISA snapshot passes zero-NOP, zero-C-call & ssa_id checks")
    passed += 1

    nop_cases: tuple[tuple[str, str, list[dict[str, Any]], str, str], ...] = (
        ("nop-x86-mnemonic", "x86_64", [{"offset": 0, "asm": "nop"}], "NOP instruction", "nop_emitted"),
        ("nop-x86-xchg-eax", "x86_64", [{"offset": 0, "asm": "xchg eax, eax"}], "NOP instruction", "nop_emitted"),
        ("nop-x86-multibyte-hex", "x86_64", [{"offset": 0, "asm": "mov rax, rax", "hex": "0f 1f 44 00 00"}], "NOP hex", "nop_hex_emitted"),
        ("nop-a64-hint-zero", "arm64", [{"offset": 0, "asm": "hint #0x0"}], "NOP instruction", "nop_emitted"),
        ("nop-a64-orr-xzr", "arm64", [{"offset": 0, "asm": "orr xzr, xzr, xzr"}], "NOP instruction", "nop_emitted"),
        ("nop-a64-exact-hex", "arm64", [{"offset": 0, "asm": "mov x0, x0", "hex": "d503201f"}], "NOP hex", "nop_hex_emitted"),
        ("nop-empty-rows", "arm64", [], "empty ir_asm_map", "empty_asm_rows"),
        ("nop-missing-asm-key", "x86_64", [{"offset": 0}], "missing 'asm' key", "missing_asm_key"),
    )
    for name, arch, bad_rows, ac_reason, conf_reason in nop_cases:
        _expect_assertion(
            f"{name}/anticheat",
            ac_reason,
            lambda r=bad_rows, a=arch, nm=name: _check_zero_nop_rows(r, nm, a),
        )
        _expect_assertion(
            f"{name}/conformance",
            conf_reason,
            lambda r=bad_rows, a=arch, nm=name: audit_conformance.assert_no_nop_in_asm(r, nm, a),
        )
        passed += 1

    binary_sid = next(
        int(r["id"]) for r in flat_ssa if isinstance(r, dict) and r.get("op") == "Binary"
    )
    safepoint_sid = next(
        int(r["id"]) for r in flat_ssa if isinstance(r, dict) and r.get("op") == "SafepointPoll"
    )

    call_smuggle_cases: tuple[tuple[str, str, dict[str, Any], str, str], ...] = (
        ("smuggled-a64-bl-binary", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "bl\t#0x1000"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-blraa-pac", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "blraa\tx16, x17"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-blrab-pac", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "blrab\tx16, x17"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-call-binary", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "call qword ptr [r11+28h]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-notrack-call", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "notrack call rax"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-bnd-call", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "bnd call rax"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("unattributed-a64-blr-none", "arm64", {"offset": 999, "py_line": 0, "asm": "blr\tx16"}, "emitted C/runtime call", "unattributed C call"),
        ("unattributed-x64-call-none", "x86_64", {"offset": 999, "py_line": 0, "asm": "call rax"}, "emitted C/runtime call", "unattributed C call"),
        ("dangling-ssa-id-call", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": 999999, "asm": "call rax"}, "invalid/dangling ssa_id", "invalid/dangling ssa_id"),
        ("dangling-ssa-id-noncall", "arm64", {"offset": 999, "py_line": 0, "ssa_id": 999999, "asm": "add\tx0, x0, #1"}, "invalid/dangling ssa_id", "invalid/dangling ssa_id"),
        ("bool-ssa-id-on-asm-row", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": True, "asm": "add rax, 1"}, "invalid/dangling ssa_id", "invalid/dangling ssa_id"),
        ("smuggled-a64-upper-blr", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "BLR\tx16"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-br-tail", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "br\tx16"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-braa-tail", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "braa\tx16, x17"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-svc", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "svc\t#0x0"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-upper-call", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "CALL rax"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-reg", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "notrack jmp rax"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-mem", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp qword ptr [r11+28h]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-syscall", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "syscall"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-int", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "int 0x80"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-star-reg", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp *%rax"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmpq-star-reg", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmpq\t*%r11"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-star-paren", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp *(%rax)"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-star-brk", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp *[rax]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-brk-space", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp [ r11+28h]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-ds-brk", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp ds:[r11]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-fs-brk", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp fs:[0x28]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-cs-ptr", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp cs:qword ptr [r11]"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-jmp-r8d", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp r8d"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-lretq", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "lretq"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-retf", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "retf"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-x64-retfq", "x86_64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "retfq"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-ret-x16", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "ret\tx16"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-hvc", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "hvc\t#0"}, "emitted C/runtime call", "emitted smuggled C call"),
        ("smuggled-a64-smc", "arm64", {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "smc\t#0"}, "emitted C/runtime call", "emitted smuggled C call"),
    )
    for name, arch, injected, ac_reason, conf_reason in call_smuggle_cases:
        bad_snap = copy.deepcopy(base_snap)
        bad_snap[arch]["asm"].append(injected)
        case_detail = f"arch={arch} asm={injected.get('asm')!r}"
        _expect_assertion(
            f"{name}/anticheat",
            ac_reason,
            lambda s=bad_snap, a=arch, nm=name: _check_pure_loop_zero_c_calls(
                s["flat_ssa"], s[a]["asm"], nm, a
            ),
            detail=case_detail,
        )
        _expect_assertion(
            f"{name}/conformance",
            conf_reason,
            lambda s=bad_snap, nm=name: audit_conformance.verify_hot_loop_zero_c_calls(s, nm),
            detail=case_detail,
        )
        passed += 1

    # Direct regex case-insensitivity check catches removing re.IGNORECASE even though wrappers lowercase.
    for arch, insn in (("arm64", "BLR\tx16"), ("x86_64", "CALL rax")):
        if not asm_call_patterns.CALL_INSN_BY_ARCH[arch].search(insn):
            raise AssertionError(
                f"MISS [direct-case/{arch}]: CALL_INSN_BY_ARCH[{arch!r}] missed uppercase {insn!r}"
            )
    print("PASS [direct-case-insensitive] -> CALL_INSN_BY_ARCH matches raw uppercase BLR/CALL")
    passed += 1

    # Direct loop branches must remain allowed (zero false positives on clean jump encodings).
    direct_snap = copy.deepcopy(base_snap)
    direct_snap["x86_64"]["asm"].extend([
        {"offset": 996, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp short 000000000000002Ch"},
        {"offset": 997, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp near ptr 0000000000000100h"},
        {"offset": 998, "py_line": 0, "ssa_id": binary_sid, "asm": "jmp 0000000000000100h"},
    ])
    direct_snap["arm64"]["asm"].extend([
        {"offset": 996, "py_line": 0, "ssa_id": binary_sid, "asm": "b\t#0x10"},
        {"offset": 997, "py_line": 0, "ssa_id": binary_sid, "asm": "b.lt\t#0x20"},
        {"offset": 998, "py_line": 0, "ssa_id": binary_sid, "asm": "ret"},
        {"offset": 999, "py_line": 0, "ssa_id": binary_sid, "asm": "ret\tx30"},
    ])
    for arch in ("arm64", "x86_64"):
        _check_pure_loop_zero_c_calls(direct_snap["flat_ssa"], direct_snap[arch]["asm"], "direct_br", arch)
    audit_conformance.verify_hot_loop_zero_c_calls(direct_snap, "direct_br")
    print("PASS [direct-branches-allowed] -> direct jmp/b/b.lt accepted by anticheat & conformance")
    passed += 1

    # Boolean id=True and duplicate IDs in flat_ssa must fail closed (preventing True == 1 aliasing).
    bool_ssa_snap = copy.deepcopy(base_snap)
    bool_ssa_snap["flat_ssa"].append({"id": True, "op": "SafepointPoll"})
    _expect_assertion(
        "bool-flat-ssa-id/anticheat",
        "invalid flat_ssa node",
        lambda: _check_pure_loop_zero_c_calls(
            bool_ssa_snap["flat_ssa"], bool_ssa_snap["arm64"]["asm"], "bool_ssa", "arm64"
        ),
    )
    _expect_assertion(
        "bool-flat-ssa-id/conformance",
        "invalid_ssa_node",
        lambda: audit_conformance.verify_hot_loop_zero_c_calls(bool_ssa_snap, "bool_ssa"),
    )
    passed += 1

    dup_ssa_snap = copy.deepcopy(base_snap)
    dup_ssa_snap["flat_ssa"].append({"id": binary_sid, "op": "SafepointPoll"})
    _expect_assertion(
        "duplicate-flat-ssa-id/anticheat",
        "duplicate flat_ssa id",
        lambda: _check_pure_loop_zero_c_calls(
            dup_ssa_snap["flat_ssa"], dup_ssa_snap["arm64"]["asm"], "dup_ssa", "arm64"
        ),
    )
    _expect_assertion(
        "duplicate-flat-ssa-id/conformance",
        "duplicate_ssa_id",
        lambda: audit_conformance.verify_hot_loop_zero_c_calls(dup_ssa_snap, "dup_ssa"),
    )
    passed += 1

    # Regression class from pre-#126 compile_dry_run(): stripping ssa_id across all rows (with zero calls!) must fail closed!
    for arch in ("arm64", "x86_64"):
        stripped_snap = copy.deepcopy(base_snap)
        for row in stripped_snap[arch]["asm"]:
            row.pop("ssa_id", None)
        _expect_assertion(
            f"stripped-all-ssa-id-{arch}/anticheat",
            "missing valid ssa_id attribution",
            lambda s=stripped_snap, a=arch: _check_pure_loop_zero_c_calls(
                s["flat_ssa"], s[a]["asm"], "stripped", a
            ),
        )
        _expect_assertion(
            f"stripped-all-ssa-id-{arch}/conformance",
            "missing valid ssa_id attribution",
            lambda s=stripped_snap: audit_conformance.verify_hot_loop_zero_c_calls(s, "stripped"),
        )
        passed += 1

    # Real SafepointPoll lowers via conditional branch to sp_lbl (no call/blr); any call attributed to it must fail closed.
    for arch, insn in (("arm64", "blr\tx16"), ("x86_64", "call rax")):
        sp_snap = copy.deepcopy(base_snap)
        sp_snap[arch]["asm"].append({"offset": 999, "py_line": 0, "ssa_id": safepoint_sid, "asm": insn})
        _expect_assertion(
            f"smuggled-{arch}-safepoint-call/anticheat",
            "emitted C/runtime call",
            lambda s=sp_snap, a=arch: _check_pure_loop_zero_c_calls(
                s["flat_ssa"], s[a]["asm"], f"safepoint_smuggle_{a}", a
            ),
        )
        _expect_assertion(
            f"smuggled-{arch}-safepoint-call/conformance",
            "emitted smuggled C call",
            lambda s=sp_snap, a=arch: audit_conformance.verify_hot_loop_zero_c_calls(s, f"safepoint_smuggle_{a}"),
        )
        passed += 1
    return passed


def main() -> int:
    with v16.disabled():
        exp = _planted_baseline_spin(32)
    v16.enable(warmup=2)
    try:
        for _ in range(5):
            got = _planted_baseline_spin(32)
            if got != exp:
                raise AssertionError(f"baseline spin mismatch: {got} != {exp}")
        base_info = dict(v16.inspect(_planted_baseline_spin))
        base_snap = debug.snapshot(_planted_baseline_spin, (32,))
    finally:
        v16.disable()

    total = _check_witness_and_leaderboard_mutations(base_info)
    total += _check_disasm_and_call_smuggling_mutations(base_snap)
    total += land_queue.run_self_test()
    print(f"runtime_planted_bugs: ALL {total} positive & planted-bug runtime checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
