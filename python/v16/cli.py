# SPDX-License-Identifier: MIT
"""Zero-intrusion user CLI and post-run observability runner for V16.

Interface contract:
  - Hides: CLI flag parsing, diagnostic subcommand delegation (`inspect`, `bisect`),
    target execution (`-m`, `-c`, `script.py`), and zero-distortion post-run
    telemetry collection/rendering on `stderr`.
  - Caller contract: `main(argv=None) -> int` leaves executed script `stdout` untouched;
    observability reports (`--stats`, `--inspect`, `--json`) are collected in a `finally:`
    block under `v16.disabled()` and emitted exclusively to `stderr`.
  - Failure semantics: CLI syntax errors print a message plus usage to `stderr` and
    return 2; exceptions or `SystemExit` from the target program propagate after any
    requested post-run report is emitted.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
import runpy
import sys
import types
from typing import Any

import v16
from ._v16 import (
    compiled_units as _compiled_units,
    memory_report as _memory_report,
    top_bailouts as _top_bailouts,
)

_REPORT_SCHEMA = "v16.cli.report.v1"
_TOP_BAILOUTS_LIMIT = 10
_SUBCOMMANDS = frozenset({"inspect", "bisect"})

_USAGE = """Usage:
  v16 [--stats] [--inspect[=fn1,fn2]] [--json] [-m module | -c code | script.py] [args...]
  v16 inspect <mod:fn> [--args "(1, 2)"] [--json]
  v16 bisect [--timeout S] [--json] -- <cmd...>

Options:
  --stats              Print runtime and memory summary to stderr after execution
  --inspect[=fn1,fn2]  Print compiled units/bailouts or per-function inspect to stderr
  --json               Emit --stats / --inspect output as compact JSON on stderr
  -h, --help           Show this help message and exit

Subcommands:
  inspect              Snapshot bytecode, PrimIR, and dual-ISA ASM for mod:fn
  bisect               Bisect compile fuel across a target command"""


@dataclass(frozen=True, slots=True)
class _RunConfig:
    show_stats: bool = False
    inspect_all: bool = False
    inspect_names: tuple[str, ...] = ()
    as_json: bool = False
    explicit_script: bool = False

    @property
    def wants_report(self) -> bool:
        return self.show_stats or self.inspect_all or bool(self.inspect_names)


def _parse_cli_args(raw_args: Sequence[str]) -> tuple[_RunConfig, list[str], bool]:
    args = list(raw_args)
    show_stats = False
    inspect_all = False
    inspect_names: list[str] = []
    seen_names: set[str] = set()
    as_json = False
    explicit_script = False

    while args:
        tok = args[0]
        if tok in ("-h", "--help"):
            return _RunConfig(), [], True
        if tok == "--stats":
            args.pop(0)
            show_stats = True
        elif tok == "--inspect":
            args.pop(0)
            inspect_all = True
        elif tok.startswith("--inspect="):
            args.pop(0)
            raw_list = tok.split("=", 1)[1]
            parsed = [part.strip() for part in raw_list.split(",") if part.strip()]
            if not parsed:
                raise ValueError("--inspect= requires at least one function name")
            for name in parsed:
                if name not in seen_names:
                    seen_names.add(name)
                    inspect_names.append(name)
        elif tok == "--json":
            args.pop(0)
            as_json = True
        elif tok == "--":
            args.pop(0)
            explicit_script = True
            break
        elif tok in ("-m", "-c"):
            break
        elif tok.startswith("-"):
            raise ValueError(f"unknown option: {tok}")
        else:
            break

    cfg = _RunConfig(
        show_stats=show_stats,
        inspect_all=inspect_all,
        inspect_names=tuple(inspect_names),
        as_json=as_json,
        explicit_script=explicit_script,
    )
    if cfg.as_json and not cfg.wants_report:
        raise ValueError("--json requires --stats or --inspect")
    return cfg, args, False


def _iter_namespace_functions(
    namespace: Mapping[str, Any], *, owner_module: str | None
) -> Iterable[types.FunctionType]:
    for obj in namespace.values():
        if isinstance(obj, types.FunctionType):
            if owner_module is None or getattr(obj, "__module__", None) == owner_module:
                yield obj
        elif isinstance(obj, type):
            if owner_module is not None and getattr(obj, "__module__", None) != owner_module:
                continue
            for member in vars(obj).values():
                if isinstance(member, types.FunctionType):
                    yield member
                elif isinstance(member, (staticmethod, classmethod)):
                    fn = member.__func__
                    if isinstance(fn, types.FunctionType):
                        yield fn
                elif isinstance(member, property):
                    for accessor in (member.fget, member.fset, member.fdel):
                        if isinstance(accessor, types.FunctionType):
                            yield accessor


def _fn_matches(fn: types.FunctionType, target: str) -> bool:
    return fn.__qualname__ == target or fn.__name__ == target


def _unit_matches(unit: Mapping[str, Any], target: str) -> bool:
    qualname = str(unit.get("qualname", ""))
    return qualname == target or qualname.rsplit(".", 1)[-1] == target


def _normalize_unit(unit: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(unit)
    out["compiled"] = bool(int(out.get("specs", 0)) > 0)
    return out


def _sorted_compiled_units() -> list[dict[str, Any]]:
    units = [_normalize_unit(u) for u in _compiled_units()]
    units.sort(key=lambda u: (-int(u.get("native_ok_returns", 0)), str(u.get("qualname", ""))))
    return units


def _live_inspect_entry(fn: types.FunctionType, info: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "qualname": fn.__qualname__,
        "name": fn.__name__,
        "module": fn.__module__,
        "source": "live",
        **info,
    }


def _inspect_targets(
    targets: Sequence[str],
    run_globals: Mapping[str, Any],
    compiled_units: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    main_fns = list(_iter_namespace_functions(run_globals, owner_module="__main__"))
    matched: list[dict[str, Any]] = []
    missing: list[str] = []
    seen_ids: set[int] = set()
    seen_unit_qualnames: set[str] = set()
    loaded_mod_fns: list[types.FunctionType] | None = None

    for target in targets:
        found = False
        for fn in main_fns:
            if not _fn_matches(fn, target):
                continue
            found = True
            if id(fn) not in seen_ids:
                seen_ids.add(id(fn))
                seen_unit_qualnames.add(fn.__qualname__)
                matched.append(_live_inspect_entry(fn, v16.inspect(fn)))

        if not found:
            if loaded_mod_fns is None:
                loaded_mod_fns = []
                for mod in list(sys.modules.values()):
                    mod_name = getattr(mod, "__name__", None)
                    mod_dict = getattr(mod, "__dict__", None)
                    if not isinstance(mod_name, str) or not isinstance(mod_dict, dict):
                        continue
                    loaded_mod_fns.extend(
                        _iter_namespace_functions(mod_dict, owner_module=mod_name)
                    )
            for fn in loaded_mod_fns:
                if not _fn_matches(fn, target):
                    continue
                if id(fn) in seen_ids:
                    found = True
                    continue
                info = v16.inspect(fn)
                if info.get("compiled"):
                    found = True
                    seen_ids.add(id(fn))
                    seen_unit_qualnames.add(fn.__qualname__)
                    matched.append(_live_inspect_entry(fn, info))

        if not found:
            for unit in compiled_units:
                if not _unit_matches(unit, target):
                    continue
                found = True
                qname = str(unit.get("qualname", ""))
                if qname not in seen_unit_qualnames:
                    seen_unit_qualnames.add(qname)
                    entry = _normalize_unit(unit)
                    entry["source"] = "unit"
                    matched.append(entry)

        if not found:
            missing.append(target)

    return matched, missing


def _collect_report(cfg: _RunConfig, run_globals: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"schema": _REPORT_SCHEMA}
    if cfg.show_stats:
        payload["stats"] = v16.stats()
        payload["memory"] = _memory_report()
    compiled_units: list[dict[str, Any]] | None = None
    if cfg.inspect_all or cfg.inspect_names:
        compiled_units = _sorted_compiled_units()
    if cfg.inspect_all and compiled_units is not None:
        payload["compiled_units"] = compiled_units
        payload["top_bailouts"] = list(_top_bailouts(limit=_TOP_BAILOUTS_LIMIT))
    if cfg.inspect_names and compiled_units is not None:
        entries, missing = _inspect_targets(cfg.inspect_names, run_globals, compiled_units)
        payload["inspect"] = entries
        payload["missing"] = missing
    return payload


def _format_human_report(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    if "stats" in payload and "memory" in payload:
        st = payload["stats"]
        mem = payload["memory"]
        lines.append("[v16] stats")
        lines.append(
            f"  compiled_functions: {st.get('compiled_functions', 0):>6}    "
            f"tracked_functions: {st.get('tracked_functions', 0)}"
        )
        lines.append(
            f"  native_calls:       {st.get('native_calls', 0):>6}    "
            f"bailout_calls:     {st.get('bailout_calls', 0)}"
        )
        lines.append(
            f"  cutpoint_hits:      {st.get('cutpoint_hits', 0):>6}    "
            f"resume_steps:      {st.get('resume_steps', 0)}"
        )
        lines.append(
            f"  invalidations:      {st.get('watcher_invalidations', 0):>6}    "
            f"unit_allocs:       {st.get('unit_allocs', 0)}"
        )
        lines.append("[v16] memory")
        lines.append(
            f"  active_units:       {mem.get('active_units', 0):>6}    "
            f"reclaimed_units:   {mem.get('reclaimed_units', 0)}"
        )
        lines.append(
            f"  code_bytes:         {mem.get('code_bytes', 0):>6}    "
            f"live_syms:         {mem.get('live_syms', 0)}"
        )
        lines.append(f"  allocator_mode:     {str(mem.get('allocator_mode', '')):>6}")

    if "compiled_units" in payload:
        units = payload["compiled_units"]
        lines.append(f"[v16] compiled_units ({len(units)})")
        if units:
            lines.append(
                f"  {'qualname':<32} {'specs':>5} {'bytes':>7} "
                f"{'native':>8} {'deopt':>6} {'fallback':>8}"
            )
            for u in units:
                lines.append(
                    f"  {str(u.get('qualname', '')):<32} "
                    f"{int(u.get('specs', 0)):>5} {int(u.get('code_bytes', 0)):>7} "
                    f"{int(u.get('native_ok_returns', 0)):>8} "
                    f"{int(u.get('deopt_exits', 0)):>6} "
                    f"{int(u.get('stock_fallbacks', 0)):>8}"
                )
        else:
            lines.append("  (none)")

    if "top_bailouts" in payload:
        bailouts = payload["top_bailouts"]
        lines.append(f"[v16] top_bailouts ({len(bailouts)})")
        if bailouts:
            lines.append(
                f"  {'qualname':<32} {'deopt':>6} {'fallback':>8} {'native':>8} {'bytes':>7}"
            )
            for b in bailouts:
                lines.append(
                    f"  {str(b.get('qualname', '')):<32} "
                    f"{int(b.get('deopt_exits', 0)):>6} "
                    f"{int(b.get('stock_fallbacks', 0)):>8} "
                    f"{int(b.get('native_ok_returns', 0)):>8} "
                    f"{int(b.get('code_bytes', 0)):>7}"
                )
        else:
            lines.append("  (none)")

    if "inspect" in payload:
        for entry in payload["inspect"]:
            qname = entry.get("qualname", "<fn>")
            if entry.get("source") == "live":
                cm = entry.get("compile_metrics", {})
                compile_ms = float(cm.get("compile_ns", 0)) / 1_000_000.0
                lines.append(
                    f"[v16] inspect {qname} "
                    f"(compiled={entry.get('compiled')} active={entry.get('active')} "
                    f"bound={entry.get('vectorcall_bound')})"
                )
                lines.append(
                    f"  calls: native_ok={entry.get('native_ok_returns', 0)} "
                    f"deopt={entry.get('deopt_exits', 0)} "
                    f"fallback={entry.get('stock_fallbacks', 0)} "
                    f"guards_in_loop={entry.get('guards_in_loop', 0)}"
                )
                lines.append(
                    f"  code:  {cm.get('hot_code_bytes', 0)}B compile={compile_ms:.2f}ms "
                    f"nodes={cm.get('prim_nodes_initial', 0)}->{cm.get('prim_nodes_final', 0)} "
                    f"epochs={entry.get('deps', {}).get('watched_epochs', 0)}"
                )
                entries = entry.get("entries", [])
                if entries:
                    desc = ", ".join(
                        f"({','.join(e.get('param_types', ()))}) {e.get('code_bytes', 0)}B"
                        + (" [active]" if e.get("active") else " [stale]")
                        for e in entries
                    )
                    lines.append(f"  entries: {desc}")
                else:
                    lines.append("  entries: (none)")
            else:
                lines.append(
                    f"[v16] inspect {qname} (compiled={entry.get('compiled')} source=unit)"
                )
                lines.append(
                    f"  calls: native_ok={entry.get('native_ok_returns', 0)} "
                    f"deopt={entry.get('deopt_exits', 0)} "
                    f"fallback={entry.get('stock_fallbacks', 0)} "
                    f"specs={entry.get('specs', 0)} code={entry.get('code_bytes', 0)}B"
                )
        missing = payload.get("missing", ())
        if missing:
            lines.append(f"[v16] inspect missing: {', '.join(missing)}")

    return "\n".join(lines)


def _emit_report(cfg: _RunConfig, run_globals: Mapping[str, Any]) -> None:
    with v16.disabled():
        payload = _collect_report(cfg, run_globals)
        if cfg.as_json:
            print(json.dumps(payload, separators=(",", ":")), file=sys.stderr)
        else:
            text = _format_human_report(payload)
            if text:
                print(text, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] in _SUBCOMMANDS:
        if raw_args[0] == "inspect" and "" not in sys.path:
            sys.path.insert(0, "")
        return int(v16.debug.main(raw_args))

    try:
        cfg, args, show_help = _parse_cli_args(raw_args)
    except (ValueError, TypeError) as exc:
        print(f"v16: {exc}", file=sys.stderr)
        print(_USAGE, file=sys.stderr)
        return 2

    if show_help or (not args and not cfg.wants_report):
        print(_USAGE)
        return 0

    if not args:
        print("v16: missing script, -m module, or -c code", file=sys.stderr)
        print(_USAGE, file=sys.stderr)
        return 2

    is_module = not cfg.explicit_script and args[0] == "-m"
    is_code = not cfg.explicit_script and args[0] == "-c"
    if is_module and len(args) < 2:
        print("v16: -m requires a module name", file=sys.stderr)
        return 2
    if is_code and len(args) < 2:
        print("v16: -c requires a code string", file=sys.stderr)
        return 2

    if not v16.is_enabled():
        v16.enable()

    run_globals: dict[str, Any] = {}
    try:
        if is_module:
            if "" not in sys.path:
                sys.path.insert(0, "")
            mod_name = args[1]
            sys.argv = [mod_name, *args[2:]]
            run_globals = runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
        elif is_code:
            if "" not in sys.path:
                sys.path.insert(0, "")
            code_str = args[1]
            sys.argv = ["-c", *args[2:]]
            main_mod = types.ModuleType("__main__")
            main_mod.__builtins__ = builtins
            main_mod.__package__ = None
            main_mod.__spec__ = None
            run_globals = main_mod.__dict__
            prev_main = sys.modules.get("__main__")
            sys.modules["__main__"] = main_mod
            try:
                exec(compile(code_str, "<string>", "exec"), run_globals)
            finally:
                if prev_main is None:
                    sys.modules.pop("__main__", None)
                else:
                    sys.modules["__main__"] = prev_main
        else:
            script = args[0]
            script_dir = os.path.dirname(os.path.abspath(script))
            if os.path.isfile(script) and script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            sys.argv = args
            run_globals = runpy.run_path(script, run_name="__main__")
    finally:
        if cfg.wants_report:
            _emit_report(cfg, run_globals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
