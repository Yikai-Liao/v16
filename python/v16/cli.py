# SPDX-License-Identifier: MIT
"""uv-friendly zero-intrusion CLI runner: `uv run v16 script.py` or `v16 -m pytest`."""

from __future__ import annotations

import runpy
import sys

import v16
from ._options import parse_cli_options

_USAGE = (
    "Usage: v16 [--warmup=N] [--[no-]type-hints] [--[no-]parallel-loops] "
    "[-m module | -c code | script.py] [args...]"
)


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    try:
        opts, args, show_help = parse_cli_options(raw_args)
    except (ValueError, TypeError) as exc:
        print(f"v16: {exc}", file=sys.stderr)
        print(_USAGE, file=sys.stderr)
        return 2

    if show_help or not args:
        print(_USAGE)
        return 0

    v16.enable(
        warmup=opts.warmup,
        type_hints=opts.type_hints,
        parallel_loops=opts.parallel_loops,
    )
    if args[0] == "-m":
        if len(args) < 2:
            print("v16: -m requires a module name", file=sys.stderr)
            return 2
        mod_name = args[1]
        sys.argv = [mod_name, *args[2:]]
        runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
    elif args[0] == "-c":
        code_str = args[1] if len(args) > 1 else ""
        sys.argv = ["-c", *args[2:]]
        exec(compile(code_str, "<string>", "exec"), {"__name__": "__main__"})
    else:
        script = args[0]
        sys.argv = args
        runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
