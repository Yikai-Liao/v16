"""uv-friendly zero-intrusion CLI runner: `uv run fulmen script.py` or `fulmen -m pytest`."""

from __future__ import annotations
import runpy
import sys
import fulmen


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    warmup = 2
    while args and args[0].startswith("--warmup="):
        warmup = int(args.pop(0).split("=", 1)[1])

    if not args or args[0] in ("-h", "--help"):
        print("Usage: fulmen [--warmup=N] [-m module | script.py] [args...]")
        return 0

    fulmen.enable(warmup=warmup)
    if args[0] == "-m":
        if len(args) < 2:
            print("fulmen: -m requires a module name", file=sys.stderr)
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
