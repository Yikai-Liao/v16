# SPDX-License-Identifier: MIT
"""Load with 'command script import /path/to/_exporters.py' in a stopped 64-bit target."""
from collections.abc import Sequence

if __package__ and __package__ != "_exporters":
    from ._exporters import SYM_LAYOUT, SymRecord, live_symbols
else:
    from _exporters import SYM_LAYOUT, SymRecord, live_symbols


def format_v16_frame(pc: int, sym_records: Sequence[SymRecord]) -> str | None:
    for rec in sym_records:
        if not rec.unload_mono_ns and rec.start_pc <= pc < rec.end_pc:
            idx = rec.prim_at(pc)
            name = f"py::{rec.qualname} +0x{pc - rec.start_pc:x}"
            if idx is None:
                return name
            loc = rec.prim_locs[idx]
            src = f"{rec.filename}:{loc.py_lineno}" if loc.py_lineno > 0 else rec.filename
            op = f" v16::prim::{rec.prim_op_names[idx]}" if rec.prim_op_names else ""
            return f"{name} at {src} (bc={loc.bc_offset}){op}"
    return None


def _snapshot(process):
    import lldb
    error = lldb.SBError()
    frame = process.selected_thread.selected_frame
    options = lldb.SBExpressionOptions()
    options.SetTryAllThreads(False)
    options.SetTimeoutInMicroSeconds(1000000)

    def copy(addr, count):
        ptr = f"(struct v16_sym_record*){addr}ULL"
        expr = f"(unsigned long)v16_copy_sym_records({ptr}, {count}ULL)"
        value = frame.EvaluateExpression(expr, options)
        if value.error.Fail():
            raise RuntimeError(value.error.GetCString())
        return value.unsigned

    def read(fn, addr, length):
        data = fn(addr, length, error)
        if error.Fail():
            raise RuntimeError(error.GetCString())
        return data

    count = copy(0, 0)
    if not count:
        return ()
    perms = lldb.ePermissionsWritable | lldb.ePermissionsReadable
    addr = process.AllocateMemory(count * SYM_LAYOUT.size, perms, error)
    if error.Fail():
        raise RuntimeError(error.GetCString())
    try:
        raw = read(process.ReadMemory, addr, copy(addr, count) * SYM_LAYOUT.size)
    finally:
        process.DeallocateMemory(addr)
    return live_symbols(raw, lambda a, n: read(process.ReadMemory, a, n),
                        lambda a: read(process.ReadCStringFromMemory, a, 65536))


def backtrace(debugger, command, result, _):
    process = debugger.GetSelectedTarget().process
    records = _snapshot(process)
    for frame in process.selected_thread:
        label = format_v16_frame(frame.pc, records)
        result.AppendMessage(f"#{frame.idx} {label}" if label else str(frame))


def disassemble(debugger, command, result, _):
    process = debugger.GetSelectedTarget().process
    pc = int(command, 0) if command.strip() else process.selected_thread.selected_frame.pc
    result.AppendMessage(format_v16_frame(pc, _snapshot(process)) or hex(pc))
    debugger.HandleCommand(f"disassemble -s {pc:#x} -c 12")


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(f"command script add -f {__name__}.backtrace v16-bt")
    debugger.HandleCommand(f"command script add -f {__name__}.disassemble v16-dis")
