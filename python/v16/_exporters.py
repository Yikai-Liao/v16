# SPDX-License-Identifier: MIT
"""Offline readers of the 64-bit substrate symbol snapshot. No native module required."""

from __future__ import annotations

import gzip
import os
import struct
import time
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal

type PathLike = str | os.PathLike[str]
type Sample = tuple[int, tuple[int, ...]]
V16_NO_LINE = -1


@dataclass(frozen=True, slots=True)
class PcLoc:
    code_offset: int
    prim_idx: int


@dataclass(frozen=True, slots=True)
class PrimLoc:
    bc_offset: int
    py_lineno: int


@dataclass(frozen=True, slots=True)
class SymRecord:
    start_pc: int
    end_pc: int
    load_mono_ns: int
    unload_mono_ns: int
    qualname: str
    filename: str
    pc_locs: Sequence[PcLoc]
    prim_locs: Sequence[PrimLoc]
    epilogue_offset: int
    prologue_bytes: int
    epilogue_bytes: int
    prim_op_names: Sequence[str] = ()

    def __post_init__(self) -> None:
        size = self.end_pc - self.start_pc
        if not 0 < self.start_pc < self.end_pc < 1 << 64:
            raise ValueError("invalid native code range")
        if not 0 <= self.prologue_bytes <= self.epilogue_offset <= size:
            raise ValueError("invalid prologue or epilogue offset")
        if not 0 <= self.epilogue_bytes <= size - self.epilogue_offset:
            raise ValueError("epilogue exceeds native code range")
        if not (0 <= self.load_mono_ns < 1 << 64 and 0 <= self.unload_mono_ns < 1 << 64):
            raise ValueError("invalid monotonic timestamp")
        if self.unload_mono_ns and self.unload_mono_ns < self.load_mono_ns:
            raise ValueError("unload precedes load")
        if self.prim_op_names and len(self.prim_op_names) != len(self.prim_locs):
            raise ValueError("expected one op name per primitive")
        for loc in self.prim_locs:
            if not 0 <= loc.bc_offset < 1 << 32 or not -(1 << 31) <= loc.py_lineno < 1 << 31:
                raise ValueError("invalid primitive location")
        previous = -1
        for loc in self.pc_locs:
            if not previous < loc.code_offset < size or not 0 <= loc.prim_idx < len(self.prim_locs):
                raise ValueError("invalid PC location table")
            previous = loc.code_offset

    def prim_at(self, pc: int) -> int | None:
        """Resolve a body PC by predecessor. Frame setup and teardown own no source line."""
        offset = pc - self.start_pc
        if not self.prologue_bytes <= offset < self.epilogue_offset:
            return None
        i = bisect_right(self.pc_locs, offset, key=lambda loc: loc.code_offset)
        return self.pc_locs[i - 1].prim_idx if i else None


def _destination(path: PathLike | None, name: str) -> Path:
    dest = Path.home() / ".cache" / "v16" / "profiles" / name if path is None else Path(path)
    dest = dest.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def parse_gperftools_cpu_profile(raw_bytes: bytes) -> list[Sample]:
    """Read little-endian 64-bit CPU samples or text lines of the form 'count: pc pc ...'."""
    samples: list[Sample] = []
    if b"\0" not in raw_bytes:
        for line in raw_bytes.splitlines():
            fields = line.partition(b"#")[0].replace(b":", b" ").split()
            if not fields:
                continue
            count = int(fields[0])
            pcs = tuple(int(pc, 0) for pc in fields[1:])
            if not 0 < count < 1 << 63 or not pcs or any(not 0 <= pc < 1 << 64 for pc in pcs):
                raise ValueError("invalid text sample")
            samples.append((count, pcs))
        return samples

    pos = 0
    while pos < len(raw_bytes):
        if len(raw_bytes) - pos < 16:
            raise ValueError("truncated CPU sample header")
        count, depth = struct.unpack_from("<QQ", raw_bytes, pos)
        pos += 16
        if not 0 < depth <= (len(raw_bytes) - pos) // 8 or count >= 1 << 63:
            raise ValueError("invalid CPU sample count or depth")
        pcs = struct.unpack_from(f"<{depth}Q", raw_bytes, pos)
        pos += depth * 8
        if count:
            samples.append((count, pcs))
        elif pcs == (0,):
            break  # The trailer is followed by a text memory map.
        elif pos != 40 or depth != 3 or pcs[0] != 0:
            raise ValueError("invalid CPU profile header or trailer")
    return samples


def _varint(value: int) -> bytes:
    if not -(1 << 63) <= value < 1 << 64:
        raise OverflowError("protobuf integer outside 64-bit range")
    value &= (1 << 64) - 1  # int64 is two's complement, not zigzag.
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _integer(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _bytes(field: int, data: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(data)) + data


def _packed(field: int, values: Iterable[int]) -> bytes:
    return _bytes(field, b"".join(map(_varint, values)))


def export_pprof_from_records(
    sym_records: Sequence[SymRecord],
    raw_prof_path: PathLike,
    out_pb_gz_path: PathLike | None = None,
    *,
    granularity: Literal["line", "prim"] = "line",
) -> Path:
    """Encode perftools.profiles.Profile with leaf-first stacks and innermost lines first."""
    if granularity not in ("line", "prim"):
        raise ValueError("granularity must be 'line' or 'prim'")
    records = sorted(sym_records, key=lambda r: r.start_pc)
    if any(a.end_pc > b.start_pc for a, b in pairwise(records)):
        raise ValueError("untimed CPU samples require disjoint code ranges")
    strings = {"": 0}
    functions: dict[tuple[str, str], int] = {}
    locations: dict[int, int] = {}

    def string(text: str) -> int:
        return strings.setdefault(text, len(strings))

    sample_type = _integer(1, string("samples")) + _integer(2, string("count"))
    profile = bytearray(_bytes(1, sample_type))

    def line(name: str, filename: str, lineno: int) -> bytes:
        key = (name, filename)
        if key not in functions:
            fn_id = functions[key] = len(functions) + 1
            fn = _integer(1, fn_id) + _integer(2, string(name)) + _integer(3, string(name))
            profile.extend(_bytes(5, fn + _integer(4, string(filename))))
        data = _integer(1, functions[key])
        if lineno > 0:
            data += _integer(2, lineno)
        return _bytes(4, data)

    for mapping_id, rec in enumerate(records, 1):
        mapping = _integer(1, mapping_id) + _integer(2, rec.start_pc) + _integer(3, rec.end_pc)
        mapping += _integer(5, string(rec.filename)) + _integer(7, 1) + _integer(8, 1)
        mapping += _integer(9, int(any(loc.py_lineno > 0 for loc in rec.prim_locs)))
        mapping += _integer(10, int(granularity == "prim" and bool(rec.prim_op_names)))
        profile.extend(_bytes(3, mapping))

    def location(pc: int) -> int:
        if pc in locations:
            return locations[pc]
        loc_id = locations[pc] = len(locations) + 1
        loc = _integer(1, loc_id) + _integer(3, pc)
        i = bisect_right(records, pc, key=lambda r: r.start_pc)
        if i and pc < records[i - 1].end_pc:
            rec = records[i - 1]
            loc += _integer(2, i)
            idx = rec.prim_at(pc)
            lineno = V16_NO_LINE if idx is None else rec.prim_locs[idx].py_lineno
            if granularity == "prim" and idx is not None and rec.prim_op_names:
                loc += line(f"v16::prim::{rec.prim_op_names[idx]}", rec.filename, lineno)
            loc += line(f"py::{rec.qualname}", rec.filename, lineno)
        profile.extend(_bytes(4, loc))
        return loc_id

    for count, pcs in parse_gperftools_cpu_profile(Path(raw_prof_path).read_bytes()):
        sample = _packed(1, map(location, pcs)) + _packed(2, [count])
        profile.extend(_bytes(2, sample))
    for text in strings:
        profile.extend(_bytes(6, text.encode()))
    dest = _destination(out_pb_gz_path, "profile.pb.gz")
    dest.write_bytes(gzip.compress(profile, compresslevel=9, mtime=0))
    return dest


def _record(kind: int, stamp: int, payload: bytes) -> bytes:
    return struct.pack("<IIQ", kind, 16 + len(payload), stamp) + payload


def _cstring(text: str) -> bytes:
    if "\0" in text:
        raise ValueError("embedded NUL in JITDUMP string")
    return text.encode() + b"\0"


def _debug_info(rec: SymRecord) -> bytes:
    entries = bytearray()
    count = 0
    filename = _cstring(rec.filename)
    # A location covering entry can extend into the body. Emit it only from the
    # first body instruction, without attributing the prologue to that line.
    for i, loc in enumerate(rec.pc_locs):
        offset = loc.code_offset
        if offset < rec.prologue_bytes:
            if i + 1 < len(rec.pc_locs) and rec.pc_locs[i + 1].code_offset <= rec.prologue_bytes:
                continue
            offset = rec.prologue_bytes
        lineno = rec.prim_locs[loc.prim_idx].py_lineno
        if offset < rec.epilogue_offset and lineno > 0:
            entries.extend(struct.pack("<Qii", rec.start_pc + offset, lineno, 0))
            entries.extend(filename)
            count += 1
    return struct.pack("<QQ", rec.start_pc, count) + entries


def export_jitdump_from_records(
    sym_records: Sequence[SymRecord],
    out_dump_path: PathLike | None = None,
    *,
    pid: int | None = None,
    elf_machine: int | None = None,
    code_reader: Callable[[int, int], bytes] | None = None,
    perf_compatible: bool = False,
) -> Path:
    """Write timestamp-ordered loads and V16 v2 unloads.

    For Linux perf inject -j use perf_compatible=True. Its v1 header assigns ID 1 to
    MOVE and has no unload event. Supply code_reader(address, size) for archived code.
    Live reads require the caller to pin the current process's code until export ends.
    """
    if pid is None:
        pid = os.getpid()
    if elf_machine is None:
        elf_machine = {"x86_64": 62, "aarch64": 183, "arm64": 183}[os.uname().machine]

    def read_live(address: int, size: int) -> bytes:
        with open("/proc/self/mem", "rb", buffering=0) as mem:
            return os.pread(mem.fileno(), size, address)

    events: list[tuple[int, bytes]] = []
    for index, rec in enumerate(sym_records, 1):
        addr, size = rec.start_pc, rec.end_pc - rec.start_pc
        if code_reader is None and (pid != os.getpid() or rec.unload_mono_ns):
            raise ValueError("foreign or retired code requires a snapshot reader")
        code = read_live(addr, size) if code_reader is None else code_reader(addr, size)
        if len(code) != size:
            raise ValueError("code size differs from symbol range")
        stamp = rec.load_mono_ns
        load = struct.pack("<IIQQQQ", pid, pid, addr, addr, size, index)
        load += _cstring(f"py::{rec.qualname}") + code
        events.append((stamp, _record(2, stamp, _debug_info(rec)) + _record(0, stamp, load)))
        if rec.unload_mono_ns and not perf_compatible:
            unload = struct.pack("<IIQQ", pid, pid, addr, index)
            events.append((rec.unload_mono_ns, _record(1, rec.unload_mono_ns, unload)))
    events.sort(key=lambda event: event[0])
    start = events[0][0] if events else time.monotonic_ns()
    version = 1 if perf_compatible else 2
    header = struct.pack("<6I2Q", 0x4A695444, version, 40, elf_machine, 0, pid, start, 0)
    dest = _destination(out_dump_path, f"jit-{pid}.dump")
    with dest.open("wb") as stream:
        stream.write(header)
        stream.writelines(data for _, data in events)
    return dest


# 64-bit v16_sym_record from substrate/debug.hpp. The name and location pointers
# borrow storage from the append-only symbol arena in the stopped process.
SYM_LAYOUT = struct.Struct("<8Q3I2H")


def live_symbols(
    raw: bytes,
    read: Callable[[int, int], bytes],
    string: Callable[[int], str],
) -> tuple[SymRecord, ...]:
    records = []
    for row in SYM_LAYOUT.iter_unpack(raw):
        start, end, load, unload, name, file, pcs, ops, n, m, ep, pre, post = row
        if unload:
            continue
        pc_locs = struct.iter_unpack("<II", read(pcs, n * 8)) if n else ()
        prim_locs = struct.iter_unpack("<Ii", read(ops, m * 8)) if m else ()
        records.append(
            SymRecord(
                start,
                end,
                load,
                unload,
                string(name),
                string(file),
                tuple(PcLoc(*p) for p in pc_locs),
                tuple(PrimLoc(*p) for p in prim_locs),
                ep,
                pre,
                post,
            )
        )
    return tuple(records)


def __lldb_init_module(debugger, internal_dict):
    """LLDB reserves '_lldb' for its native bindings. Import this file as the entry point."""
    from importlib.util import module_from_spec, spec_from_file_location

    global commands
    spec = spec_from_file_location(f"{__name__}.commands", Path(__file__).with_name("_lldb.py"))
    commands = module_from_spec(spec)
    spec.loader.exec_module(commands)
    commands.__lldb_init_module(debugger, internal_dict)
