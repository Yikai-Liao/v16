# SPDX-License-Identifier: MIT
"""Exercise the offline modules without loading v16's CPython 3.15 native extension."""

import gzip
import struct
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "v16"))
try:
    from _exporters import (
        V16_NO_LINE,
        PcLoc,
        PrimLoc,
        SymRecord,
        export_jitdump_from_records,
        export_pprof_from_records,
        live_symbols,
        parse_gperftools_cpu_profile,
    )
    from _lldb import format_v16_frame
finally:
    sys.path.pop(0)


def varint(stream):
    value = 0
    for shift in range(0, 70, 7):
        byte = next(stream)
        value |= (byte & 127) << shift
        if byte < 128:
            return value
    raise AssertionError("oversized protobuf varint")


def fields(raw):
    """Decode just the two wire types used in Profile, preserving repeated fields."""
    stream = iter(raw)
    result = {}
    while True:
        try:
            tag = varint(stream)
        except StopIteration:
            return result
        number, wire = divmod(tag, 8)
        value = varint(stream)
        if wire == 2:
            value = bytes(next(stream) for _ in range(value))
        elif wire != 0:
            raise AssertionError(f"unexpected wire type {wire}")
        result.setdefault(number, []).append(value)


def packed(raw):
    stream = iter(raw)
    result = []
    while True:
        try:
            result.append(varint(stream))
        except StopIteration:
            return result


def dump_events(raw):
    pos = 40
    while pos < len(raw):
        kind, size, stamp = struct.unpack_from("<IIQ", raw, pos)
        if size < 16 or pos + size > len(raw):
            raise AssertionError("invalid JITDUMP record size")
        yield kind, stamp, raw[pos + 16 : pos + size]
        pos += size


REC = SymRecord(
    0x1000,
    0x1020,
    100,
    0,
    "C.méthod",
    "module.py",
    (PcLoc(4, 1), PcLoc(10, 0), PcLoc(14, 2)),
    (PrimLoc(18, V16_NO_LINE), PrimLoc(12, 180), PrimLoc(30, 181)),
    30,
    4,
    2,
    ("guard", "add", "store"),
)
PCS = (0x1000, 0x1003, 0x1004, 0x1009, 0x100A, 0x101D, 0x101E, 0x101F, 0x1020, 0x1004)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.raw = self.folder / "samples.prof"
        words = (0, 3, 0, 10000, 0, 303, len(PCS), *PCS, 0, 1, 0)
        self.raw.write_bytes(struct.pack(f"<{len(words)}Q", *words) + b"mapped libraries\n")

    def test_cpu_profile(self):
        self.assertEqual(parse_gperftools_cpu_profile(self.raw.read_bytes()), [(303, PCS)])
        self.assertEqual(
            parse_gperftools_cpu_profile(b"# samples\n3: 0x1004 20\n1 0xFF"),
            [(3, (4100, 20)), (1, (255,))],
        )
        self.assertEqual(parse_gperftools_cpu_profile(struct.pack("<3Q", 4, 1, 99)), [(4, (99,))])
        for raw in [b"\0", struct.pack("<3Q", 1, 2, 4), b"-1 0x1", b"1:"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_gperftools_cpu_profile(raw)

    def test_profile(self):
        for mode in ("prim", "line"):
            with self.subTest(mode=mode):
                self.check_profile(mode)

    def check_profile(self, mode):
        path = self.folder / "out" / "profile.pb.gz"
        export_pprof_from_records([REC], self.raw, path, granularity=mode)
        data = path.read_bytes()
        export_pprof_from_records([REC], self.raw, path, granularity=mode)
        self.assertEqual(data, path.read_bytes())
        profile = fields(gzip.decompress(data))
        strings = [s.decode() for s in profile[6]]
        self.assertEqual(strings[0], "")
        kind = fields(profile[1][0])
        self.assertEqual([strings[kind[i][0]] for i in (1, 2)], ["samples", "count"])
        mapping = fields(profile[3][0])
        self.assertEqual((mapping[2][0], mapping[3][0]), (REC.start_pc, REC.end_pc))
        fns = {f[1][0]: strings[f[2][0]] for f in map(fields, profile[5])}
        locs = {loc[1][0]: loc for loc in map(fields, profile[4])}
        sample = fields(profile[2][0])
        self.assertEqual(packed(sample[2][0]), [303])
        stack = [locs[i] for i in packed(sample[1][0])]
        self.assertEqual(tuple(loc[3][0] for loc in stack), PCS)
        py = f"py::{REC.qualname}"
        for loc, op, lineno in zip(
            stack,
            [None, None, "add", "add", "guard", "store", None, None, None, "add"],
            [None, None, 180, 180, None, 181, None, None, None, 180],
            strict=True,
        ):
            if loc[3][0] == REC.end_pc:
                self.assertNotIn(2, loc)
                self.assertNotIn(4, loc)
                continue
            self.assertEqual(loc[2], mapping[1])
            lines = list(map(fields, loc[4]))
            names = [py] if mode == "line" or op is None else [f"v16::prim::{op}", py]
            self.assertEqual([fns[line[1][0]] for line in lines], names)
            for line in lines:
                self.assertEqual(line.get(2), [lineno] if lineno else None)

    def test_ambiguous_samples(self):
        with self.assertRaises(ValueError):
            export_pprof_from_records([REC, replace(REC, unload_mono_ns=200)], self.raw)
        with self.assertRaises(ValueError):
            export_pprof_from_records([REC], self.raw, granularity="unknown")

    def test_jitdump(self):
        code = bytes(range(32))

        def read_code(addr, size):
            self.assertIn(addr, (REC.start_pc, 0x2000))
            self.assertEqual(size, len(code))
            return code

        first = replace(REC, unload_mono_ns=150)
        second = replace(REC, start_pc=0x2000, end_pc=0x2020, load_mono_ns=130)
        dest = self.folder / "jit-42.dump"
        export_jitdump_from_records(
            [second, first], dest, pid=42, elf_machine=62, code_reader=read_code
        )
        raw = dest.read_bytes()
        self.assertEqual(struct.unpack_from("<6I2Q", raw), (0x4A695444, 2, 40, 62, 0, 42, 100, 0))
        events = list(dump_events(raw))
        self.assertEqual(
            [(k, t) for k, t, _ in events],
            [(2, 100), (0, 100), (2, 130), (0, 130), (1, 150)],
        )
        debug, load, unload = (events[i][2] for i in (0, 1, 4))
        filename = b"module.py\0"
        self.assertEqual(
            debug,
            struct.pack("<QQ", 0x1000, 2)
            + struct.pack("<Qii", 0x1004, 180, 0)
            + filename
            + struct.pack("<Qii", 0x100E, 181, 0)
            + filename,
        )
        pid, tid, vma, addr, size, index = struct.unpack_from("<IIQQQQ", load)
        self.assertEqual((pid, tid, vma, addr, size), (42, 42, 4096, 4096, 32))
        self.assertEqual(load[40:], f"py::{REC.qualname}\0".encode() + code)
        self.assertEqual(struct.unpack("<IIQQ", unload), (42, 42, addr, index))
        export_jitdump_from_records([first], dest, code_reader=read_code, perf_compatible=True)
        self.assertEqual(struct.unpack_from("<I", dest.read_bytes(), 4)[0], 1)
        self.assertEqual([k for k, _, _ in dump_events(dest.read_bytes())], [2, 0])

    def test_invalid_code(self):
        with self.assertRaises(ValueError):
            export_jitdump_from_records([replace(REC, unload_mono_ns=130)])
        with self.assertRaises(ValueError):
            export_jitdump_from_records([REC], code_reader=lambda addr, size: b"")
        with self.assertRaises(ValueError):
            replace(REC, pc_locs=(PcLoc(7, 3),))

    def test_symbol_snapshot(self):
        # An arena image with one inactive record followed by a live address reuse.
        arena = b"example\0mod.py\0\0" + struct.pack("<4IIiIi", 4, 1, 16, 0, 22, -1, 8, 55)
        pointers = (0, 8, 16, 32)
        tail = (*pointers, 2, 2, 30, 4, 2)
        old = struct.pack("<8Q3I2H", 4096, 4128, 100, 110, *tail)
        live = struct.pack("<8Q3I2H", 4096, 4128, 120, 0, *tail)
        records = live_symbols(
            old + live,
            lambda a, n: arena[a : a + n],
            lambda a: arena[a : arena.index(0, a)].decode(),
        )
        self.assertEqual(format_v16_frame(4100, records), "py::example +0x4 at mod.py:55 (bc=8)")
        self.assertEqual(format_v16_frame(4112, records), "py::example +0x10 at mod.py (bc=22)")

    def test_frame(self):
        self.assertIsNone(format_v16_frame(0x1020, [REC]))
        self.assertIsNone(format_v16_frame(0x1004, [replace(REC, unload_mono_ns=160)]))
        self.assertEqual(
            format_v16_frame(0x1004, [REC]),
            "py::C.méthod +0x4 at module.py:180 (bc=12) v16::prim::add",
        )
        for pc in (0x1000, 0x1003, 0x101E, 0x101F):
            self.assertNotIn("module.py", format_v16_frame(pc, [REC]))
        self.assertNotIn("module.py:", format_v16_frame(0x100B, [REC]))


if __name__ == "__main__":
    unittest.main()
