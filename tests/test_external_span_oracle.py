"""Differential Oracle #4: Python reference vs V16 ExternalSpan (PEP 3118 + Arrow C Data/Stream).

Verifies all PEP 3118 validation rules and all 6 Apache Arrow PyCapsule / C Stream ABI fixes:
  1. Separate `parent_validity_bits` (never aliases `aux_data` UTF-8 char payload);
  2. StructArray `parent->buffers[0]` indexed by `parent->offset` ONLY, child buffers indexed
     by `parent->offset + child->offset`, validating `child->length >= parent->offset + parent->length`;
  3. Consumed capsules (`release == NULL`) cleanly rejected before reading any field;
  4. `ArrowStream` exact `schema.release == 1`, `batch.release == 1` per batch, `stream.release == 1`;
  5. Null-pointer arithmetic guards (`len == 0 && buffers[1] == NULL`, empty-string UTF-8 `buffers[2] == NULL`);
  6. Mid-loop exception preserves exact raised exception while unwinding `TlsSpanNursery` to depth 0.
"""

from __future__ import annotations

import array
import ctypes
import gc
import struct
import sys
import unittest
from typing import Any

import numpy as np

import cwheel_probe
import v16.debug

SPAN_REQ_READONLY = 0
SPAN_REQ_WRITABLE = 1 << 0
SPAN_REQ_CONTIGUOUS_1D = 1 << 1
SPAN_REQ_REJECT_NULLS = 1 << 2

# ---------------------------------------------------------------------------
# Portable Apache Arrow C Data & C Stream ctypes builders (zero libarrow dep)
# ---------------------------------------------------------------------------
_PyCapsule_Destructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PyCapsule_Destructor]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p


class ArrowSchema(ctypes.Structure):
    pass


_SchemaReleaseFn = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))

ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", _SchemaReleaseFn),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    pass


_ArrayReleaseFn = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))

ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", _ArrayReleaseFn),
    ("private_data", ctypes.c_void_p),
]


class ArrowArrayStream(ctypes.Structure):
    pass


_StreamGetSchemaFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowSchema)
)
_StreamGetNextFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowArray)
)
_StreamGetLastErrFn = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(ArrowArrayStream))
_StreamReleaseFn = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArrayStream))

ArrowArrayStream._fields_ = [
    ("get_schema", _StreamGetSchemaFn),
    ("get_next", _StreamGetNextFn),
    ("get_last_error", _StreamGetLastErrFn),
    ("release", _StreamReleaseFn),
    ("private_data", ctypes.c_void_p),
]


def _pack_bitmap(bits: list[bool]) -> bytes:
    out = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


class _ManagedArrowHolder:
    """Keeps ctypes buffers/callbacks alive and records exact release counts."""

    def __init__(self) -> None:
        self.keepalive: list[Any] = []
        self.schema_releases = 0
        self.array_releases = 0
        self.stream_releases = 0
        self.batch_releases: list[int] = []

    def _make_schema_release(self) -> _SchemaReleaseFn:
        def _rel(ptr: Any) -> None:
            self.schema_releases += 1
            ptr.contents.release = _SchemaReleaseFn(0)

        cb = _SchemaReleaseFn(_rel)
        self.keepalive.append(cb)
        return cb

    def _make_array_release(self, batch_slot: int | None = None) -> _ArrayReleaseFn:
        def _rel(ptr: Any) -> None:
            self.array_releases += 1
            if batch_slot is not None:
                self.batch_releases[batch_slot] += 1
            ptr.contents.release = _ArrayReleaseFn(0)

        cb = _ArrayReleaseFn(_rel)
        self.keepalive.append(cb)
        return cb

    def build_primitive(
        self,
        fmt: bytes,
        raw_values: bytes | None,
        *,
        length: int,
        offset: int = 0,
        validity: list[bool] | None = None,
        null_count: int | None = None,
        consumed_schema: bool = False,
        consumed_array: bool = False,
    ) -> tuple[ArrowSchema, ArrowArray]:
        fmt_buf = ctypes.create_string_buffer(fmt)
        self.keepalive.append(fmt_buf)

        sc = ArrowSchema()
        sc.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        sc.release = _SchemaReleaseFn(0) if consumed_schema else self._make_schema_release()

        buf0 = None
        if validity is not None:
            bm = _pack_bitmap(validity)
            bm_buf = ctypes.create_string_buffer(bm, len(bm))
            self.keepalive.append(bm_buf)
            buf0 = ctypes.addressof(bm_buf)
            if null_count is None:
                null_count = sum(1 for b in validity[offset : offset + length] if not b)
        elif null_count is None:
            null_count = 0

        buf1 = None
        if raw_values is not None:
            val_buf = ctypes.create_string_buffer(raw_values, max(len(raw_values), 1))
            self.keepalive.append(val_buf)
            buf1 = ctypes.addressof(val_buf)

        bufs = (ctypes.c_void_p * 2)(buf0 or 0, buf1 or 0)
        self.keepalive.append(bufs)

        arr = ArrowArray()
        arr.length = length
        arr.null_count = null_count
        arr.offset = offset
        arr.n_buffers = 2
        arr.buffers = bufs
        arr.release = _ArrayReleaseFn(0) if consumed_array else self._make_array_release()
        self.keepalive.extend([sc, arr])
        return sc, arr

    def build_utf8(
        self,
        strings: list[str],
        *,
        large: bool = False,
        length: int | None = None,
        offset: int = 0,
        validity: list[bool] | None = None,
        null_count: int | None = None,
        force_null_char_buf: bool = False,
    ) -> tuple[ArrowSchema, ArrowArray]:
        fmt = b"U" if large else b"u"
        off_fmt = "<q" if large else "<i"
        fmt_buf = ctypes.create_string_buffer(fmt)
        self.keepalive.append(fmt_buf)

        sc = ArrowSchema()
        sc.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        sc.release = self._make_schema_release()

        offsets = [0]
        payload = bytearray()
        for s in strings:
            b = s.encode("utf-8")
            payload.extend(b)
            offsets.append(len(payload))

        off_bytes = b"".join(struct.pack(off_fmt, o) for o in offsets)
        off_buf = ctypes.create_string_buffer(off_bytes, len(off_bytes))
        self.keepalive.append(off_buf)

        buf0 = 0
        if validity is not None:
            bm = _pack_bitmap(validity)
            bm_buf = ctypes.create_string_buffer(bm, len(bm))
            self.keepalive.append(bm_buf)
            buf0 = ctypes.addressof(bm_buf)
            if null_count is None:
                eff_len = (len(strings) - offset) if length is None else length
                null_count = sum(1 for b in validity[offset : offset + eff_len] if not b)
        elif null_count is None:
            null_count = 0

        if force_null_char_buf or len(payload) == 0:
            buf2 = 0
        else:
            ch_buf = ctypes.create_string_buffer(bytes(payload), len(payload))
            self.keepalive.append(ch_buf)
            buf2 = ctypes.addressof(ch_buf)

        bufs = (ctypes.c_void_p * 3)(buf0, ctypes.addressof(off_buf), buf2)
        self.keepalive.append(bufs)

        arr = ArrowArray()
        arr.length = (len(strings) - offset) if length is None else length
        arr.null_count = null_count
        arr.offset = offset
        arr.n_buffers = 3
        arr.buffers = bufs
        arr.release = self._make_array_release()
        self.keepalive.extend([sc, arr])
        return sc, arr

    def build_raw_utf8(
        self,
        offsets: list[int],
        payload: bytes | None,
        *,
        large: bool = False,
        offset: int = 0,
        length: int | None = None,
    ) -> tuple[ArrowSchema, ArrowArray]:
        fmt = b"U" if large else b"u"
        off_fmt = "<q" if large else "<i"
        fmt_buf = ctypes.create_string_buffer(fmt)
        self.keepalive.append(fmt_buf)

        sc = ArrowSchema()
        sc.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        sc.release = self._make_schema_release()

        off_bytes = b"".join(struct.pack(off_fmt, o) for o in offsets)
        off_buf = ctypes.create_string_buffer(off_bytes, len(off_bytes))
        self.keepalive.append(off_buf)

        buf2 = 0
        if payload is not None:
            ch_buf = ctypes.create_string_buffer(payload, max(1, len(payload)))
            self.keepalive.append(ch_buf)
            buf2 = ctypes.addressof(ch_buf)

        bufs = (ctypes.c_void_p * 3)(0, ctypes.addressof(off_buf), buf2)
        self.keepalive.append(bufs)

        arr = ArrowArray()
        arr.length = (len(offsets) - 1 - offset) if length is None else length
        arr.null_count = 0
        arr.offset = offset
        arr.n_buffers = 3
        arr.buffers = bufs
        arr.release = self._make_array_release()
        self.keepalive.extend([sc, arr])
        return sc, arr

    def build_struct(
        self,
        children: list[tuple[ArrowSchema, ArrowArray]],
        *,
        length: int,
        offset: int = 0,
        parent_validity: list[bool] | None = None,
        null_count: int | None = None,
    ) -> tuple[ArrowSchema, ArrowArray]:
        fmt_buf = ctypes.create_string_buffer(b"+s")
        self.keepalive.append(fmt_buf)

        n = len(children)
        sc_ptrs = (ctypes.POINTER(ArrowSchema) * n)(*(ctypes.pointer(c[0]) for c in children))
        ar_ptrs = (ctypes.POINTER(ArrowArray) * n)(*(ctypes.pointer(c[1]) for c in children))
        self.keepalive.extend([sc_ptrs, ar_ptrs])

        sc = ArrowSchema()
        sc.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        sc.n_children = n
        sc.children = sc_ptrs
        sc.release = self._make_schema_release()

        buf0 = 0
        if parent_validity is not None:
            bm = _pack_bitmap(parent_validity)
            bm_buf = ctypes.create_string_buffer(bm, len(bm))
            self.keepalive.append(bm_buf)
            buf0 = ctypes.addressof(bm_buf)
            if null_count is None:
                null_count = sum(1 for b in parent_validity[offset : offset + length] if not b)
        elif null_count is None:
            null_count = 0

        bufs = (ctypes.c_void_p * 1)(buf0)
        self.keepalive.append(bufs)

        arr = ArrowArray()
        arr.length = length
        arr.null_count = null_count
        arr.offset = offset
        arr.n_buffers = 1
        arr.buffers = bufs
        arr.n_children = n
        arr.children = ar_ptrs
        arr.release = self._make_array_release()
        self.keepalive.extend([sc, arr])
        return sc, arr

    def wrap_array_exporter(self, sc: ArrowSchema, arr: ArrowArray) -> Any:
        def _sc_dtor(cap: Any) -> None:
            p = _PyCapsule_GetPointer(cap, b"arrow_schema")
            if p:
                s = ctypes.cast(p, ctypes.POINTER(ArrowSchema))
                if bool(s.contents.release):
                    s.contents.release(s)

        def _ar_dtor(cap: Any) -> None:
            p = _PyCapsule_GetPointer(cap, b"arrow_array")
            if p:
                a = ctypes.cast(p, ctypes.POINTER(ArrowArray))
                if bool(a.contents.release):
                    a.contents.release(a)

        cb_sc = _PyCapsule_Destructor(_sc_dtor)
        cb_ar = _PyCapsule_Destructor(_ar_dtor)
        self.keepalive.extend([cb_sc, cb_ar])

        holder = self

        class _Exporter:
            def __arrow_c_array__(self_exp: Any, requested_schema: Any = None) -> tuple[Any, Any]:
                _ = holder
                c_sc = _PyCapsule_New(ctypes.addressof(sc), b"arrow_schema", cb_sc)
                c_ar = _PyCapsule_New(ctypes.addressof(arr), b"arrow_array", cb_ar)
                return (c_sc, c_ar)

        return _Exporter()

    def wrap_stream_exporter(
        self,
        schema_builder: Any,
        batch_builders: list[Any],
        *,
        consumed_stream: bool = False,
    ) -> Any:
        self.batch_releases = [0] * len(batch_builders)
        cursor = [0]

        def _get_schema(_stream_p: Any, out_schema: Any) -> int:
            sc = schema_builder()
            ctypes.memmove(out_schema, ctypes.addressof(sc), ctypes.sizeof(ArrowSchema))
            sc.release = _SchemaReleaseFn(0)
            return 0

        def _get_next(_stream_p: Any, out_arr: Any) -> int:
            idx = cursor[0]
            if idx >= len(batch_builders):
                ctypes.memset(out_arr, 0, ctypes.sizeof(ArrowArray))
                return 0
            cursor[0] = idx + 1
            arr = batch_builders[idx](idx)
            ctypes.memmove(out_arr, ctypes.addressof(arr), ctypes.sizeof(ArrowArray))
            arr.release = _ArrayReleaseFn(0)
            return 0

        def _get_last_err(_stream_p: Any) -> bytes:
            return b""

        def _stream_rel(ptr: Any) -> None:
            self.stream_releases += 1
            ptr.contents.release = _StreamReleaseFn(0)

        cb_gs = _StreamGetSchemaFn(_get_schema)
        cb_gn = _StreamGetNextFn(_get_next)
        cb_ge = _StreamGetLastErrFn(_get_last_err)
        cb_sr = _StreamReleaseFn(_stream_rel)
        self.keepalive.extend([cb_gs, cb_gn, cb_ge, cb_sr])

        stream = ArrowArrayStream()
        stream.get_schema = cb_gs
        stream.get_next = cb_gn
        stream.get_last_error = cb_ge
        stream.release = _StreamReleaseFn(0) if consumed_stream else cb_sr
        self.keepalive.append(stream)

        def _st_dtor(cap: Any) -> None:
            p = _PyCapsule_GetPointer(cap, b"arrow_array_stream")
            if p:
                st = ctypes.cast(p, ctypes.POINTER(ArrowArrayStream))
                if bool(st.contents.release):
                    st.contents.release(st)

        cb_dtor = _PyCapsule_Destructor(_st_dtor)
        self.keepalive.append(cb_dtor)

        class _StreamExporter:
            def __arrow_c_stream__(self_exp: Any, requested_schema: Any = None) -> Any:
                return _PyCapsule_New(ctypes.addressof(stream), b"arrow_array_stream", cb_dtor)

        return _StreamExporter()


class TestExternalSpanOracle(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertEqual(v16.debug.span_nursery_depth(), 0)

    def test_pep3118_ndim_strides_and_writable_guards(self) -> None:
        # ndim=0 rejected, ndim=1 accepted, ndim=2 rejected
        a0 = np.array(3.14, dtype=np.float64)
        a1 = np.array([1.5, -2.25, 4.0, 8.5], dtype=np.float64)
        a2 = np.zeros((2, 3), dtype=np.float64)

        self.assertFalse(v16.debug.probe_external_span(a0)["ok"])
        self.assertFalse(v16.debug.probe_external_span(a2)["ok"])

        res1 = v16.debug.probe_external_span(a1, req_flags=SPAN_REQ_WRITABLE | SPAN_REQ_CONTIGUOUS_1D)
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["dtype"], "f64")
        self.assertTrue(res1["writable"])
        self.assertEqual(res1["byte_stride"], 8)
        self.assertEqual(res1["values"], a1.tolist())

        # Negative stride: accepted readonly (non-contiguous), rejected writable & contiguous
        rev = a1[::-1]
        res_rev_ro = v16.debug.probe_external_span(rev, req_flags=SPAN_REQ_READONLY)
        self.assertTrue(res_rev_ro["ok"])
        self.assertEqual(res_rev_ro["byte_stride"], -8)
        self.assertEqual(res_rev_ro["values"], rev.tolist())
        self.assertFalse(v16.debug.probe_external_span(rev, req_flags=SPAN_REQ_WRITABLE)["ok"])
        self.assertFalse(v16.debug.probe_external_span(rev, req_flags=SPAN_REQ_CONTIGUOUS_1D)["ok"])

        # 0-stride broadcast view: rejected writable (even if underlying buffer were mutable!)
        bcast = np.broadcast_to(np.array([42.0], dtype=np.float64), (5,))
        res_bcast_ro = v16.debug.probe_external_span(bcast, req_flags=SPAN_REQ_READONLY)
        self.assertTrue(res_bcast_ro["ok"])
        self.assertEqual(res_bcast_ro["byte_stride"], 0)
        self.assertEqual(res_bcast_ro["values"], [42.0] * 5)
        self.assertFalse(v16.debug.probe_external_span(bcast, req_flags=SPAN_REQ_WRITABLE)["ok"])

        # Custom mutable 0-stride & negative-stride buffers MUST be rejected when SPAN_REQ_WRITABLE
        mut_zero = cwheel_probe.make_pep3118(
            bytearray(8), 4, itemsize=8, stride=0, readonly=0, fmt="d"
        )
        self.assertFalse(v16.debug.probe_external_span(mut_zero, req_flags=SPAN_REQ_WRITABLE)["ok"])
        mut_neg = cwheel_probe.make_pep3118(
            bytearray(32), 4, itemsize=8, stride=-8, readonly=0, fmt="d"
        )
        self.assertFalse(v16.debug.probe_external_span(mut_neg, req_flags=SPAN_REQ_WRITABLE)["ok"])

        # Read-only bytes rejected when writable requested
        self.assertFalse(v16.debug.probe_external_span(b"abcd", req_flags=SPAN_REQ_WRITABLE)["ok"])
        self.assertEqual(v16.debug.span_nursery_depth(), 0)

    def test_pep3118_null_format_endian_and_itemsize_oracle(self) -> None:
        # Genuine PEP 3118 `format == NULL` -> normalized to 'B' (u8) iff itemsize == 1!
        raw_null_fmt = cwheel_probe.make_pep3118(
            b"\x01\x02\x7f\xff", 4, itemsize=1, stride=1, readonly=1, fmt=None
        )
        r_nf = v16.debug.probe_external_span(raw_null_fmt)
        self.assertTrue(r_nf["ok"])
        self.assertEqual(r_nf["dtype"], "u8")
        self.assertEqual(r_nf["values"], [1, 2, 127, 255])

        # `format == NULL` with itemsize != 1 MUST be rejected!
        bad_nf = cwheel_probe.make_pep3118(
            b"\x00" * 8, 2, itemsize=4, stride=4, readonly=1, fmt=None
        )
        self.assertFalse(v16.debug.probe_external_span(bad_nf)["ok"])

        # Itemsize mismatch (`fmt="d"` with itemsize=4) rejected
        bad_sz = cwheel_probe.make_pep3118(
            b"\x00" * 8, 2, itemsize=4, stride=4, readonly=1, fmt="d"
        )
        self.assertFalse(v16.debug.probe_external_span(bad_sz)["ok"])

        # Endian prefixes: native ('@', '=', native) accepted; opposite endian rejected!
        native_pfx = "<" if sys.byteorder == "little" else ">"
        foreign_pfx = ">" if sys.byteorder == "little" else "<"
        vals = [1.25, -3.5, 0.0]
        raw_f64 = struct.pack(native_pfx + "3d", *vals)
        for pfx in ("", "@", "=", native_pfx):
            buf = cwheel_probe.make_pep3118(
                raw_f64, 3, itemsize=8, stride=8, readonly=1, fmt=pfx + "d"
            )
            r = v16.debug.probe_external_span(buf)
            self.assertTrue(r["ok"], f"native prefix {pfx!r} should succeed")
            self.assertEqual(r["dtype"], "f64")
            self.assertEqual(r["values"], vals)

        for bad_pfx in (foreign_pfx, "!"):
            buf = cwheel_probe.make_pep3118(
                raw_f64, 3, itemsize=8, stride=8, readonly=1, fmt=bad_pfx + "d"
            )
            self.assertFalse(
                v16.debug.probe_external_span(buf)["ok"], f"foreign prefix {bad_pfx!r} must fail"
            )

        # Full matrix of standard PEP 3118 numeric & bool dtypes vs Python reference
        matrix = [
            (np.array([1.5, -2.5], dtype=np.float64), "f64"),
            (np.array([1.5, -2.5], dtype=np.float32), "f32"),
            (np.array([-7, 42], dtype=np.int64), "i64"),
            (np.array([-7, 42], dtype=np.int32), "i32"),
            (np.array([-7, 42], dtype=np.int16), "i16"),
            (np.array([-7, 42], dtype=np.int8), "i8"),
            (np.array([0, 2**63 + 5], dtype=np.uint64), "u64"),
            (np.array([0, 3000000000], dtype=np.uint32), "u32"),
            (np.array([0, 65535], dtype=np.uint16), "u16"),
            (np.array([0, 255], dtype=np.uint8), "u8"),
            (np.array([True, False, True], dtype=np.bool_), "bool_byte"),
            (array.array("d", [0.5, 1.5, 2.5]), "f64"),
            (array.array("i", [-10, 0, 10]), "i32"),
        ]
        for obj, exp_dt in matrix:
            r = v16.debug.probe_external_span(obj)
            self.assertTrue(r["ok"], f"failed on {exp_dt}")
            self.assertEqual(r["dtype"], exp_dt)
            self.assertEqual(r["values"], list(obj))
        self.assertEqual(v16.debug.span_nursery_depth(), 0)

    def test_arrow_non_byte_aligned_validity_and_bool_bit_oracle(self) -> None:
        # Non-byte-aligned offset % 8 != 0 (offset = 13 -> bit_offset = 5!)
        holder = _ManagedArrowHolder()
        full_vals = [float(i) * 1.5 for i in range(25)]
        full_valid = [(i % 3 != 1) for i in range(25)]
        raw = struct.pack("<25d", *full_vals)
        offset = 13
        length = 9
        sc, arr = holder.build_primitive(
            b"g", raw, length=length, offset=offset, validity=full_valid, null_count=-1
        )
        exp = holder.wrap_array_exporter(sc, arr)
        res = v16.debug.probe_external_span(exp)
        expected_vals = [
            (full_vals[offset + i] if full_valid[offset + i] else None) for i in range(length)
        ]
        self.assertTrue(res["ok"])
        self.assertEqual(res["dtype"], "f64")
        self.assertEqual(res["bit_offset"], offset & 7)
        self.assertTrue(res["has_nulls"])
        self.assertFalse(res["writable"])
        self.assertEqual(res["values"], expected_vals)
        # Reject when SPAN_REQ_REJECT_NULLS is set and null_count == -1 with validity bitmap!
        sc2, arr2 = holder.build_primitive(
            b"g", raw, length=length, offset=offset, validity=full_valid, null_count=-1
        )
        self.assertFalse(
            v16.debug.probe_external_span(
                holder.wrap_array_exporter(sc2, arr2), req_flags=SPAN_REQ_REJECT_NULLS
            )["ok"]
        )
        # Arrow is never writable
        sc3, arr3 = holder.build_primitive(b"g", raw, length=length, offset=offset)
        self.assertFalse(
            v16.debug.probe_external_span(
                holder.wrap_array_exporter(sc3, arr3), req_flags=SPAN_REQ_WRITABLE
            )["ok"]
        )

        # Arrow 1-bit packed boolean ("b") with offset = 11 (bit_offset = 3) + validity bitmap!
        b_vals = [(i * 7 + 1) % 3 == 0 for i in range(24)]
        b_valid = [(i % 4 != 2) for i in range(24)]
        b_raw = _pack_bitmap(b_vals)
        sc_b, arr_b = holder.build_primitive(
            b"b", b_raw, length=10, offset=11, validity=b_valid
        )
        res_b = v16.debug.probe_external_span(holder.wrap_array_exporter(sc_b, arr_b))
        self.assertTrue(res_b["ok"])
        self.assertEqual(res_b["dtype"], "bool_bit_arrow")
        self.assertEqual(res_b["bit_offset"], 3)
        self.assertEqual(
            res_b["values"],
            [(b_vals[11 + i] if b_valid[11 + i] else None) for i in range(10)],
        )
        gc.collect()
        self.assertEqual(holder.schema_releases, 4)
        self.assertEqual(holder.array_releases, 4)

    def test_arrow_nullable_struct_array_with_utf8_child_abi_fixes_1_and_2(self) -> None:
        # ABI Fix #1: Separate `parent_validity_bits` NEVER aliases `aux_data` UTF-8 payload!
        # ABI Fix #2: parent->buffers[0] indexed by parent->offset ONLY, child buffers by
        # parent->offset + child->offset, and child->length >= parent->offset + parent->length!
        for large in (False, True):
            holder = _ManagedArrowHolder()
            raw_strings = [f"tok_{i}" for i in range(24)]
            child_offset = 3   # child physical start = 3
            parent_offset = 6  # parent physical start = 6 -> total_offset = 9 (bit_offset=1, parent_bit_offset=6!)
            parent_len = 8

            child_valid = [(i % 5 != 0) for i in range(24)]
            parent_valid = [(i % 3 != 2) for i in range(24)]

            # Child logical length = 24 - 3 = 21 >= parent_offset (6) + parent_len (8) = 14
            ch_sc, ch_ar = holder.build_utf8(
                raw_strings,
                large=large,
                length=24 - child_offset,
                offset=child_offset,
                validity=child_valid,
            )
            st_sc, st_ar = holder.build_struct(
                [(ch_sc, ch_ar)],
                length=parent_len,
                offset=parent_offset,
                parent_validity=parent_valid,
            )
            res = v16.debug.probe_external_span(
                holder.wrap_array_exporter(st_sc, st_ar), struct_field_idx=0
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["dtype"], "utf8_arrow64" if large else "utf8_arrow32")
            self.assertTrue(res["has_parent_validity"])
            self.assertTrue(res["has_validity"])
            self.assertFalse(res["aux_data_is_null"])
            self.assertEqual(res["parent_bit_offset"], parent_offset & 7)
            self.assertEqual(res["bit_offset"], (parent_offset + child_offset) & 7)

            # Python reference oracle:
            expected = []
            for i in range(parent_len):
                p_ok = parent_valid[parent_offset + i]
                c_ok = child_valid[parent_offset + child_offset + i]
                expected.append(raw_strings[parent_offset + child_offset + i] if (p_ok and c_ok) else None)
            self.assertEqual(res["values"], expected)

        # Reject malformed StructArray where child->length < parent->offset + parent->length!
        bad_holder = _ManagedArrowHolder()
        short_sc, short_ar = bad_holder.build_utf8(["a", "b", "c"], length=3, offset=0)
        bad_st_sc, bad_st_ar = bad_holder.build_struct([(short_sc, short_ar)], length=3, offset=2)
        self.assertFalse(
            v16.debug.probe_external_span(
                bad_holder.wrap_array_exporter(bad_st_sc, bad_st_ar), struct_field_idx=0
            )["ok"]
        )

        # Reject depth-2 nested StructArray (`+s` -> `+s`)!
        nest_holder = _ManagedArrowHolder()
        leaf_sc, leaf_ar = nest_holder.build_utf8(["x", "y"])
        mid_sc, mid_ar = nest_holder.build_struct([(leaf_sc, leaf_ar)], length=2)
        top_sc, top_ar = nest_holder.build_struct([(mid_sc, mid_ar)], length=2)
        self.assertFalse(
            v16.debug.probe_external_span(
                nest_holder.wrap_array_exporter(top_sc, top_ar), struct_field_idx=0
            )["ok"]
        )

    def test_arrow_empty_null_buffers_and_consumed_capsules_abi_fixes_3_and_5(self) -> None:
        # ABI Fix #5a: Empty primitive array (`len == 0`) with `buffers[1] == NULL` and `offset > 0`
        holder = _ManagedArrowHolder()
        sc_empty, arr_empty = holder.build_primitive(
            b"g", raw_values=None, length=0, offset=17
        )
        res_empty = v16.debug.probe_external_span(holder.wrap_array_exporter(sc_empty, arr_empty))
        self.assertTrue(res_empty["ok"])
        self.assertEqual(res_empty["len"], 0)
        self.assertTrue(res_empty["data_is_null"])
        self.assertEqual(res_empty["values"], [])

        # ABI Fix #5b: Non-empty UTF-8 array of empty strings with `buffers[2] == NULL` (legal!)
        sc_u0, arr_u0 = holder.build_utf8(["", "", ""], force_null_char_buf=True)
        res_u0 = v16.debug.probe_external_span(holder.wrap_array_exporter(sc_u0, arr_u0))
        self.assertTrue(res_u0["ok"])
        self.assertTrue(res_u0["aux_data_is_null"])
        self.assertEqual(res_u0["values"], ["", "", ""])

        # Corrupt UTF-8 with non-empty offsets but `buffers[2] == NULL` MUST be rejected!
        sc_ubad, arr_ubad = holder.build_utf8(["abc", "d"], force_null_char_buf=True)
        self.assertFalse(
            v16.debug.probe_external_span(holder.wrap_array_exporter(sc_ubad, arr_ubad))["ok"]
        )

        # ABI Fix #3: Consumed capsules (`release == NULL`) rejected safely!
        sc_c1, arr_c1 = holder.build_primitive(b"i", struct.pack("<2i", 1, 2), length=2, consumed_array=True)
        self.assertFalse(
            v16.debug.probe_external_span(holder.wrap_array_exporter(sc_c1, arr_c1))["ok"]
        )
        sc_c2, arr_c2 = holder.build_primitive(b"i", struct.pack("<2i", 1, 2), length=2, consumed_schema=True)
        self.assertFalse(
            v16.debug.probe_external_span(holder.wrap_array_exporter(sc_c2, arr_c2))["ok"]
        )

        sc_stream_holder = _ManagedArrowHolder()
        consumed_stream = sc_stream_holder.wrap_stream_exporter(
            lambda: sc_stream_holder.build_primitive(b"i", struct.pack("<i", 1), length=1)[0],
            [],
            consumed_stream=True,
        )
        self.assertFalse(v16.debug.probe_arrow_stream(consumed_stream)["ok"])
        self.assertEqual(v16.debug.span_nursery_depth(), 0)

    def test_arrow_stream_exact_releases_and_mid_loop_exception_abi_fixes_4_and_6(self) -> None:
        # Normal 3-batch ArrowStream -> exact schema.release == 1, batch.release == 1 each, stream.release == 1!
        h = _ManagedArrowHolder()
        batch_data = [
            ([10, 20, 30], [True, False, True]),
            ([40, 50], [True, True]),
            ([60, 70, 80, 90], [False, True, True, False]),
        ]

        def make_schema() -> ArrowSchema:
            sc, _ = h.build_primitive(b"l", struct.pack("<q", 0), length=0)
            return sc

        def make_batch(vals: list[int], valid: list[bool]) -> Any:
            def _builder(slot: int) -> ArrowArray:
                _, ar = h.build_primitive(
                    b"l",
                    struct.pack(f"<{len(vals)}q", *vals),
                    length=len(vals),
                    validity=valid,
                )
                ar.release = h._make_array_release(batch_slot=slot)
                return ar

            return _builder

        exporter = h.wrap_stream_exporter(
            make_schema, [make_batch(v, m) for v, m in batch_data]
        )
        res = v16.debug.probe_arrow_stream(exporter)
        gc.collect()
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["batches"]), 3)
        for idx, (vals, valid) in enumerate(batch_data):
            exp_vals = [v if ok else None for v, ok in zip(vals, valid)]
            self.assertEqual(res["batches"][idx]["values"], exp_vals)
        self.assertEqual(h.schema_releases, 1, "schema.release must be called exactly once")
        self.assertEqual(h.batch_releases, [1, 1, 1], "each batch.release must be called exactly once")
        self.assertEqual(h.stream_releases, 1, "stream.release must be called exactly once")
        self.assertEqual(v16.debug.span_nursery_depth(), 0)

        # ABI Fix #6: Mid-loop exception on batch 1 preserves RuntimeError & cleans up ALL resources!
        h_exc = _ManagedArrowHolder()

        def make_schema_exc() -> ArrowSchema:
            sc, _ = h_exc.build_primitive(b"l", struct.pack("<q", 0), length=0)
            return sc

        def make_batch_exc(vals: list[int], valid: list[bool]) -> Any:
            def _builder(slot: int) -> ArrowArray:
                _, ar = h_exc.build_primitive(
                    b"l",
                    struct.pack(f"<{len(vals)}q", *vals),
                    length=len(vals),
                    validity=valid,
                )
                ar.release = h_exc._make_array_release(batch_slot=slot)
                return ar

            return _builder

        exporter_exc = h_exc.wrap_stream_exporter(
            make_schema_exc, [make_batch_exc(v, m) for v, m in batch_data]
        )
        with self.assertRaisesRegex(RuntimeError, "simulated_mid_loop_exception"):
            v16.debug.probe_arrow_stream(exporter_exc, raise_on_batch=1)
        gc.collect()
        self.assertEqual(v16.debug.span_nursery_depth(), 0)
        self.assertEqual(h_exc.schema_releases, 1, "schema.release must run on mid-loop exception")
        self.assertEqual(
            h_exc.batch_releases,
            [1, 1, 0],
            "batches 0 and 1 must be released exactly once; batch 2 never pulled",
        )
        self.assertEqual(h_exc.stream_releases, 1, "stream.release must run on mid-loop exception")

    def test_arrow_malformed_utf8_offsets_rejected(self) -> None:
        """Agentic Review PRRT_kwDOWH-NZ87AXugc: validate non-negative monotonic UTF-8 offsets."""
        for large in (False, True):
            # 1. Negative starting offset -> reject
            h = _ManagedArrowHolder()
            sc, ar = h.build_raw_utf8([-1, 0, 2], b"ab", large=large)
            res = v16.debug.probe_external_span(h.wrap_array_exporter(sc, ar))
            self.assertFalse(res["ok"], f"large={large} negative offset must be rejected")

            # 2. Non-monotonic decreasing offsets -> reject (even when offs[0] == offs[len]!)
            h = _ManagedArrowHolder()
            sc, ar = h.build_raw_utf8([0, 3, 1], b"abc", large=large)
            res = v16.debug.probe_external_span(h.wrap_array_exporter(sc, ar))
            self.assertFalse(res["ok"], f"large={large} decreasing offset must be rejected")

            h = _ManagedArrowHolder()
            sc, ar = h.build_raw_utf8([0, 2, 0], None, large=large)
            res = v16.debug.probe_external_span(h.wrap_array_exporter(sc, ar))
            self.assertFalse(
                res["ok"], f"large={large} decreasing offset with null buf2 must be rejected"
            )

            # 3. Null char buffer (buffers[2] == NULL) with non-empty offset span -> reject
            h = _ManagedArrowHolder()
            sc, ar = h.build_raw_utf8([0, 0, 3], None, large=large)
            res = v16.debug.probe_external_span(h.wrap_array_exporter(sc, ar))
            self.assertFalse(
                res["ok"], f"large={large} null buf2 with non-empty span must be rejected"
            )

            # 4. Valid sliced empty strings with non-zero monotonic equal offsets & null buf2 -> OK!
            h = _ManagedArrowHolder()
            sc, ar = h.build_raw_utf8([0, 5, 5, 5], None, large=large, offset=1, length=2)
            res = v16.debug.probe_external_span(h.wrap_array_exporter(sc, ar))
            self.assertTrue(res["ok"], f"large={large} sliced empty strings must succeed")
            self.assertEqual(res["values"], ["", ""])
            self.assertEqual(v16.debug.span_nursery_depth(), 0)

    def test_array_12_numeric_typecodes_readonly_mv_and_ob_exports_oracle(self) -> None:
        i_long = "i64" if struct.calcsize("l") == 8 else "i32"
        u_long = "u64" if struct.calcsize("L") == 8 else "u32"
        cases: list[tuple[str, str, list[int | float]]] = [
            ("b", "i8", [-128, -1, 0, 127]),
            ("B", "u8", [0, 1, 128, 255]),
            ("h", "i16", [-32768, -1, 0, 32767]),
            ("H", "u16", [0, 1, 32768, 65535]),
            ("i", "i32", [-2147483648, -7, 0, 2147483647]),
            ("I", "u32", [0, 7, 2147483648, 4294967295]),
            ("l", i_long, [-100000, 0, 100000]),
            ("L", u_long, [0, 42, 100000]),
            ("q", "i64", [-(2**62), -9, 0, 2**62]),
            ("Q", "u64", [0, 9, 2**63 + 7]),
            ("f", "f32", [-1.5, 0.0, 2.25, 8.5]),
            ("d", "f64", [-3.125, 0.0, 1.5, 16.75]),
        ]
        rw_contig = SPAN_REQ_WRITABLE | SPAN_REQ_CONTIGUOUS_1D
        for code, exp_dt, vals in cases:
            arr = array.array(code, vals)
            r_ro = v16.debug.probe_external_span(arr, req_flags=SPAN_REQ_READONLY)
            self.assertTrue(r_ro["ok"], f"readonly failed for typecode {code!r}")
            self.assertEqual(r_ro["dtype"], exp_dt)
            self.assertFalse(r_ro["writable"])
            self.assertEqual(r_ro["byte_stride"], arr.itemsize)
            self.assertEqual(r_ro["nursery_depth_inside"], 1)
            self.assertEqual(r_ro["values"], list(arr))

            r_rw = v16.debug.probe_external_span(arr, req_flags=rw_contig)
            self.assertTrue(r_rw["ok"], f"writable failed for typecode {code!r}")
            self.assertEqual(r_rw["dtype"], exp_dt)
            self.assertTrue(r_rw["writable"])
            self.assertEqual(r_rw["values"], list(arr))
            self.assertFalse(v16.debug.probe_external_span(arr, struct_field_idx=0)["ok"])

            # Verify ob_exports returned to 0 (append/pop must not raise BufferError)
            arr.append(vals[0])
            self.assertEqual(arr.pop(), vals[0])

            # Empty array for every numeric typecode + post-release append
            empty = array.array(code)
            r_emp = v16.debug.probe_external_span(empty, req_flags=rw_contig)
            self.assertTrue(r_emp["ok"], f"empty failed for typecode {code!r}")
            self.assertEqual(r_emp["dtype"], exp_dt)
            self.assertEqual(r_emp["len"], 0)
            self.assertTrue(r_emp["data_is_null"])
            self.assertTrue(r_emp["writable"])
            self.assertEqual(r_emp["values"], [])
            empty.append(vals[0])
            self.assertEqual(len(empty), 1)

        # Reject non-numeric 'w' (Py_UCS4) cleanly with ob_exports == 0
        w_arr = array.array("w", "hello")
        self.assertFalse(v16.debug.probe_external_span(w_arr)["ok"])
        self.assertFalse(v16.debug.probe_external_span(w_arr, req_flags=SPAN_REQ_WRITABLE)["ok"])
        self.assertFalse(v16.debug.probe_external_span(memoryview(w_arr))["ok"])
        w_arr.append("!")
        self.assertEqual(len(w_arr), 6)

        # Read-only memoryview protection + cast format preservation + ob_exports release
        ro_bytes_mv = memoryview(struct.pack("=3d", 1.25, -2.5, 4.0)).cast("d")
        r_mv_ro = v16.debug.probe_external_span(ro_bytes_mv, req_flags=SPAN_REQ_READONLY)
        self.assertTrue(r_mv_ro["ok"])
        self.assertEqual(r_mv_ro["dtype"], "f64")
        self.assertFalse(r_mv_ro["writable"])
        self.assertEqual(r_mv_ro["values"], [1.25, -2.5, 4.0])
        self.assertFalse(
            v16.debug.probe_external_span(ro_bytes_mv, req_flags=SPAN_REQ_WRITABLE)["ok"]
        )

        ro_exp = cwheel_probe.make_pep3118(
            bytearray(struct.pack("=2i", -5, 9)), 2, itemsize=4, stride=4, readonly=1, fmt="i"
        )
        ro_mv = memoryview(ro_exp)
        self.assertTrue(v16.debug.probe_external_span(ro_mv)["ok"])
        self.assertFalse(v16.debug.probe_external_span(ro_mv, req_flags=SPAN_REQ_WRITABLE)["ok"])

        base_f64 = array.array("d", [1.0, -2.0])
        cast_u8 = memoryview(base_f64).cast("B")
        r_cast = v16.debug.probe_external_span(cast_u8, req_flags=rw_contig)
        self.assertTrue(r_cast["ok"])
        self.assertEqual(r_cast["dtype"], "u8")
        self.assertEqual(r_cast["len"], 16)
        cast_u8.release()
        base_f64.append(3.0)
        self.assertEqual(len(base_f64), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
