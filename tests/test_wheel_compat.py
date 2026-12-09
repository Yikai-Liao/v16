import array
import binascii
import ctypes
import decimal
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import sqlite3
import struct
import sys
import unittest
import zlib

import cwheel_probe
import v16


def loop_noargs(n: int):
    for i in range(n):
        cwheel_probe.noop_noargs()
    return n


def loop_meth_o_pop(n: int, obj):
    for i in range(n):
        cwheel_probe.alloc_pair_o(obj)
    return n


def loop_meth_o_assign(n: int, obj):
    last = None
    for i in range(n):
        last = cwheel_probe.alloc_pair_o(obj)
    return last


def loop_fastcall2(n: int, a, b):
    res = None
    for i in range(n):
        res = cwheel_probe.fast_pick2(a, b)
    return res


def call_raise_guard(obj):
    tmp = cwheel_probe.alloc_pair_o(obj)
    return cwheel_probe.raise_if_empty_o(obj)


def inner_jit_target(x: int) -> int:
    acc = 0
    for i in range(x):
        acc += i * 2 + 1
    return acc


def outer_reenter_bridge(fn):
    return cwheel_probe.reenter_o(fn)


def dot_pep3118(a, b) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc


def sum_pep3118(a):
    return sum(a)


class PreEnableDescriptors:
    FACTOR = 3

    @staticmethod
    def sm(n: int) -> int:
        acc = 0
        for i in range(n):
            acc += i * 2 + 1
        return acc

    @classmethod
    def cm(cls, n: int) -> int:
        acc = 0
        for i in range(n):
            acc += i * cls.FACTOR
        return acc


class TestWheelCompatibility(unittest.TestCase):
    def setUp(self):
        v16.stats(reset=True)
        v16.enable(warmup=4)

    def tearDown(self):
        v16.disable()

    def test_cwheel_conventions_and_zero_refcount_leak(self):
        sentinel = bytearray(b"refcount_sentinel_payload")
        gc.collect()

        # Warm up all JITted wrappers
        for _ in range(8):
            self.assertEqual(loop_noargs(10), 10)
            self.assertEqual(loop_meth_o_pop(10, sentinel), 10)
            self.assertEqual(loop_meth_o_assign(10, sentinel), (sentinel, sentinel))
            self.assertIs(loop_fastcall2(10, b"a", sentinel), sentinel)

        self.assertTrue(v16.inspect(loop_noargs)["compiled"])
        self.assertTrue(v16.inspect(loop_meth_o_pop)["compiled"])
        self.assertTrue(v16.inspect(loop_meth_o_assign)["compiled"])
        self.assertTrue(v16.inspect(loop_fastcall2)["compiled"])

        # Verify exact refcount invariance across 50,000 heap-allocating C-wheel calls!
        gc.collect()
        rc_before = sys.getrefcount(sentinel)
        self.assertEqual(loop_meth_o_pop(50_000, sentinel), 50_000)
        rc_after_pop = sys.getrefcount(sentinel)
        self.assertEqual(rc_before, rc_after_pop)

        out_pair = loop_meth_o_assign(50_000, sentinel)
        self.assertEqual(out_pair, (sentinel, sentinel))
        del out_pair
        gc.collect()
        rc_after_assign = sys.getrefcount(sentinel)
        self.assertEqual(rc_before, rc_after_assign)

    def test_c_exception_unwinding_and_c_to_jit_reentrancy(self):
        non_empty = bytearray(b"abcd")
        empty = bytearray(b"")

        for _ in range(8):
            self.assertEqual(call_raise_guard(non_empty), 4)
        self.assertTrue(v16.inspect(call_raise_guard)["compiled"])

        rc_empty_before = sys.getrefcount(empty)
        with self.assertRaisesRegex(ValueError, "empty container rejected"):
            call_raise_guard(empty)
        gc.collect()
        # Local `tmp` owned tuple allocated prior to exception MUST be decref'd on exception exit!
        self.assertEqual(sys.getrefcount(empty), rc_empty_before)

        # C -> JIT re-entrancy: warm up inner_jit_target AND outer_reenter_bridge
        for _ in range(8):
            self.assertEqual(inner_jit_target(21), 21 * 21)
        self.assertTrue(v16.inspect(inner_jit_target)["compiled"])

        for _ in range(8):
            self.assertEqual(outer_reenter_bridge(inner_jit_target), 21 * 21)
        self.assertTrue(v16.inspect(outer_reenter_bridge)["compiled"])

    def test_stdlib_c_extensions_compat(self):
        def compress_crc_roundtrip(raw: bytes):
            comp = zlib.compress(raw)
            decomp = zlib.decompress(comp)
            b64 = binascii.b2a_base64(decomp)
            return zlib.crc32(b64)

        payload = b"stdlib_c_ext_payload_" * 64
        expected = zlib.crc32(binascii.b2a_base64(payload))
        for _ in range(10):
            self.assertEqual(compress_crc_roundtrip(payload), expected)
        info = v16.inspect(compress_crc_roundtrip)
        self.assertTrue(info["compiled"])
        self.assertGreaterEqual(len(info["lowered_intrinsics"]), 4)
        self.assertEqual(
            hashlib.sha256(binascii.b2a_base64(payload)).digest(),
            hashlib.sha256(binascii.b2a_base64(zlib.decompress(zlib.compress(payload)))).digest(),
        )

        # SQLite3 C extension + struct + decimal interoperability under active PEP 523 hook
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (x REAL)")
        conn.executemany("INSERT INTO t VALUES (?)", [(1.5,), (2.5,), (3.0,)])
        rows = [r[0] for r in conn.execute("SELECT x FROM t").fetchall()]
        conn.close()
        self.assertAlmostEqual(sum(rows), 7.0)
        self.assertEqual(struct.unpack("<I", struct.pack("<I", 0xDEADBEEF))[0], 0xDEADBEEF)
        self.assertEqual(decimal.Decimal("1.25") * decimal.Decimal("4"), decimal.Decimal("5.00"))

    def test_third_party_binary_wheels_matrix(self):
        tested_wheels = []

        # 1. NumPy: 1D contiguous zero-copy Highway SIMD + strided/2D safe fallback!
        try:
            import numpy as np

            a = np.linspace(0.1, 10.0, 1024, dtype=np.float64)
            b = np.linspace(-5.0, 5.0, 1024, dtype=np.float64)
            ref_dot = float(np.dot(a, b))
            ref_sum = float(np.sum(a))
            for _ in range(10):
                self.assertAlmostEqual(dot_pep3118(a, b), ref_dot, places=7)
                self.assertAlmostEqual(sum_pep3118(a), ref_sum, places=7)
            self.assertTrue(v16.inspect(dot_pep3118)["compiled"])

            # Non-contiguous strided slice a[::2] MUST cleanly bail out to CPython without error!
            a_strided = a[::2]
            b_strided = b[::2]
            self.assertAlmostEqual(float(dot_pep3118(a_strided, b_strided)), float(np.dot(a_strided, b_strided)), places=7)
            tested_wheels.append(f"numpy=={np.__version__}")
        except ImportError:
            pass

        # 2. orjson (Rust PyO3 precompiled wheel)
        try:
            import orjson

            globals()["_orjson_mod"] = orjson

            def fast_orjson_roundtrip(doc):
                raw = _orjson_mod.dumps(doc)
                return _orjson_mod.loads(raw)

            sample = {"k": [1, 2, 3], "ok": True, "pi": 3.14159}
            for _ in range(10):
                self.assertEqual(fast_orjson_roundtrip(sample), sample)
            self.assertTrue(v16.inspect(fast_orjson_roundtrip)["compiled"])
            tested_wheels.append(f"orjson=={orjson.__version__}")
        except ImportError:
            pass

        # 3. msgspec (Handwritten C precompiled wheel)
        try:
            import msgspec

            globals()["_msgspec_enc"] = msgspec.json.encode
            globals()["_msgspec_dec"] = msgspec.json.decode

            def fast_msgspec_roundtrip(doc):
                raw = _msgspec_enc(doc)
                return _msgspec_dec(raw)

            sample = {"engine": "fluxjit", "nums": [10, 20, 30]}
            for _ in range(10):
                self.assertEqual(fast_msgspec_roundtrip(sample), sample)
            self.assertTrue(v16.inspect(fast_msgspec_roundtrip)["compiled"])
            tested_wheels.append(f"msgspec=={msgspec.__version__}")
        except ImportError:
            pass

        # 4. xxhash (C precompiled wheel)
        try:
            import xxhash

            globals()["_xxhash_mod"] = xxhash

            def fast_xxh64(buf: bytes):
                return _xxhash_mod.xxh64_intdigest(buf)

            p = b"fluxjit_xxhash_wheel_check"
            for _ in range(10):
                self.assertEqual(fast_xxh64(p), xxhash.xxh64_intdigest(p))
            self.assertTrue(v16.inspect(fast_xxh64)["compiled"])
            tested_wheels.append(f"xxhash=={xxhash.VERSION}")
        except ImportError:
            pass

        # 5. markupsafe (C speedups wheel)
        try:
            import markupsafe

            def fast_escape(s: str):
                return markupsafe.escape(s)

            for _ in range(10):
                self.assertEqual(str(fast_escape("<b>ok</b>")), "&lt;b&gt;ok&lt;/b&gt;")
            tested_wheels.append(f"markupsafe=={importlib.metadata.version('markupsafe')}")
        except ImportError:
            pass

        # 6. PyArrow (C++ Arrow zero-copy buffer -> PEP 3118 Highway SIMD!)
        try:
            import pyarrow as pa

            pa_a = pa.array([i * 0.25 for i in range(1024)], type=pa.float64())
            pa_b = pa.array([i * 0.5 + 1.0 for i in range(1024)], type=pa.float64())
            mv_a = memoryview(pa_a.buffers()[1]).cast("d")
            mv_b = memoryview(pa_b.buffers()[1]).cast("d")
            expected_pa_sum = sum(i * 0.25 for i in range(1024))
            expected_pa_dot = sum((i * 0.25) * (i * 0.5 + 1.0) for i in range(1024))
            for _ in range(10):
                self.assertAlmostEqual(sum_pep3118(mv_a), expected_pa_sum, places=7)
                self.assertAlmostEqual(dot_pep3118(mv_a, mv_b), expected_pa_dot, places=6)
            tested_wheels.append(f"pyarrow=={pa.__version__}")
        except ImportError:
            pass

        # 7. zstandard, PyYAML, psutil, and SciPy C/C++/Fortran wheels
        for mod_name in ("zstandard", "yaml", "psutil", "scipy.special", "ujson", "regex", "lxml.etree", "cryptography.hazmat.primitives.hashes", "PIL.Image", "polars"):
            try:
                mod = importlib.import_module(mod_name)
                if mod_name == "scipy.special":
                    import numpy as np

                    x = np.array([0.5, 1.0, 2.0])
                    res = mod.erf(x)
                    self.assertEqual(len(res), 3)
                elif mod_name == "zstandard":
                    cctx = mod.ZstdCompressor()
                    dctx = mod.ZstdDecompressor()
                    raw = b"fluxjit_zstd_wheel_test_" * 50
                    self.assertEqual(dctx.decompress(cctx.compress(raw)), raw)
                elif mod_name == "yaml":
                    doc = mod.safe_load("engine: fluxjit\narch: arm64\n")
                    self.assertEqual(doc["engine"], "fluxjit")
                elif mod_name == "psutil":
                    self.assertGreaterEqual(mod.cpu_count(), 1)
                elif mod_name == "ujson":
                    self.assertEqual(mod.loads(mod.dumps({"a": [1, 2, 3]})), {"a": [1, 2, 3]})
                elif mod_name == "regex":
                    self.assertEqual(mod.findall(r"(?i)[a-z]+", "Engine 315 JIT"), ["Engine", "JIT"])
                elif mod_name == "lxml.etree":
                    root = mod.fromstring(b"<v16><v>315</v></v16>")
                    self.assertEqual(root[0].text, "315")
                elif mod_name == "cryptography.hazmat.primitives.hashes":
                    d = mod.Hash(mod.SHA256()); d.update(b"v16"); self.assertEqual(len(d.finalize()), 32)
                elif mod_name == "PIL.Image":
                    im = mod.new("RGB", (8, 8), (12, 34, 56))
                    self.assertEqual(im.getpixel((3, 3)), (12, 34, 56))
                elif mod_name == "polars":
                    s = mod.Series("x", [1.0, 2.5, 4.5])
                    self.assertAlmostEqual(float(s.sum()), 8.0)
                ver = getattr(mod, "__version__", "ok")
                tested_wheels.append(f"{mod_name}=={ver}")
            except ImportError:
                pass

        print(f"\n[Wheel Matrix] Verified precompiled wheels ({len(tested_wheels)}): {', '.join(tested_wheels)}")

    def test_abi_layout_runtime_contract_and_disabled_cwheel(self):
        layout = v16._v16._abi_layout()
        st = v16.stats()
        expected_gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        self.assertEqual(st["gil_enabled"], expected_gil)
        self.assertEqual(layout["swar_prefix_bytes"], 48)
        self.assertEqual(layout["preheader_bytes"] + layout["pyobject_size"], 48)
        self.assertEqual(layout["pydictv_valid_off"], 3)
        self.assertEqual(layout["pydictv_values_off"], 8)

        # Live runtime ctypes probe against `abi_layout.hpp` offsets (float ob_fval & ob_type)
        val = 3.141592653589793
        addr = id(val)
        read_fval = ctypes.c_double.from_address(addr + layout["pyfloat_fval_off"]).value
        read_type_ptr = ctypes.c_void_p.from_address(addr + layout["pyobject_type_off"]).value
        self.assertEqual(read_fval, val)
        self.assertEqual(read_type_ptr, id(float))

        # Direct vectorcall + `with v16.disabled():` over C-extension calls preserves refcounts
        sentinel = bytearray(b"cwheel_disabled_probe")
        for _ in range(6):
            self.assertEqual(loop_meth_o_assign(20, sentinel), (sentinel, sentinel))
        self.assertTrue(v16.inspect(loop_meth_o_assign)["vectorcall_bound"])
        gc.collect()
        rc0 = sys.getrefcount(sentinel)
        with v16.disabled():
            self.assertFalse(v16.inspect(loop_meth_o_assign)["active"])
            res_dis = loop_meth_o_assign(20, sentinel)
            self.assertEqual(res_dis, (sentinel, sentinel))
            del res_dis
        self.assertTrue(v16.inspect(loop_meth_o_assign)["active"])
        res_en = loop_meth_o_assign(20, sentinel)
        self.assertEqual(res_en, (sentinel, sentinel))
        del res_en
        gc.collect()
        self.assertEqual(sys.getrefcount(sentinel), rc0)

    def test_pre_enable_staticmethod_classmethod_and_cold_ic_gate(self):
        v16.disable()

        class LocalPreEnable:
            BIAS = 5

            @staticmethod
            def sm(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s

            @classmethod
            def cm(cls, n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + cls.BIAS
                return s

        v16.enable(warmup=2)
        for _ in range(4):
            self.assertEqual(PreEnableDescriptors.sm(20), 400)
            self.assertEqual(PreEnableDescriptors.cm(20), 570)
            self.assertEqual(LocalPreEnable.sm(10), 55)
            self.assertEqual(LocalPreEnable.cm(10), 95)

        for fn in (
            PreEnableDescriptors.sm,
            PreEnableDescriptors.cm.__func__,
            LocalPreEnable.sm,
            LocalPreEnable.cm.__func__,
        ):
            info = v16.inspect(fn)
            self.assertTrue(info["active"], info)
            self.assertGreater(info["native_calls"], 0)

        class Box:
            def __init__(self, v: int):
                self.v = v

        def pure_scalar(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 3
            return s

        def dyn_attr(b, n: int) -> int:
            s = 0
            for i in range(n):
                s += b.v + i
            return s

        def dyn_2d(grid: list[list[int]], n: int) -> int:
            s = 0
            for i in range(n):
                s += grid[i][0]
            return s

        self.assertEqual(pure_scalar(10), 135)
        self.assertTrue(v16.inspect(pure_scalar)["active"])
        self.assertEqual(v16.inspect(pure_scalar)["native_calls"], 1)

        box = Box(7)
        mat = [[i + 1] for i in range(6)]
        self.assertEqual(dyn_attr(box, 6), 57)
        self.assertFalse(v16.inspect(dyn_attr)["compiled"])
        self.assertEqual(dyn_attr(box, 6), 57)
        self.assertTrue(v16.inspect(dyn_attr)["active"])

        self.assertEqual(dyn_2d(mat, 6), 21)
        self.assertFalse(v16.inspect(dyn_2d)["compiled"])
        self.assertEqual(dyn_2d(mat, 6), 21)
        self.assertTrue(v16.inspect(dyn_2d)["active"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
