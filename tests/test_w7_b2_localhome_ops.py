"""Wave 7 Stage B2 oracle and adversarial counterexample suite.

Covers:
  1. Full 1..3 digit int64 [-2^63, 2^63-1] unboxing (2^36..2^53 sweeps, INT64_MIN/MAX, >2^63),
     IEEE-754 exact |i64| <= 2^53 int/int true division and int <=> float comparisons,
     and annotation-stripped + renamed-parameter generality.
  2. GuardedScalar survival across STORE_FAST (post-side-effect loops) with consumer cost gate
     and exact PyObject refcount balance.
  3. Table-driven 12 numeric array.array typecodes (b,B,h,H,i,I,l,L,q,Q,f,d) + bytes/bytearray
     narrow scalar direct read/write, negative indices, IndexError, OverflowError, Q > INT64_MAX.
  4. General PyList ob_item bounds-checked direct read + zero-allocation immortal small-int,
     bool, and None direct write with refcount verification.
"""

from __future__ import annotations

import array
import gc
import math
import sys
import unittest

import v16


def _side_effect_sink(x):
    return x


class TestWave7B2LocalHomeOps(unittest.TestCase):
    def setUp(self) -> None:
        v16.disable()

    def tearDown(self) -> None:
        v16.disable()

    def test_multi_digit_i64_unboxing_and_overflow_cliffs(self) -> None:
        # Unannotated + non-'self' parameter names + 1-digit, 2-digit (2^36..2^50), 3-digit (2^62),
        # INT64_MIN/MAX, and > 2^63 bigints across post-side-effect GuardedScalar persistence.
        def unann_hash_step( box_in, rounds, bias ):
            acc = bias
            for r in range(rounds):
                v = _side_effect_sink(box_in[r % len(box_in)])
                tmp = (v + acc) - (r << 2)
                mixed = ((tmp * 3) ^ (v >> 3)) | (v & 0xFFF)
                q = mixed // 7
                rem = mixed % 7
                acc = (q + rem) ^ (v << 1)
            return acc

        inputs_list = [
            [0, 1, -1, (1 << 29) - 1, -(1 << 29), (1 << 30) - 1, -(1 << 30)],
            [1 << 30, -(1 << 30) - 1, 1 << 36, -(1 << 42), (1 << 50) + 12345],
            [(1 << 61) - 7, -(1 << 61) + 9, (1 << 62) - 1, -(1 << 62)],
            [(1 << 63) - 1, -(1 << 63), (1 << 63), -(1 << 63) - 1, 1 << 80, -(1 << 95)],
        ]
        for seq in inputs_list:
            v16.verify(unann_hash_step, (seq, 12, 0x1234_5678_9ABC), thorough=True)

    def test_ieee754_exact_53bit_truediv_and_int_float_compare(self) -> None:
        def div_and_cmp(a, b, f):
            _side_effect_sink(None)
            q = a / b
            return (q, a == f, a > f, a < f, f == a, f < a, f > a)

        cases = [
            ((1 << 53) + 1, 1, float(1 << 53)),
            ((1 << 54) + 3, 2, float((1 << 53) + 2)),
            (-(1 << 53) - 1, 1, -float(1 << 53)),
            ((1 << 62) + 7, 3, float(1 << 62)),
            (42, 8, 42.0),
        ]
        for args in cases:
            v16.verify(div_and_cmp, args, thorough=True)

        # Also test annotated Scalar path (can_bail() == True)
        def div_and_cmp_typed(a: int, b: int, f: float):
            return (a / b, a == f, a > f, a < f, f == a, f < a)

        for a, b, f in cases[:4]:
            v16.verify(div_and_cmp_typed, (a, b, f), thorough=True)

    def test_guarded_scalar_store_fast_survival_and_refcounts(self) -> None:
        class Box:
            def __init__(self, v):
                self.v = v

            def fetch(self, k):
                return self.v + k

        def loop_persist(holder, n):
            acc = 0
            for i in range(n):
                x = holder.fetch(i)
                y = (x * 5 + (1 << 40)) ^ 0x55AA
                z = y - (x >> 1)
                if z:
                    acc = (acc + z) & 0x7FFF_FFFF_FFFF_FFFF
            return acc

        b_small = Box(17)
        b_multi = Box(1 << 44)
        b_huge = Box(1 << 75)
        for b in (b_small, b_multi, b_huge):
            gc.collect()
            rc0 = sys.getrefcount(b)
            v16.verify(loop_persist, (b, 16), thorough=True)
            gc.collect()
            self.assertEqual(sys.getrefcount(b), rc0)

    def test_all_12_array_typecodes_and_bytes_bytearray(self) -> None:
        specs = [
            ("b", [-128, -1, 0, 1, 127], -129, 128),
            ("B", [0, 1, 127, 200, 255], -1, 256),
            ("h", [-32768, -7, 0, 513, 32767], -32769, 32768),
            ("H", [0, 7, 1024, 40000, 65535], -1, 65536),
            ("i", [-(1 << 31), -99, 0, 123456, (1 << 31) - 1], -(1 << 31) - 1, 1 << 31),
            ("I", [0, 1, 999999, (1 << 31), (1 << 32) - 1], -1, 1 << 32),
            ("l", [-(1 << 31), -5, 0, 1 << 30, (1 << 31) - 1], None, None),
            ("L", [0, 1, 1 << 30, (1 << 32) - 1, 1 << 40], -1, None),
            ("q", [-(1 << 63), -(1 << 40), 0, 1 << 45, (1 << 63) - 1], -(1 << 63) - 1, 1 << 63),
            ("Q", [0, 1, 1 << 45, (1 << 63) - 1, (1 << 63) + 99, (1 << 64) - 1], -1, 1 << 64),
            ("f", [-3.5, -0.0, 0.25, 128.75, 1024.5], None, None),
            ("d", [-1e100, -0.0, 0.125, math.pi, 1e100], None, None),
        ]

        def arr_rmw(arr, delta):
            _side_effect_sink(None)
            n = len(arr)
            s = arr[-1] + arr[0]
            for i in range(n):
                arr[i] = arr[i]
                s = s + arr[i] + delta
            return s

        for tc, init_vals, bad_lo, bad_hi in specs:
            a = array.array(tc, init_vals)
            delta = 0.5 if tc in ("f", "d") else 0
            v16.verify(arr_rmw, (a, delta), thorough=True)

            @v16.jit(warmup=1)
            def set_at(buf, idx, val):
                _side_effect_sink(None)
                buf[idx] = val
                return buf[idx]

            probe = array.array(tc, init_vals)
            self.assertEqual(set_at(probe, 0, init_vals[-1]), probe[0])
            self.assertEqual(set_at(probe, -1, init_vals[0]), probe[-1])
            with self.assertRaises(IndexError):
                set_at(probe, len(probe), init_vals[0])
            with self.assertRaises(IndexError):
                set_at(probe, -len(probe) - 1, init_vals[0])
            if bad_lo is not None:
                with self.assertRaises(OverflowError):
                    set_at(probe, 0, bad_lo)
            if bad_hi is not None:
                with self.assertRaises(OverflowError):
                    set_at(probe, 0, bad_hi)

        # bytes + bytearray narrow load/store + negative index + OverflowError/ValueError
        def bytes_ba_kernel(bs, ba):
            _side_effect_sink(None)
            acc = bs[-1]
            for i in range(len(bs)):
                ba[i] = (bs[i] + ba[-1 - i]) & 0xFF
                acc += ba[i]
            return acc

        v16.verify(
            bytes_ba_kernel, (b"\x01\x7f\x80\xff", bytearray(b"\x10\x20\x30\x40")), thorough=True
        )

        @v16.jit(warmup=1)
        def ba_set(ba, idx, val):
            ba[idx] = val
            return ba[idx]

        ba0 = bytearray(b"abcd")
        self.assertEqual(ba_set(ba0, 1, 255), 255)
        self.assertEqual(ba_set(ba0, -1, 0), 0)
        for bad_b in (-1, 256, 1 << 40):
            with self.assertRaises(ValueError):
                ba_set(ba0, 0, bad_b)

    def test_pylist_direct_read_and_immortal_direct_write_refcounts(self) -> None:
        class Payload:
            pass

        p1, p2 = Payload(), Payload()
        gc.collect()
        r1_init = sys.getrefcount(p1)
        r2_init = sys.getrefcount(p2)

        @v16.jit(warmup=1)
        def mutate_list(lst, idx_small, dyn_int, big_int):
            _side_effect_sink(None)
            old0 = lst[0]
            old_neg = lst[-1]
            lst[0] = True
            lst[1] = False
            lst[2] = None
            lst[3] = 42
            lst[idx_small] = dyn_int
            lst[-1] = big_int
            return (old0 is not None, old_neg is not None, lst[-2])

        lst = [p1, 99, "keep", False, 7, p2]
        out1 = mutate_list(lst, 4, 256, 1 << 42)
        out2 = mutate_list(lst, 4, -5, (1 << 42) + 1)
        self.assertEqual(out1[0], True)
        self.assertEqual(out2[0], True)
        self.assertEqual(lst[:5], [True, False, None, 42, -5])
        self.assertEqual(lst[5], (1 << 42) + 1)
        del lst
        gc.collect()
        self.assertEqual(sys.getrefcount(p1), r1_init)
        self.assertEqual(sys.getrefcount(p2), r2_init)

        with self.assertRaises(IndexError):
            mutate_list([1, 2, 3, 4, 5, 6], 6, 1, 2)


if __name__ == "__main__":
    unittest.main()
