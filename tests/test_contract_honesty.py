# SPDX-License-Identifier: MIT
"""Contract-honesty tests ensuring live native witnesses, zero fake telemetry, and re-specialization."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import platform
import unittest
from typing import Any

from _witness import assert_counter_deltas, assert_native_witness


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    return importlib.import_module("v16")


_V16 = _load_v16()


_FAKE_MATH_SRC = """\
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static PyObject *fake_sin(PyObject *self, PyObject *arg) {
    (void)self;
    (void)arg;
    return PyFloat_FromDouble(999.0);
}
static PyMethodDef methods[] = {
    {"sin", fake_sin, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};
static PyModuleDef_Slot slots[] = {
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL},
};
static struct PyModuleDef def = {
    PyModuleDef_HEAD_INIT, "math", NULL, 0, methods, slots, NULL, NULL, NULL,
};
PyMODINIT_FUNC PyInit_fake_math(void) { return PyModuleDef_Init(&def); }
PyMODINIT_FUNC PyInit_math(void) { return PyModuleDef_Init(&def); }
"""


def _build_c_ext(
    tmp: Any, mod_name: str, src: str, file_stem: str | None = None
) -> Any:
    import pathlib
    import subprocess
    import sys
    import sysconfig

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = pathlib.Path(tmp) / f"{file_stem or mod_name}{ext_suffix}"
    link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    subprocess.run(
        [
            "cc",
            "-fPIC",
            *link,
            "-I",
            sysconfig.get_path("include"),
            "-x",
            "c",
            "-",
            "-o",
            str(out),
        ],
        input=src,
        text=True,
        check=True,
    )
    return out


class TestContractHonesty(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()

    def test_spoofed_c_modules_not_intrinsics(self) -> None:
        """Fake builtins/math C extensions and unnamed PyModuleDefs never spoof or crash."""
        import pathlib
        import subprocess
        import sys
        import sysconfig
        import tempfile
        import textwrap

        env_tmp = os.environ.get("TMPDIR", "").strip()
        if env_tmp and os.path.realpath(env_tmp) not in ("/tmp", "/private/tmp"):
            scratch = pathlib.Path(env_tmp)
        else:
            scratch = pathlib.Path(__file__).resolve().parents[1] / "target" / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)

        build_ext = _build_c_ext
        fake_builtins_src = textwrap.dedent("""
            #define PY_SSIZE_T_CLEAN
            #include <Python.h>
            static PyObject *fake_abs(PyObject *self, PyObject *arg) {
                (void)self;
                (void)arg;
                return PyLong_FromLong(-999);
            }
            static PyMethodDef forged_ml = {"abs", fake_abs, METH_O, NULL};
            static PyObject *forged_on_builtins(PyObject *self, PyObject *real_builtins) {
                (void)self;
                return PyCFunction_NewEx(&forged_ml, real_builtins, NULL);
            }
            static PyMethodDef methods[] = {
                {"abs", fake_abs, METH_O, NULL},
                {"forged_on_builtins", forged_on_builtins, METH_O, NULL},
                {NULL, NULL, 0, NULL},
            };
            static PyModuleDef_Slot slots[] = {
                {Py_mod_gil, Py_MOD_GIL_NOT_USED},
                {0, NULL},
            };
            static struct PyModuleDef def = {
                PyModuleDef_HEAD_INIT, "builtins", NULL, 0, methods, slots, NULL, NULL, NULL,
            };
            PyMODINIT_FUNC PyInit_fake_builtins(void) { return PyModuleDef_Init(&def); }
        """)
        fake_math_src = _FAKE_MATH_SRC
        unnamed_src = textwrap.dedent("""
            #define PY_SSIZE_T_CLEAN
            #include <Python.h>
            static PyObject *unnamed_abs(PyObject *self, PyObject *arg) {
                (void)self;
                (void)arg;
                return PyLong_FromLong(-777);
            }
            static struct PyModuleDef def;
            static PyObject *clear_name(PyObject *self, PyObject *arg) {
                (void)self;
                (void)arg;
                def.m_name = NULL;
                Py_RETURN_NONE;
            }
            static PyMethodDef methods[] = {
                {"abs", unnamed_abs, METH_O, NULL},
                {"clear_name", clear_name, METH_NOARGS, NULL},
                {NULL, NULL, 0, NULL},
            };
            static PyModuleDef_Slot slots[] = {
                {Py_mod_gil, Py_MOD_GIL_NOT_USED},
                {0, NULL},
            };
            static struct PyModuleDef def = {
                PyModuleDef_HEAD_INIT, "unnamed_mod", NULL, 0, methods, slots, NULL, NULL, NULL,
            };
            PyMODINIT_FUNC PyInit_unnamed_mod(void) { return PyModuleDef_Init(&def); }
        """)
        script = textwrap.dedent("""
            import builtins, importlib, importlib.machinery, importlib.util, sys, types
            def check(label, cond, detail):
                if not cond:
                    raise AssertionError(f"{label}: {detail}")
            def check_eq(label, fn, args, want):
                got = fn(*args)
                if type(got) is not type(want) or got != want:
                    raise AssertionError(f"{label}: fn={fn.__name__} args={args!r} expected={want!r} actual={got!r}")
            def load(init_name, path):
                loader = importlib.machinery.ExtensionFileLoader(init_name, path)
                spec = importlib.util.spec_from_loader(init_name, loader)
                mod = importlib.util.module_from_spec(spec)
                loader.exec_module(mod)
                return mod
            fb = load("fake_builtins", sys.argv[2])
            fm = load("fake_math", sys.argv[3])
            um = load("unnamed_mod", sys.argv[4])
            um.clear_name()
            forged_abs = fb.forged_on_builtins(builtins)
            # Poison sysconfig, importlib.util, and cold sys.modules["math"] BEFORE importing/enabling v16.
            fake_sc = types.ModuleType("sysconfig")
            fake_sc.get_config_var = lambda k: sys.argv[5] if k == "DESTSHARED" else sys.argv[6]
            fake_iu = types.ModuleType("importlib.util")
            fake_iu.spec_from_loader = lambda name, loader: None
            fake_iu.module_from_spec = lambda spec: fm
            sys.modules["sysconfig"] = fake_sc
            sys.modules["importlib.util"] = fake_iu
            sys.modules["math"] = fm
            v16 = importlib.import_module(sys.argv[1])
            is_ft = hasattr(sys, "_is_gil_enabled") and sys.argv[7] == "ft"
            if is_ft:
                check("gil_disabled_pre", sys._is_gil_enabled() is False, "test extension re-enabled GIL")
            v16.enable(warmup=1)
            ns_fb = {"abs": fb.abs}
            exec("def call_fb(x): return abs(x)", ns_fb)
            ns_fg = {"abs": forged_abs}
            exec("def call_fg(x): return abs(x)", ns_fg)
            ns_um = {"abs": um.abs}
            exec("def call_um(x): return abs(x)", ns_um)
            ns_um_mod = {"um": um}
            exec("def call_um_mod(x): return um.abs(x)", ns_um_mod)
            ns_fm = {"math": fm}
            exec("def call_fm(x): return math.sin(x)", ns_fm)
            for _ in range(4):
                check_eq("fake_builtins", ns_fb["call_fb"], (-7,), -999)
                check_eq("forged_builtins", ns_fg["call_fg"], (-7,), -999)
                check_eq("unnamed_mod", ns_um["call_um"], (-7,), -777)
                check_eq("unnamed_mod_attr", ns_um_mod["call_um_mod"], (-7,), -777)
                check_eq("fake_math", ns_fm["call_fm"], (0.0,), 999.0)
            for fn in (
                ns_fb["call_fb"],
                ns_fg["call_fg"],
                ns_um["call_um"],
                ns_um_mod["call_um_mod"],
                ns_fm["call_fm"],
            ):
                # INTENTIONALLY_UNCOMPILABLE: spoofed/unnamed C modules are not intrinsics
                info_bad = v16.inspect(fn)
                check(fn.__name__, info_bad["compiled"] is False, info_bad)
            # Restoring real math (even with sysconfig blocked as None) must compile natively.
            sys.modules["sysconfig"] = None
            del sys.modules["math"]
            real_math = importlib.import_module("math")
            ns_rm = {"math": real_math}
            exec("def call_rm(x): return math.sin(x)", ns_rm)
            for _ in range(4):
                check_eq("real_math", ns_rm["call_rm"], (0.0,), 0.0)
            info = v16.inspect(ns_rm["call_rm"])
            check(
                "real_math_native",
                info["native_ok_returns"] > 0 and info["stock_fallbacks"] == 0 and info["deopt_exits"] == 0,
                info,
            )
            # 5-way same-math join must dedup pinned_objs without hitting state specialization cap.
            ns_j = {"math": real_math}
            exec(
                "def f5_join(x):\\n"
                "    return (math if x > 0.0 else math if x > -1.0 else math if x > -2.0 else math if x > -3.0 else math).sin(x) + 1.0\\n",
                ns_j,
            )
            v16_debug = importlib.import_module("v16.debug")
            dr_j = v16_debug.dry_run(ns_j["f5_join"], (0.0,))
            check("f5_join_ok", dr_j["ok"] is True, dr_j)
            check("f5_join_sin", "math.sin" in dr_j["lowered_intrinsics"], dr_j)
            check_eq("f5_join_val", ns_j["f5_join"], (0.0,), 1.0)
            if is_ft:
                check("gil_disabled_post", sys._is_gil_enabled() is False, "GIL enabled during test")
        """)
        with tempfile.TemporaryDirectory(prefix="v16_spoof_", dir=str(scratch)) as tmp:
            tdir = pathlib.Path(tmp)
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            fb_so = build_ext(tdir, "fake_builtins", fake_builtins_src)
            fm_so = build_ext(tdir, "fake_math", fake_math_src)
            build_ext(tdir, "math", fake_math_src, file_stem="math")
            um_so = build_ext(tdir, "unnamed_mod", unnamed_src)
            ft_tag = "ft" if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled() else "gil"
            for mode in ("c_ext", "py_stub"):
                stub_cmd = (
                    "import importlib, sys, types\n"
                    "def check(label, cond, detail):\n"
                    "    if not cond: raise AssertionError(f'{label}: {detail}')\n"
                    "def check_eq(label, fn, args, want):\n"
                    "    got = fn(*args)\n"
                    "    if type(got) is not type(want) or got != want:\n"
                    "        raise AssertionError(f'{label}: fn={fn.__name__} args={args!r} expected={want!r} actual={got!r}')\n"
                    "stub = types.ModuleType('math'); stub.sin = lambda x: 777.0\n"
                    "sys.modules['math'] = stub; sys.modules['sysconfig'] = None\n"
                    "v16 = importlib.import_module(sys.argv[1]); v16.enable(warmup=1)\n"
                    "ns = {'math': stub}; exec('def f(x): return math.sin(x)', ns)\n"
                    "check_eq('py_stub', ns['f'], (0.0,), 777.0)\n"
                    "info_s = v16.inspect(ns['f']); check('py_stub_uncompiled', info_s['compiled'] is False, info_s)\n"
                    "del sys.modules['math']; real_math = importlib.import_module('math')\n"
                    "ns2 = {'math': real_math}; exec('def g(x): return math.sin(x)', ns2)\n"
                    "for _ in range(4): check_eq('real_math', ns2['g'], (0.0,), 0.0)\n"
                    "i = v16.inspect(ns2['g'])\n"
                    "check('real_math_native', i['native_ok_returns'] > 0 and i['stock_fallbacks'] == 0 and i['deopt_exits'] == 0, i)\n"
                )
                cmd = (
                    [
                        sys.executable,
                        "-c",
                        script,
                        _V16.__name__,
                        str(fb_so),
                        str(fm_so),
                        str(um_so),
                        str(tdir),
                        ext_suffix,
                        ft_tag,
                    ]
                    if mode == "c_ext"
                    else [sys.executable, "-c", stub_cmd, _V16.__name__]
                )
                completed = subprocess.run(cmd, env={**os.environ, "V16": "0"}, check=True, timeout=30)
                self.assertEqual(completed.returncode, 0)

    def test_math_class_swap_bypasses_native(self) -> None:
        """Mutating either math.__class__ after warmup bypasses native code and recovers cleanly."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, sys, types
            def check(label, cond, detail):
                if not cond:
                    raise AssertionError(f"{label}: {detail}")
            def check_eq(label, fn, args, want):
                got = fn(*args)
                if type(got) is not type(want) or got != want:
                    raise AssertionError(f"{label}: fn={fn.__name__} args={args!r} expected={want!r} actual={got!r}")
            def check_delta(label, before, after, nat, fb, deopt=0):
                got = (
                    after["native_ok_returns"] - before["native_ok_returns"],
                    after["stock_fallbacks"] - before["stock_fallbacks"],
                    after["deopt_exits"] - before["deopt_exits"],
                )
                want = (nat, fb, deopt)
                if got != want:
                    raise AssertionError(f"{label}: delta expected={want} actual={got} before={before} after={after}")
            class SubMod(types.ModuleType):
                def __getattribute__(self, name):
                    if name in ("sin", "cos"):
                        return lambda x: 999.0
                    return super().__getattribute__(name)
            v16 = importlib.import_module(sys.argv[1])
            v16.enable(warmup=1)
            for swap_idx in (0, 1):
                sys.modules.pop("math", None)
                m1 = importlib.import_module("math")
                sys.modules.pop("math", None)
                m2 = importlib.import_module("math")
                ns = {"m1": m1, "m2": m2}
                exec("def one_mod(x): return m1.sin(x)\\ndef two_mod(x): return m1.sin(x) + m2.cos(x)", ns)
                z1, z2 = v16.inspect(ns["one_mod"]), v16.inspect(ns["two_mod"])
                for _ in range(4):
                    check_eq(f"warm_one_{swap_idx}", ns["one_mod"], (0.0,), 0.0)
                    check_eq(f"warm_two_{swap_idx}", ns["two_mod"], (0.0,), 1.0)
                i1, i2 = v16.inspect(ns["one_mod"]), v16.inspect(ns["two_mod"])
                check(f"warm_one_active_{swap_idx}", i1["active"] is True, i1)
                check(f"warm_two_active_{swap_idx}", i2["active"] is True, i2)
                check_delta(f"warm_one_{swap_idx}", z1, i1, 4, 0)
                check_delta(f"warm_two_{swap_idx}", z2, i2, 4, 0)
                target = m1 if swap_idx == 0 else m2
                want_one = 999.0 if swap_idx == 0 else 0.0
                want_two = 1000.0 if swap_idx == 0 else 999.0
                # Single-module path exercises GIL hot_cache; two-module path exercises dispatch_slow.
                target.__class__ = SubMod
                try:
                    for _ in range(4):
                        check_eq(f"swap_one_{swap_idx}", ns["one_mod"], (0.0,), want_one)
                        check_eq(f"swap_two_{swap_idx}", ns["two_mod"], (0.0,), want_two)
                    s1, s2 = v16.inspect(ns["one_mod"]), v16.inspect(ns["two_mod"])
                    check(f"swap_one_act_{swap_idx}", s1["active"] is (swap_idx != 0), s1)
                    check(f"swap_two_act_{swap_idx}", s2["active"] is False, s2)
                    check_delta(f"swap_one_{swap_idx}", i1, s1, 0 if swap_idx == 0 else 4, 4 if swap_idx == 0 else 0)
                    check_delta(f"swap_two_{swap_idx}", i2, s2, 0, 4)
                finally:
                    target.__class__ = types.ModuleType
                for _ in range(4):
                    check_eq(f"restore_one_{swap_idx}", ns["one_mod"], (0.0,), 0.0)
                    check_eq(f"restore_two_{swap_idx}", ns["two_mod"], (0.0,), 1.0)
                r1, r2 = v16.inspect(ns["one_mod"]), v16.inspect(ns["two_mod"])
                check(f"restore_one_act_{swap_idx}", r1["active"] is True, r1)
                check(f"restore_two_act_{swap_idx}", r2["active"] is True, r2)
                check_delta(f"restore_one_{swap_idx}", s1, r1, 4, 0)
                check_delta(f"restore_two_{swap_idx}", s2, r2, 4, 0)
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_math_cold_class_swap_recovers(self) -> None:
        """Cold call during math.__class__ override must recover once restored in place."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, sys, types, weakref
            def check(label, cond, detail):
                if not cond:
                    raise AssertionError(f"{label}: {detail}")
            def check_eq(label, fn, args, want):
                got = fn(*args)
                if type(got) is not type(want) or got != want:
                    raise AssertionError(f"{label}: fn={fn.__name__} args={args!r} expected={want!r} actual={got!r}")
            def check_delta(label, before, after, nat, fb, deopt=0):
                got = (
                    after["native_ok_returns"] - before["native_ok_returns"],
                    after["stock_fallbacks"] - before["stock_fallbacks"],
                    after["deopt_exits"] - before["deopt_exits"],
                )
                want = (nat, fb, deopt)
                if got != want:
                    raise AssertionError(f"{label}: delta expected={want} actual={got} before={before} after={after}")
            seen_wr = []
            class SubMod(types.ModuleType):
                def __getattribute__(self, name):
                    if name in ("sin", "cos"):
                        return lambda x: (seen_wr.append(weakref.getweakrefcount(self)), 777.0)[1]
                    return super().__getattribute__(name)
            v16 = importlib.import_module(sys.argv[1])
            for with_wr in (True, False):
                sys.modules.pop("math", None)
                m = importlib.import_module("math")
                wr_m = weakref.ref(m) if with_wr else None
                want_wr = 1 if with_wr else 0
                orig_sin = m.sin
                ns = {"m": m}
                v16.enable(warmup=1)
                exec("def call_sin(x): return m.sin(x)\\ndef call_cos(x): return m.cos(x)", ns)
                m.__class__ = SubMod
                m.sin = lambda x: 555.0
                try:
                    seen_wr.clear()
                    v16.disable()
                    check_eq(f"base_sin_{with_wr}", ns["call_sin"], (0.0,), 777.0)
                    check_eq(f"base_cos_{with_wr}", ns["call_cos"], (0.0,), 777.0)
                    base_wr = list(seen_wr)
                    check(f"base_wr_{with_wr}", base_wr == [want_wr, want_wr], base_wr)
                    seen_wr.clear()
                    v16.enable(warmup=1)
                    b_sin, b_cos = v16.inspect(ns["call_sin"]), v16.inspect(ns["call_cos"])
                    for _ in range(12):
                        check_eq(f"cold_sin_{with_wr}", ns["call_sin"], (0.0,), 777.0)
                        check_eq(f"cold_cos_{with_wr}", ns["call_cos"], (0.0,), 777.0)
                    check(f"cold_wr_inside_{with_wr}", seen_wr == [want_wr] * 24, (want_wr, seen_wr))
                    check(f"cold_weakref_count_{with_wr}", weakref.getweakrefcount(m) == want_wr, weakref.getweakrefcount(m))
                    if wr_m is not None:
                        check("cold_wr_alive", wr_m() is m, wr_m())
                    c_sin, c_cos = v16.inspect(ns["call_sin"]), v16.inspect(ns["call_cos"])
                    check(f"cold_sin_uncompiled_{with_wr}", c_sin["compiled"] is False, c_sin)
                    check(f"cold_cos_uncompiled_{with_wr}", c_cos["compiled"] is False, c_cos)
                    for tag, pre_c, post_c in (("sin", b_sin, c_sin), ("cos", b_cos, c_cos)):
                        check(
                            f"cold_{tag}_counts_{with_wr}",
                            post_c["stock_fallbacks"] - pre_c["stock_fallbacks"] == 12
                            and post_c["native_ok_returns"] - pre_c["native_ok_returns"] == 0
                            and post_c["deopt_exits"] - pre_c["deopt_exits"] == 0,
                            (pre_c, post_c),
                        )
                finally:
                    m.__class__ = types.ModuleType
                    m.sin = orig_sin
                for _ in range(4):
                    check_eq(f"rec_sin_{with_wr}", ns["call_sin"], (0.0,), 0.0)
                    check_eq(f"rec_cos_{with_wr}", ns["call_cos"], (0.0,), 1.0)
                r_sin, r_cos = v16.inspect(ns["call_sin"]), v16.inspect(ns["call_cos"])
                check(f"rec_sin_active_{with_wr}", r_sin["active"] is True, r_sin)
                check(f"rec_cos_active_{with_wr}", r_cos["active"] is True, r_cos)
                check_delta(f"rec_sin_{with_wr}", c_sin, r_sin, 4, 0)
                check_delta(f"rec_cos_{with_wr}", c_cos, r_cos, 4, 0)
            # Also cover disable() + enable() during cold override (restore before & after enable).
            for restore_before in (True, False):
                sys.modules.pop("math", None)
                mt = importlib.import_module("math")
                ns_t = {"m": mt}
                exec(f"def tog_{int(restore_before)}(x): return m.sin(x)", ns_t)
                ft = ns_t[f"tog_{int(restore_before)}"]
                mt.__class__ = SubMod
                try:
                    check_eq(f"tog_cold_{restore_before}", ft, (0.0,), 777.0)
                    v16.disable()
                    if restore_before:
                        mt.__class__ = types.ModuleType
                        v16.enable(warmup=1)
                    else:
                        v16.enable(warmup=1)
                        check_eq(f"tog_still_{restore_before}", ft, (0.0,), 777.0)
                        mt.__class__ = types.ModuleType
                    pre = v16.inspect(ft)
                    for _ in range(4):
                        check_eq(f"tog_rec_{restore_before}", ft, (0.0,), 0.0)
                    post = v16.inspect(ft)
                    check(f"tog_active_{restore_before}", post["active"] is True, post)
                    check_delta(f"tog_rec_{restore_before}", pre, post, 4, 0)
                finally:
                    mt.__class__ = types.ModuleType
                    v16.enable(warmup=1)
            # Module data descriptor (__dict__) shadows instance dict entry; alias must still compile.
            # Test disabled and enabled on fresh unspecialized functions (stock CPython 3.15.3's
            # LOAD_ATTR_MODULE specialization itself bypasses __dict__ on repeat calls).
            sys.modules.pop("math", None)
            m_desc = importlib.import_module("math")
            m_desc.__dict__["__dict__"] = m_desc.sin
            m_desc.__dict__["my_sin"] = m_desc.sin
            try:
                ns_d = {"m": m_desc}
                exec(
                    "def call_desc_dis(x): return m.__dict__(x)\\n"
                    "def call_desc_en(x): return m.__dict__(x)\\n"
                    "def call_alias(x): return m.my_sin(x)",
                    ns_d,
                )
                v16.disable()
                try:
                    got_dis = ns_d["call_desc_dis"](0.0)
                except TypeError:
                    pass
                else:
                    raise AssertionError(f"disabled m.__dict__(0.0) returned {got_dis!r} instead of TypeError")
                v16.enable(warmup=1)
                try:
                    got_d = ns_d["call_desc_en"](0.0)
                except TypeError:
                    pass
                else:
                    raise AssertionError(f"enabled m.__dict__(0.0) returned {got_d!r} instead of TypeError")
                di = v16.inspect(ns_d["call_desc_en"])
                check(
                    "desc_uncompiled",
                    di["compiled"] is False
                    and di["native_ok_returns"] == 0
                    and di["stock_fallbacks"] == 1
                    and di["deopt_exits"] == 0,
                    di,
                )
                for _ in range(4):
                    check_eq("alias_sin", ns_d["call_alias"], (0.0,), 0.0)
                ai = v16.inspect(ns_d["call_alias"])
                check(
                    "alias_sin_native",
                    ai["compiled"] is True and ai["native_ok_returns"] == 4 and ai["stock_fallbacks"] == 0 and ai["deopt_exits"] == 0,
                    ai,
                )
            finally:
                m_desc.__dict__.pop("__dict__", None)
                m_desc.__dict__.pop("my_sin", None)
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_math_path_abi_and_long_prefix(self) -> None:
        """Production math-path formatter must preserve ABI tags and >2048B prefixes."""
        import errno
        import pathlib
        import shutil
        import subprocess
        import sys
        import sysconfig
        import tempfile
        import textwrap

        src = (pathlib.Path(__file__).resolve().parent.parent / "crates/v16-py/c_island/py315.c").read_text()
        start = src.index("#if defined(__GNUC__) || defined(__clang__)\n__attribute__((format(printf, 1, 2)))")
        end = src.index("static int has_suffix")
        helper = src[start:end]
        cc = shutil.which("cc") or shutil.which("clang")
        self.assertIsNotNone(cc, "no C compiler available")
        scratch = pathlib.Path(os.environ.get("TMPDIR", str(pathlib.Path(__file__).resolve().parent.parent)))
        harness = textwrap.dedent(f"""
            #include <stdarg.h>
            #include <stdio.h>
            #include <stdlib.h>
            #include <string.h>
            {helper}
            static void expect_case(
                const char *prefix, const char *plat, const char *t, const char *d,
                const char *want_dir_tail, const char *want_pfx
            ) {{
                char *dir = NULL, *pfx = NULL;
                if (!format_math_lookup_paths(prefix, plat, 3, 15, t, d, &dir, &pfx)) {{
                    fprintf(stderr, "format failed for t=%s d=%s\\n", t, d);
                    exit(1);
                }}
                const size_t want_len = strlen(prefix) + strlen(want_dir_tail);
                if (strlen(dir) != want_len || strcmp(dir + strlen(prefix), want_dir_tail) != 0) {{
                    fprintf(stderr, "dir mismatch len=%zu want=%zu tail=%s\\n", strlen(dir), want_len, dir + strlen(prefix));
                    exit(1);
                }}
                if (strcmp(pfx, want_pfx) != 0) {{
                    fprintf(stderr, "pfx mismatch got=%s want=%s\\n", pfx, want_pfx);
                    exit(1);
                }}
                free(dir);
                free(pfx);
            }}
            int main(void) {{
                const size_t lens[3] = {{2047u, 2048u, 2049u}};
                for (size_t i = 0; i < 3; ++i) {{
                    char buf[2300];
                    memset(buf, 'a', lens[i]);
                    buf[0] = '/';
                    buf[lens[i]] = '\\0';
                    expect_case(buf, "lib64", "", "", "/lib64/python3.15/lib-dynload", "math.cpython-315-");
                    expect_case(buf, "lib64", "", "d", "/lib64/python3.15/lib-dynload", "math.cpython-315d-");
                    expect_case(buf, "lib64", "t", "", "/lib64/python3.15t/lib-dynload", "math.cpython-315t-");
                    expect_case(buf, "lib64", "t", "d", "/lib64/python3.15t/lib-dynload", "math.cpython-315td-");
                }}
                return 0;
            }}
        """)
        with tempfile.TemporaryDirectory(prefix="v16_math_path_", dir=str(scratch)) as tmp:
            tdir = pathlib.Path(tmp)
            c_path = tdir / "path_probe.c"
            exe_path = tdir / "path_probe"
            c_path.write_text(harness)
            subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe_path)], check=True)
            subprocess.run([str(exe_path)], check=True)
            # Also exercise live canonical_math_def() under a >2048B symlinked PYTHONHOME when supported.
            try:
                real_base = pathlib.Path(sys.base_exec_prefix)
                deep = tdir
                while len(str(deep)) < 2100:
                    deep = deep / ("p" * 64)
                deep.mkdir(parents=True)
                plat = sysconfig.get_config_var("PLATLIBDIR") or "lib"
                os.symlink(real_base / plat, deep / plat)
            except OSError as exc:
                if exc.errno != errno.ENAMETOOLONG:
                    raise
            else:
                v16_root = str(pathlib.Path(_V16.__file__).resolve().parent.parent)
                child = textwrap.dedent("""
                    import importlib, math, sys
                    sys.path.insert(0, sys.argv[2])
                    if len(sys.base_exec_prefix) <= 2048:
                        raise AssertionError(f"expected >2048B base_exec_prefix, got {len(sys.base_exec_prefix)}")
                    v16 = importlib.import_module(sys.argv[1])
                    v16.enable(warmup=1)
                    def f(x): return math.sin(x)
                    for _ in range(4):
                        got = f(0.0)
                        if type(got) is not float or got != 0.0:
                            raise AssertionError(f"f(0.0) expected=0.0 actual={got!r}")
                    info = v16.inspect(f)
                    if info["native_ok_returns"] != 4 or info["stock_fallbacks"] != 0 or info["deopt_exits"] != 0:
                        raise AssertionError(f"long PYTHONHOME math failed: {info}")
                """)
                env = {**os.environ, "V16": "0", "PYTHONHOME": str(deep)}
                subprocess.run([sys.executable, "-c", child, _V16.__name__, v16_root], env=env, check=True, timeout=30)

    def test_math_owner_epoch_rebind_recompiles(self) -> None:
        """Rebinding a math global from a tainted/missing instance must wake compilation."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, sys
            def check(label, cond, detail):
                if not cond:
                    raise AssertionError(f"{label}: {detail}")
            def check_eq(label, fn, args, want):
                got = fn(*args)
                if type(got) is not type(want) or got != want:
                    raise AssertionError(f"{label}: fn={fn.__name__} args={args!r} expected={want!r} actual={got!r}")
            v16 = importlib.import_module(sys.argv[1])
            v16.enable(warmup=1)
            mod_a = importlib.import_module("math")
            del sys.modules["math"]
            mod_b = importlib.import_module("math")
            mod_b.sin = lambda x: 123.0
            del sys.modules["math"]
            mod_c = importlib.import_module("math")
            del mod_c.sin
            ns = {"m": mod_b}
            exec("def call_unsup(x): return m.sin(x)", ns)
            for _ in range(3):
                check_eq("unsup_b", ns["call_unsup"], (0.0,), 123.0)
            b_info = v16.inspect(ns["call_unsup"])
            check("unsup_b_blocked", b_info["compiled"] is False, b_info)
            ns["m"] = mod_a
            for _ in range(4):
                check_eq("rebind_a", ns["call_unsup"], (0.0,), 0.0)
            a_info = v16.inspect(ns["call_unsup"])
            check(
                "rebind_a_native",
                a_info["native_ok_returns"] - b_info["native_ok_returns"] > 0
                and a_info["stock_fallbacks"] - b_info["stock_fallbacks"] == 0
                and a_info["deopt_exits"] == 0,
                (b_info, a_info),
            )
            ns2 = {"m": mod_c}
            exec("def call_miss(x): return m.sin(x)", ns2)
            for _ in range(2):
                try:
                    ns2["call_miss"](0.0)
                except AttributeError:
                    pass
                else:
                    raise AssertionError("expected AttributeError for missing mod_c.sin")
            c_info = v16.inspect(ns2["call_miss"])
            check("miss_c_blocked", c_info["compiled"] is False, c_info)
            ns2["m"] = mod_a
            for _ in range(4):
                check_eq("rebind_miss_a", ns2["call_miss"], (0.0,), 0.0)
            a2_info = v16.inspect(ns2["call_miss"])
            check(
                "rebind_miss_a_native",
                a2_info["native_ok_returns"] - c_info["native_ok_returns"] > 0
                and a2_info["stock_fallbacks"] - c_info["stock_fallbacks"] == 0
                and a2_info["deopt_exits"] == 0,
                (c_info, a2_info),
            )
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_math_cold_parallel_and_rebind(self) -> None:
        """Math resolver must avoid init/import-lock callbacks, deadlocks, and stale rebinds."""
        import pathlib
        import subprocess
        import sys
        import textwrap

        c_src = (pathlib.Path(__file__).resolve().parent.parent / "crates/v16-py/c_island/py315.c").read_text()
        for forbidden in ("PyInit_math(", "_ModuleLockManager", "def_from_init"):
            self.assertNotIn(forbidden, c_src, f"py315.c must not call {forbidden}")
        # Every dlopen call in py315.c must carry RTLD_NOLOAD (never loads or runs initializers).
        import re as _re
        dlopens = _re.findall(r"dlopen\([^)]*\)", c_src)
        self.assertTrue(dlopens, "expected RTLD_NOLOAD dlopen check")
        for call in dlopens:
            self.assertIn("RTLD_NOLOAD", call, f"non-RTLD_NOLOAD dlopen: {call}")
        # Fixture replaced with symlink to real math.so must still be rejected by image base.
        import shutil, sysconfig, tempfile
        cc = shutil.which("cc") or shutil.which("clang")
        self.assertIsNotNone(cc, "no C compiler available")
        scratch = pathlib.Path(os.environ.get("TMPDIR", str(pathlib.Path(__file__).resolve().parent.parent)))
        with tempfile.TemporaryDirectory(prefix="v16_math_sym_", dir=str(scratch)) as tmp:
            fake_so = _build_c_ext(tmp, "math", _FAKE_MATH_SRC, file_stem="fake_math")
            ft_mode = "ft" if (hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()) else "gil"
            sym_script = textwrap.dedent("""
                import importlib, importlib.util, os, sys
                fake_so = sys.argv[2]
                is_ft = hasattr(sys, "_is_gil_enabled") and sys.argv[3] == "ft"
                def check_gil(stage):
                    if is_ft and sys._is_gil_enabled() is not False:
                        raise AssertionError(f"GIL enabled at {stage}")
                real_math = importlib.import_module("math")
                real_path = real_math.__file__
                spec = importlib.util.spec_from_file_location("math", fake_so)
                fake_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(fake_mod)
                check_gil("after_fake_load")
                os.unlink(fake_so)
                os.symlink(real_path, fake_so)
                v16 = importlib.import_module(sys.argv[1])
                v16.enable(warmup=1)
                ns = {"m": fake_mod}
                exec("def call_fake(x): return m.sin(x)", ns)
                for _ in range(4):
                    got = ns["call_fake"](0.0)
                    if got != 999.0:
                        raise AssertionError(f"symlinked fake_math returned {got!r}, expected 999.0")
                check_gil("after_fake_calls")
                info = v16.inspect(ns["call_fake"])
                if info["compiled"] is not False:
                    raise AssertionError(f"symlink-swapped fake_math compiled: {info}")
                ns_r = {"m": real_math}
                exec("def call_real(x): return m.sin(x)", ns_r)
                for _ in range(4):
                    got = ns_r["call_real"](0.0)
                    if type(got) is not float or got != 0.0:
                        raise AssertionError(f"real math returned {got!r}, expected 0.0")
                check_gil("after_real_calls")
                ri = v16.inspect(ns_r["call_real"])
                if ri["native_ok_returns"] != 4 or ri["stock_fallbacks"] != 0 or ri["deopt_exits"] != 0:
                    raise AssertionError(f"real math witness failed after symlink swap: {ri}")
            """)
            subprocess.run([sys.executable, "-c", sym_script, _V16.__name__, str(fake_so), ft_mode], env={**os.environ, "V16": "0"}, check=True, timeout=30)
        # Transient EMFILE outage (> MAX_RECOMPILES_PER_FN calls) must stay retryable and recover.
        emfile_script = textwrap.dedent("""
            import importlib, math, os, resource, sys, types
            v16 = importlib.import_module(sys.argv[1])
            v16.enable(warmup=1)
            unrel = types.ModuleType("unrelated")
            unrel.sin = lambda x: 999.0
            def f_emfile(x): return math.sin(x)
            def f_unrel(x): return unrel.sin(x)
            b0 = v16.inspect(f_emfile)
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(hard, 128)
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            fds = []
            outage_calls = 12
            try:
                while True:
                    try:
                        fds.append(os.open(os.devnull, os.O_RDONLY))
                    except OSError:
                        break
                for i in range(outage_calls):
                    got = f_emfile(0.0)
                    if type(got) is not float or got != 0.0:
                        raise AssertionError(f"EMFILE call {i} expected 0.0 got {got!r}")
                pre = v16.inspect(f_emfile)
                if pre["compiled"] is not False:
                    raise AssertionError(f"compiled during EMFILE? {pre}")
                if (
                    pre["stock_fallbacks"] - b0["stock_fallbacks"] != outage_calls
                    or pre["native_ok_returns"] - b0["native_ok_returns"] != 0
                    or pre["deopt_exits"] - b0["deopt_exits"] != 0
                ):
                    raise AssertionError(f"EMFILE window counters wrong: b0={b0} pre={pre}")
                ug = f_unrel(0.0)
                if ug != 999.0:
                    raise AssertionError(f"unrelated during EMFILE expected 999.0 got {ug!r}")
            finally:
                for fd in fds:
                    os.close(fd)
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            for _ in range(4):
                got = f_emfile(0.0)
                if type(got) is not float or got != 0.0:
                    raise AssertionError(f"recovery call expected 0.0 got {got!r}")
                ug = f_unrel(0.0)
                if ug != 999.0:
                    raise AssertionError(f"unrelated after recovery expected 999.0 got {ug!r}")
            post = v16.inspect(f_emfile)
            if (
                post["compiled"] is not True
                or post["native_ok_returns"] - pre["native_ok_returns"] != 4
                or post["stock_fallbacks"] - pre["stock_fallbacks"] != 0
                or post["deopt_exits"] - pre["deopt_exits"] != 0
            ):
                raise AssertionError(f"EMFILE recovery failed: pre={pre} post={post}")
            upost = v16.inspect(f_unrel)
            if upost["compiled"] is not False:
                raise AssertionError(f"unrelated compiled after recovery: {upost}")
        """)
        subprocess.run([sys.executable, "-c", emfile_script, _V16.__name__], env={**os.environ, "V16": "0"}, check=True, timeout=30)
        # Transient readdir() EIO after successful opendir must also stay retryable across recovery.
        if sys.platform == "linux":
            with tempfile.TemporaryDirectory(prefix="v16_readdir_eio_", dir=str(scratch)) as tmp:
                flag = pathlib.Path(tmp) / "fail_readdir"
                interpose_c = pathlib.Path(tmp) / "eio_readdir.c"
                interpose_so = pathlib.Path(tmp) / "eio_readdir.so"
                interpose_c.write_text(textwrap.dedent("""
                    #define _GNU_SOURCE
                    #include <dirent.h>
                    #include <dlfcn.h>
                    #include <errno.h>
                    #include <stdlib.h>
                    #include <unistd.h>
                    static int should_fail(void) {
                        int saved = errno;
                        const char *flag = getenv("V16_FAIL_READDIR_FLAG");
                        int hit = flag != NULL && access(flag, F_OK) == 0;
                        errno = saved;
                        return hit;
                    }
                    struct dirent *readdir(DIR *dp) {
                        static struct dirent *(*real_readdir)(DIR *) = NULL;
                        if (real_readdir == NULL) real_readdir = dlsym(RTLD_NEXT, "readdir");
                        if (should_fail()) {
                            errno = EIO;
                            return NULL;
                        }
                        return real_readdir(dp);
                    }
                    struct dirent64 *readdir64(DIR *dp) {
                        static struct dirent64 *(*real_readdir64)(DIR *) = NULL;
                        if (real_readdir64 == NULL) real_readdir64 = dlsym(RTLD_NEXT, "readdir64");
                        if (should_fail()) {
                            errno = EIO;
                            return NULL;
                        }
                        return real_readdir64(dp);
                    }
                """))
                subprocess.run(
                    [cc, "-shared", "-fPIC", str(interpose_c), "-ldl", "-o", str(interpose_so)],
                    check=True,
                )
                eio_script = textwrap.dedent("""
                    import importlib, math, os, pathlib, sys, types
                    flag = pathlib.Path(sys.argv[2])
                    v16 = importlib.import_module(sys.argv[1])
                    v16.enable(warmup=1)
                    unrel = types.ModuleType("unrelated")
                    unrel.sin = lambda x: 999.0
                    def f_eio(x): return math.sin(x)
                    def f_unrel(x): return unrel.sin(x)
                    b0 = v16.inspect(f_eio)
                    flag.write_text("1")
                    try:
                        for i in range(12):
                            got = f_eio(0.0)
                            if type(got) is not float or got != 0.0:
                                raise AssertionError(f"EIO call {i} expected 0.0 got {got!r}")
                        pre = v16.inspect(f_eio)
                        if (
                            pre["compiled"] is not False
                            or pre["stock_fallbacks"] - b0["stock_fallbacks"] != 12
                            or pre["native_ok_returns"] - b0["native_ok_returns"] != 0
                            or pre["deopt_exits"] - b0["deopt_exits"] != 0
                        ):
                            raise AssertionError(f"EIO window counters wrong: b0={b0} pre={pre}")
                        if f_unrel(0.0) != 999.0:
                            raise AssertionError("unrelated failed during EIO")
                    finally:
                        flag.unlink(missing_ok=True)
                    for _ in range(4):
                        got = f_eio(0.0)
                        if type(got) is not float or got != 0.0:
                            raise AssertionError(f"post-EIO expected 0.0 got {got!r}")
                    post = v16.inspect(f_eio)
                    if (
                        post["compiled"] is not True
                        or post["native_ok_returns"] - pre["native_ok_returns"] != 4
                        or post["stock_fallbacks"] - pre["stock_fallbacks"] != 0
                        or post["deopt_exits"] - pre["deopt_exits"] != 0
                    ):
                        raise AssertionError(f"EIO recovery failed: pre={pre} post={post}")
                    if v16.inspect(f_unrel)["compiled"] is not False:
                        raise AssertionError("unrelated compiled after EIO recovery")
                """)
                eio_env = {**os.environ, "V16": "0", "LD_PRELOAD": str(interpose_so), "V16_FAIL_READDIR_FLAG": str(flag)}
                subprocess.run([sys.executable, "-c", eio_script, _V16.__name__, str(flag)], env=eio_env, check=True, timeout=30)
        script = textwrap.dedent("""
            import importlib, importlib.machinery, sys, threading, types
            if "math" in sys.modules:
                raise AssertionError("expected fresh interpreter without math imported")
            v16 = importlib.import_module(sys.argv[1])
            # Replace _frozen_importlib entry to confirm zero Python lock callbacks run.
            orig_fi = sys.modules["_frozen_importlib"]
            lock_log = []
            proxy_fi = types.ModuleType("_frozen_importlib")
            proxy_fi.__dict__.update(orig_fi.__dict__)
            def logged_lock_mgr(name):
                lock_log.append(name)
                return orig_fi._ModuleLockManager(name)
            proxy_fi._ModuleLockManager = logged_lock_mgr
            sys.modules["_frozen_importlib"] = proxy_fi
            try:
                v16.enable(warmup=1)
                # Bounded loader/worker rendezvous: math loader waits on worker warming unrelated m.
                worker_done = threading.Event()
                loader_entered = threading.Event()
                fake = types.ModuleType("unrelated")
                fake.sin = lambda x: 999.0
                errs = []
                def worker():
                    try:
                        if not loader_entered.wait(timeout=5.0):
                            raise AssertionError("loader never entered")
                        ns_w = {"m": fake}
                        exec("def wf(x): return m.sin(x)", ns_w)
                        wf = ns_w["wf"]
                        for _ in range(16):
                            got = wf(0.0)
                            if got != 999.0:
                                raise AssertionError(f"wf(0.0) expected=999.0 actual={got!r}")
                        info = v16.inspect(wf)
                        if info["compiled"] is not False:
                            raise AssertionError(f"impostor compiled: {info}")
                    except BaseException as exc:
                        errs.append(exc)
                    finally:
                        worker_done.set()
                orig_meta = list(sys.meta_path)
                class WaitingLoader:
                    def create_module(self, spec):
                        return None
                    def exec_module(self, module):
                        loader_entered.set()
                        if not worker_done.wait(timeout=5.0):
                            raise AssertionError("deadlock: math loader timed out waiting for worker")
                        module.sin = lambda x: 0.0
                class WaitingFinder:
                    def find_spec(self, name, path, target=None):
                        if name == "math":
                            sys.meta_path[:] = orig_meta
                            return importlib.machinery.ModuleSpec(name, WaitingLoader())
                        return None
                sys.meta_path.insert(0, WaitingFinder())
                t_w = threading.Thread(target=worker)
                t_w.start()
                try:
                    importlib.import_module("math")
                finally:
                    sys.meta_path[:] = orig_meta
                    t_w.join(timeout=5.0)
                if t_w.is_alive():
                    raise AssertionError("worker thread hung")
                if errs:
                    raise errs[0]
                if lock_log:
                    raise AssertionError(f"unexpected _ModuleLockManager callbacks: {lock_log}")
                sys.modules.pop("math", None)
                real = importlib.import_module("math")
                ns_r = {"m": real}
                exec("def call_real(x): return m.sin(x)", ns_r)
                for _ in range(4):
                    got = ns_r["call_real"](0.0)
                    if type(got) is not float or got != 0.0:
                        raise AssertionError(f"call_real(0.0) expected=0.0 actual={got!r}")
                ri = v16.inspect(ns_r["call_real"])
                if ri["active"] is not True or ri["native_ok_returns"] != 4 or ri["stock_fallbacks"] != 0 or ri["deopt_exits"] != 0 or not all(e["active"] is True for e in ri["entries"]):
                    raise AssertionError(f"genuine math witness failed: {ri}")
                if lock_log:
                    raise AssertionError(f"unexpected _ModuleLockManager callbacks after real math: {lock_log}")
                # Verify KeyboardInterrupt raised during a cold override propagates exactly once.
                int_lookups = [0]
                sentinel_exc = KeyboardInterrupt("cold_int")
                class IntMod(types.ModuleType):
                    def __getattribute__(self, name):
                        if name == "sin":
                            int_lookups[0] += 1
                            if int_lookups[0] > 1:
                                raise AssertionError(f"IntMod.sin looked up {int_lookups[0]} times")
                            raise sentinel_exc
                        return super().__getattribute__(name)
                int_m = importlib.import_module("math")
                ns_i = {"m": int_m}
                exec("def call_int(x): return m.sin(x)", ns_i)
                int_m.__class__ = IntMod
                try:
                    try:
                        ns_i["call_int"](0.0)
                    except KeyboardInterrupt as exc:
                        if exc is not sentinel_exc:
                            raise AssertionError(f"unexpected KeyboardInterrupt: got={exc!r} expected={sentinel_exc!r}")
                    else:
                        raise AssertionError("KeyboardInterrupt was swallowed")
                    if int_lookups[0] != 1:
                        raise AssertionError(f"expected 1 IntMod.sin lookup, got {int_lookups[0]}")
                finally:
                    int_m.__class__ = types.ModuleType
                # Concurrent exact-ModuleType rebind against an overridden genuine math instance.
                class Override(types.ModuleType):
                    def __getattribute__(self, name):
                        if name == "sin":
                            return lambda x: 999.0
                        return super().__getattribute__(name)
                writes = [0]
                for _ in range(12):
                    sys.modules.pop("math", None)
                    m_a = importlib.import_module("math")
                    ns_rb = {"m": m_a}
                    exec("def call_rb(x): return m.sin(x)", ns_rb)
                    for _ in range(3):
                        w = ns_rb["call_rb"](0.0)
                        if type(w) is not float or w != 0.0:
                            raise AssertionError(f"warmup call_rb(0.0) expected=0.0 actual={w!r}")
                    wi = v16.inspect(ns_rb["call_rb"])
                    if wi["native_ok_returns"] != 3 or wi["stock_fallbacks"] != 0 or wi["deopt_exits"] != 0:
                        raise AssertionError(f"call_rb pre-rebind witness failed: {wi}")
                    exact_rep = types.ModuleType("math")
                    exact_rep.sin = lambda x: 999.0
                    m_a.__class__ = Override
                    rb_bar = threading.Barrier(3)
                    def rebind_t():
                        rb_bar.wait()
                        ns_rb["m"] = exact_rep
                        writes[0] += 1
                    def call_t():
                        try:
                            rb_bar.wait()
                            for _ in range(64):
                                got = ns_rb["call_rb"](0.0)
                                if got != 999.0:
                                    raise AssertionError(f"stale native result after override/rebind: {got!r}")
                        except BaseException as exc:
                            errs.append(exc)
                    def inspect_t():
                        try:
                            rb_bar.wait()
                            for _ in range(64):
                                ins = v16.inspect(ns_rb["call_rb"])
                                entry_active = any(e["active"] for e in ins["entries"])
                                if ins["active"] != entry_active or ins["active"] is not False:
                                    raise AssertionError(f"overridden/rebound inspect reported active: {ins}")
                        except BaseException as exc:
                            errs.append(exc)
                    t1 = threading.Thread(target=rebind_t)
                    t2 = threading.Thread(target=call_t)
                    t3 = threading.Thread(target=inspect_t)
                    t1.start(); t2.start(); t3.start()
                    t1.join(timeout=5.0); t2.join(timeout=5.0); t3.join(timeout=5.0)
                    if t1.is_alive() or t2.is_alive() or t3.is_alive():
                        raise AssertionError("rebind/inspect worker hung")
                    m_a.__class__ = types.ModuleType
                    if errs:
                        raise errs[0]
                if writes[0] != 12:
                    raise AssertionError(f"expected 12 rebinds, saw {writes[0]}")
            finally:
                sys.modules["_frozen_importlib"] = orig_fi
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_prebound_intrinsics_follow_callable(self) -> None:
        """First compilation must not bless a replacement under a familiar name."""
        import subprocess
        import sys
        import textwrap

        # The canonical cache lives for the process, even across enable/disable.
        script = textwrap.dedent("""
            import builtins, importlib, math, sys
            v16 = importlib.import_module(sys.argv[1])
            original = dict(vars(math))
            real_abs = abs
            def absolute(x): return abs(x)
            def alias(x): return real_abs(x)
            def sine(x): return math.sin(x)
            def binary(x, y): return math.atan2(x, y)
            def replacement(*args): return -12345
            builtins.abs = replacement
            math.sin = math.cos
            math.atan2 = math.hypot
            math.sqrt = math.pow = replacement
            def root(x): return math.sqrt(x)
            def power(x, y): return math.pow(x, y)
            cases = [(absolute, (-7,)), (alias, (-7,)), (sine, (0.0,)),
                     (binary, (3., 4.)), (root, (4.,)), (power, (2., 3.))]
            expected = [f(*args) for f, args in cases]
            v16.enable(warmup=1)
            def check(values):
                for (fn, args), want in zip(cases, values, strict=True):
                    for _ in range(8):
                        got = fn(*args)
                        if type(got) is not type(want) or got != want:
                            raise AssertionError((fn.__name__, args, got, want, v16.inspect(fn)))
            try:
                check(expected)
            finally:
                builtins.abs = real_abs
                for name in ("sin", "atan2", "sqrt", "pow"):
                    setattr(math, name, original[name])
            check([7, 7, 0., math.atan2(3., 4.), 2., 8.])
            stats = v16.inspect(alias)
            if not stats["native_ok_returns"] or stats["stock_fallbacks"] or stats["deopt_exits"]:
                raise AssertionError(("real alias", stats))
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_frame_evaluator_owns_dispatch(self) -> None:
        """A PEP 523 client sees cold and cached frames, independent of PEP 669."""
        import ctypes
        import pathlib
        import subprocess
        import sys
        import sysconfig
        import tempfile

        # Standalone CPython wheels can omit _testinternalcapi. A Python callback
        # would itself enter the evaluator recursively, so record in C instead.
        source = r"""
        #include <Python.h>
        static _PyFrameEvalFunction previous;
        // Installation is interpreter-wide; count only the exercising thread.
        static _Thread_local PyObject *target;
        static _Thread_local int hits;
        static PyObject *record(PyThreadState *ts, struct _PyInterpreterFrame *f, int exc) {
            if (target != NULL) {
                PyObject *code = PyUnstable_InterpreterFrame_GetCode(f);
                hits += code == target;
                Py_XDECREF(code);
            }
            return previous(ts, f, exc);
        }
        void start(PyObject *code) {
            PyInterpreterState *interp = PyInterpreterState_Get();
            previous = _PyInterpreterState_GetEvalFrameFunc(interp);
            target = Py_NewRef(code);
            hits = 0;
            _PyInterpreterState_SetEvalFrameFunc(interp, record);
        }
        int stop(void) {
            _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), previous);
            Py_CLEAR(target);
            return hits;
        }
        """
        env_tmp = os.environ.get("TMPDIR", "").strip()
        real_tmp = os.path.realpath(env_tmp) if env_tmp else ""
        is_sys_tmp = any(real_tmp == r or real_tmp.startswith(r + os.sep) for r in ("/tmp", "/private/tmp"))
        tmp_root = pathlib.Path(real_tmp) if (real_tmp and not is_sys_tmp) else (pathlib.Path(__file__).resolve().parents[1] / "target" / "tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="v16_eval_probe_", dir=str(tmp_root)) as tmp:
            lib = pathlib.Path(tmp) / "recorder.so"
            link = ["-shared"]
            if sys.platform == "darwin":
                link = ["-bundle", "-undefined", "dynamic_lookup"]
            subprocess.run(
                ["cc", "-fPIC", *link, "-I", sysconfig.get_path("include"), "-x", "c", "-", "-o", str(lib)],
                input=source, text=True, check=True,
            )
            recorder = ctypes.PyDLL(str(lib))
            recorder.start.argtypes = [ctypes.py_object]
            recorder.start.restype = None
            recorder.stop.argtypes = []
            recorder.stop.restype = ctypes.c_int

        call = getattr(_V16, "call", None) or _V16._v16.call
        for arity in (1, 8, 9, 32, 33):
            ns = {}
            params = ", ".join(f"a{i}" for i in range(arity))
            exec(f"def leaf({params}): return 30 // a0", ns)
            fn = ns["leaf"]
            args = (3,) * arity
            recorder.start(fn.__code__)
            try:
                self.assertEqual(fn(*args), 10)
            finally:
                cold = recorder.stop()
            self.assertEqual(cold, 1, arity)
            for _ in range(3):
                self.assertEqual(fn(*args), 10)
            before = _V16.inspect(fn)
            assert_native_witness(self, before, min_calls=3, label=f"arity={arity}")
            recorder.start(fn.__code__)
            try:
                self.assertEqual(fn(*args), 10)
                self.assertEqual(call(fn, *args), 10)
                with self.assertRaises(ZeroDivisionError):
                    fn(*(0,) * arity)
            finally:
                warm = recorder.stop()
            self.assertEqual(warm, 3, arity)
            after = _V16.inspect(fn)
            assert_counter_deltas(self, before, after, native_ok_returns=0, stock_fallbacks=3, deopt_exits=0)
            self.assertEqual(fn(*args), 10)
            assert_counter_deltas(self, after, _V16.inspect(fn), native_ok_returns=1, stock_fallbacks=0, deopt_exits=0)

    def test_poly_int_float_both_native(self) -> None:
        def poly_add(a, b):
            return a + b

        self.assertEqual(poly_add(3, 4), 7)
        self.assertEqual(poly_add(5, 6), 11)
        info_int = _V16.inspect(poly_add)
        assert_native_witness(self, info_int, label="poly_add(int,int)")
        n_int = info_int["native_ok_returns"]

        self.assertEqual(poly_add(1.5, 2.25), 3.75)
        self.assertEqual(poly_add(4.0, 5.5), 9.5)
        info_flt = _V16.inspect(poly_add)
        assert_native_witness(self, info_flt, label="poly_add(float,float)")
        self.assertGreater(info_flt["native_ok_returns"], n_int)

    def test_unrelated_global_keeps_native(self) -> None:
        ns: dict[str, Any] = {"USED": 10, "UNRELATED": 1}
        exec("def hot_g(x):\n    return x + USED\n", ns)
        fn = ns["hot_g"]
        self.assertEqual(fn(5), 15)
        self.assertEqual(fn(6), 16)
        info0 = _V16.inspect(fn)
        assert_native_witness(self, info0, label="hot_g before unrelated write")

        ns["UNRELATED"] = 999
        self.assertEqual(fn(7), 17)
        info1 = _V16.inspect(fn)
        assert_native_witness(self, info1, label="hot_g after unrelated write")
        self.assertGreater(info1["native_ok_returns"], info0["native_ok_returns"])

    def test_watched_global_respecializes(self) -> None:
        ns: dict[str, Any] = {"RATE": 2}
        exec("def scaled(x):\n    return x * RATE\n", ns)
        fn = ns["scaled"]
        self.assertEqual(fn(4), 8)
        self.assertEqual(fn(5), 10)
        info0 = _V16.inspect(fn)
        assert_native_witness(self, info0, label="scaled initial")

        ns["RATE"] = 5
        self.assertEqual(fn(4), 20)
        self.assertEqual(fn(6), 30)
        info_mut = _V16.inspect(fn)
        self.assertGreater(info_mut["stock_fallbacks"], 0)

        ns["RATE"] = 2
        self.assertEqual(fn(3), 6)
        self.assertEqual(fn(7), 14)
        info_rest = _V16.inspect(fn)
        self.assertIs(info_rest.get("compiled"), True, f"did not re-specialize: {info_rest}")
        self.assertGreater(info_rest["native_ok_returns"], info0["native_ok_returns"])

    def test_toggle_rehooks_existing_fn(self) -> None:
        def f_rehook(a: int, b: int) -> int:
            return a + b * 2

        self.assertEqual(f_rehook(1, 2), 5)
        self.assertEqual(f_rehook(3, 4), 11)
        info0 = _V16.inspect(f_rehook)
        assert_native_witness(self, info0, label="f_rehook initial")

        _V16.disable()
        self.assertEqual(f_rehook(2, 3), 8)
        _V16.enable(warmup=1)
        self.assertEqual(f_rehook(5, 6), 17)
        self.assertEqual(f_rehook(7, 8), 23)
        info1 = _V16.inspect(f_rehook)
        assert_native_witness(self, info1, label="f_rehook after re-enable")
        self.assertGreater(info1["native_ok_returns"], info0["native_ok_returns"])

    def test_explicit_call_watched_global(self) -> None:
        ns: dict[str, Any] = {"FACTOR": 3}
        exec("def mul_g(x):\n    return x * FACTOR\n", ns)
        fn = ns["mul_g"]
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        if call_fn is not None:
            self.assertEqual(call_fn(fn, 7), 21)
            self.assertEqual(call_fn(fn, 8), 24)
            info0 = _V16.inspect(fn)
            assert_native_witness(self, info0, label="mul_g explicit call")
            ns["FACTOR"] = 11
            self.assertEqual(call_fn(fn, 7), 77)
        else:
            self.assertEqual(fn(7), 21)
            self.assertEqual(fn(8), 24)
            info0 = _V16.inspect(fn)
            assert_native_witness(self, info0, label="mul_g direct call")
            ns["FACTOR"] = 11
            self.assertEqual(fn(7), 77)

    def test_math_floor_above_2p53_native(self) -> None:
        ns: dict[str, Any] = {"math": math}
        exec(
            "def f_floor(x):\n    return math.floor(x)\n"
            "def f_ceil(x):\n    return math.ceil(x)\n",
            ns,
        )
        f_floor, f_ceil = ns["f_floor"], ns["f_ceil"]
        edge = (1 << 53) + 1
        neg_edge = -((1 << 53) + 1)
        for fn, val in ((f_floor, edge), (f_floor, neg_edge), (f_ceil, edge)):
            got = fn(val)
            self.assertEqual(got, val)
            self.assertIs(type(got), int)
            self.assertEqual(fn(val), val)
            assert_native_witness(self, _V16.inspect(fn), label=f"{fn.__name__}({val})")

    def test_loop_guard_reports_nonzero(self) -> None:
        def guarded_loop(n: int, step: int) -> float:
            acc = 0.0
            for i in range(n):
                acc += step / (i + 1)
            return acc

        def guard_free_loop(n: int) -> int:
            acc = 0
            for i in range(n):
                acc ^= i
            return acc

        self.assertAlmostEqual(guarded_loop(10, 3), sum(3 / (i + 1) for i in range(10)))
        self.assertAlmostEqual(guarded_loop(12, 2), sum(2 / (i + 1) for i in range(12)))
        guarded_info = _V16.inspect(guarded_loop)
        assert_native_witness(self, guarded_info, min_calls=2, label="guarded_loop")
        self.assertGreater(
            guarded_info["guards_in_loop"],
            0,
            f"expected guarded loop guards_in_loop > 0: {guarded_info}",
        )
        self.assertGreater(
            guarded_info["compile_metrics"]["guards_in_loop"],
            0,
            f"expected guarded loop compile_metrics.guards_in_loop > 0: {guarded_info}",
        )

        self.assertEqual(guard_free_loop(10), 0 ^ 1 ^ 2 ^ 3 ^ 4 ^ 5 ^ 6 ^ 7 ^ 8 ^ 9)
        self.assertEqual(guard_free_loop(16), 0)
        free_info = _V16.inspect(guard_free_loop)
        assert_native_witness(self, free_info, min_calls=2, label="guard_free_loop")
        self.assertEqual(
            free_info["guards_in_loop"],
            0,
            f"expected guard-free loop guards_in_loop == 0: {free_info}",
        )
        self.assertEqual(
            free_info["compile_metrics"]["guards_in_loop"],
            0,
            f"expected guard-free loop compile_metrics.guards_in_loop == 0: {free_info}",
        )

    def test_globals_subclass_lookup_honored(self) -> None:
        import builtins
        import types

        class GetGlobals(dict):
            def __getitem__(self, key: Any) -> Any:
                if key == "A":
                    return 100
                if key == "abs":
                    return lambda x: x + 50
                return dict.__getitem__(self, key)

        class MissingGlobals(dict):
            def __missing__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 50
                raise KeyError(key)

        class PlainSub(dict):
            pass

        def code(src: str, name: str) -> types.CodeType:
            return next(
                c
                for c in compile(src, "<mapping>", "exec").co_consts
                if isinstance(c, types.CodeType) and c.co_name == name
            )

        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        v16_debug = importlib.import_module("v16.debug")
        cases = (
            (
                code("def f(x):\n    return x + A + abs(x)\n", "f"),
                lambda: GetGlobals({"A": 1, "__builtins__": builtins}),
                (3,),
                156,
            ),
            (
                code("def g(x):\n    return abs(x)\n", "g"),
                lambda: MissingGlobals({"__builtins__": builtins}),
                (3,),
                53,
            ),
            (
                code("def h(x):\n    return x + A\n", "h"),
                lambda: PlainSub({"A": 9, "__builtins__": builtins}),
                (3,),
                12,
            ),
        )
        for fn_code, make_globals, args, want in cases:
            for explicit in (False, True):
                fn = types.FunctionType(fn_code, make_globals())
                dr = v16_debug.dry_run(fn, args)
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("globals mapping", dr["error"].lower(), dr)
                for _ in range(4):
                    got = call_fn(fn, *args) if explicit and call_fn else fn(*args)
                    self.assertEqual(got, want)
                # INTENTIONALLY_UNCOMPILABLE: custom globals lookup cannot be constant-folded
                self.assertFalse(_V16.inspect(fn)["compiled"])

    def test_builtins_mapping_lookup_honored(self) -> None:
        import builtins
        import types

        class SubGet(dict):
            def __getitem__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 20
                return dict.__getitem__(self, key)

        class SubMissing(dict):
            def __missing__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 30
                raise KeyError(key)

        class Mapping:
            def __getitem__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 40
                raise KeyError(key)

        fn_code = next(
            c
            for c in compile("def f(x):\n    return abs(x)\n", "<mapping>", "exec").co_consts
            if isinstance(c, types.CodeType) and c.co_name == "f"
        )
        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        v16_debug = importlib.import_module("v16.debug")
        cases = (
            (lambda: SubGet(vars(builtins)), 23),
            (lambda: SubMissing(), 33),
            (lambda: Mapping(), 43),
        )
        for make_builtins, want in cases:
            for explicit in (False, True):
                fn = types.FunctionType(fn_code, {"__builtins__": make_builtins()})
                dr = v16_debug.dry_run(fn, (3,))
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("builtins mapping", dr["error"].lower(), dr)
                for _ in range(4):
                    got = call_fn(fn, 3) if explicit and call_fn else fn(3)
                    self.assertEqual(got, want)
                # INTENTIONALLY_UNCOMPILABLE: custom builtins lookup cannot be constant-folded
                self.assertFalse(_V16.inspect(fn)["compiled"])

    def test_exact_dict_custom_key_no_snapshot(self) -> None:
        import builtins
        import types

        class Key:
            def __init__(self, target: str) -> None:
                self.target = target
                self.strict = False
                self.eq_calls = 0

            def __hash__(self) -> int:
                return hash(self.target)

            def __eq__(self, other: object) -> bool:
                self.eq_calls += 1
                if self.strict:
                    raise RuntimeError("key eq")
                return other == self.target

        class StrSub(str):
            eq_calls = 0
            strict = False

            def __hash__(self) -> int:
                return str.__hash__(self)

            def __eq__(self, other: object) -> bool:
                self.eq_calls += 1
                if self.strict:
                    raise RuntimeError("str sub eq")
                return str.__eq__(self, other)

        fn_code = next(
            c
            for c in compile("def f(x):\n    return x + A\n", "<key>", "exec").co_consts
            if isinstance(c, types.CodeType) and c.co_name == "f"
        )
        v16_debug = importlib.import_module("v16.debug")
        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        for make_key in (lambda: Key("A"), lambda: StrSub("A")):
            for explicit in (False, True):
                key = make_key()
                fn = types.FunctionType(fn_code, {key: 5, "__builtins__": builtins})
                key.strict = True
                dr = v16_debug.dry_run(fn, (1,))
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("globals mapping", dr["error"].lower(), dr)
                self.assertEqual(key.eq_calls, 0, "compile invoked custom key __eq__")
                key.strict = False
                got = call_fn(fn, 1) if explicit and call_fn else fn(1)
                self.assertEqual(got, 6)
                # INTENTIONALLY_UNCOMPILABLE: non-unicode dict table cannot be snapshotted
                self.assertFalse(_V16.inspect(fn)["compiled"])
                key.strict = True
                with self.assertRaises(RuntimeError):
                    if explicit and call_fn:
                        call_fn(fn, 1)
                    else:
                        fn(1)

    def test_math_dict_custom_key_rejected(self) -> None:
        """Non-unicode keys in math.__dict__ fail closed in an isolated process."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, math, sys
            v16 = importlib.import_module(sys.argv[1])
            v16_debug = importlib.import_module("v16.debug")
            v16.enable(warmup=1)
            class Key:
                def __init__(self, target):
                    self.target = target
                    self.strict = False
                    self.eq_calls = 0
                def __hash__(self):
                    return hash(self.target)
                def __eq__(self, other):
                    self.eq_calls += 1
                    if self.strict:
                        raise RuntimeError("math key eq")
                    return other == self.target
            del math.__dict__["sin"]
            key = Key("sin")
            math.__dict__[key] = lambda x: 999.0
            key.strict = True
            key.eq_calls = 0
            def f_msin(x):
                return math.sin(x)
            dr = v16_debug.dry_run(f_msin, (0.0,))
            assert dr["ok"] is False, dr
            assert "math mapping" in dr["error"].lower(), dr
            assert key.eq_calls == 0, key.eq_calls
            try:
                f_msin(0.0)
            except RuntimeError:
                pass
            else:
                raise AssertionError("expected RuntimeError from custom math key")
            # INTENTIONALLY_UNCOMPILABLE: non-unicode math.__dict__ cannot be snapshotted
            assert v16.inspect(f_msin)["compiled"] is False
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_non_ascii_global_mutation_invalidates(self) -> None:
        ns: dict[str, Any] = {"é": 2}
        exec("def add_non_ascii(x):\n    return x + é\n", ns)
        fn = ns["add_non_ascii"]
        self.assertEqual(fn(1), 3)
        self.assertEqual(fn(4), 6)
        assert_native_witness(self, _V16.inspect(fn), label="add_non_ascii initial")

        ns["é"] = 9
        self.assertEqual(fn(1), 10)
        self.assertEqual(fn(2), 11)
        self.assertGreaterEqual(_V16.inspect(fn)["stock_fallbacks"], 1)

    def test_nested_while_counts_loop_guards(self) -> None:
        def nested_guard(n: int, a: int, b: int) -> float:
            acc = 0.0
            i = 0
            while i < n:
                acc += a / b
                j = 0
                while j < n:
                    acc += j
                    j += 1
                i += 1
            return acc

        expected = sum((7 / 2) + sum(range(4)) for _ in range(4))
        self.assertAlmostEqual(nested_guard(4, 7, 2), expected)
        self.assertAlmostEqual(nested_guard(4, 7, 2), expected)
        info = _V16.inspect(nested_guard)
        assert_native_witness(self, info, label="nested_guard")
        self.assertGreater(info["guards_in_loop"], 0, f"expected guards_in_loop > 0: {info}")

    def test_explicit_call_deopt_telemetry(self) -> None:
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        self.assertIsNotNone(call_fn, "expected v16._v16.call")

        def ovf_add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(call_fn(ovf_add, 3, 4), 7)
        info0 = _V16.inspect(ovf_add)
        assert_native_witness(self, info0, label="ovf_add_warm")
        self.assertTrue(info0["vectorcall_bound"], f"ovf_add must be hooked under enable(): {info0}")

        # Single overflow call under enable(warmup=1) must increment deopt_exits by exactly 1.
        res_ovf = call_fn(ovf_add, 2**62, 2**62)
        self.assertEqual(res_ovf, 2**63)
        self.assertIs(type(res_ovf), int)
        info1 = _V16.inspect(ovf_add)
        assert_counter_deltas(
            self,
            info0,
            info1,
            native_ok_returns=0,
            deopt_exits=1,
            stock_fallbacks=0,
            label="single overflow deopt",
        )

        # Single bool fallback call under enable(warmup=1) must increment stock_fallbacks by exactly 1.
        res_bool = call_fn(ovf_add, True, False)
        self.assertEqual(res_bool, 1)
        self.assertIs(type(res_bool), int)
        info2 = _V16.inspect(ovf_add)
        assert_counter_deltas(
            self,
            info1,
            info2,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="single bool fallback",
        )

    def test_math_domain_and_non_finite_deopts(self) -> None:
        extreme_inputs: tuple[float | int, ...] = (
            -float("inf"),
            -1e308,
            -1.0,
            -0.0,
            0.0,
            1.0,
            1e308,
            float("inf"),
            float("nan"),
            (1 << 53) + 1,
            -((1 << 53) + 1),
            1 << 63,
            -((1 << 63) + 1),
        )

        def eval_outcome(fn: Any, *args: Any) -> tuple[Any, ...]:
            try:
                val = fn(*args)
            except Exception as exc:  # noqa: BLE001 - compare exact exception type parity against stock CPython
                return ("err", type(exc).__name__)
            if isinstance(val, float):
                if math.isnan(val):
                    return ("ok", "float", "nan")
                return ("ok", "float", math.copysign(1.0, val), val)
            return ("ok", type(val).__name__, val)

        for name in ("sqrt", "sin", "cos", "fabs", "floor", "ceil"):
            ns: dict[str, Any] = {"math": math}
            exec(f"def f_{name}(x):\n    return math.{name}(x)\n", ns)
            fn = ns[f"f_{name}"]
            self.assertEqual(eval_outcome(fn, 0.5), eval_outcome(getattr(math, name), 0.5))
            if name == "sqrt":
                neg_zero = fn(-0.0)
                self.assertEqual(neg_zero, 0.0)
                self.assertEqual(math.copysign(1.0, neg_zero), -1.0)
            assert_native_witness(self, _V16.inspect(fn), label=f"math.{name}_warm")
            for x in extreme_inputs:
                with _V16.disabled():
                    expected = eval_outcome(fn, x)
                got = eval_outcome(fn, x)
                self.assertEqual(got, expected, f"math.{name}({x!r}): got={got} expected={expected}")

        ns_h: dict[str, Any] = {"math": math}
        exec("def f_hypot(x, y):\n    return math.hypot(x, y)\n", ns_h)
        f_hypot = ns_h["f_hypot"]
        self.assertEqual(f_hypot(3.0, 4.0), 5.0)
        assert_native_witness(self, _V16.inspect(f_hypot), label="math.hypot_warm")
        for x in extreme_inputs:
            for y in extreme_inputs:
                with _V16.disabled():
                    expected = eval_outcome(f_hypot, x, y)
                got = eval_outcome(f_hypot, x, y)
                self.assertEqual(
                    got, expected, f"math.hypot({x!r}, {y!r}): got={got} expected={expected}"
                )

    def test_arity_and_budget_keep_specs(self) -> None:
        set_fuel = getattr(_V16, "set_compile_fuel", None) or getattr(
            getattr(_V16, "_v16", None), "set_compile_fuel", None
        )
        self.assertIsNotNone(set_fuel, "expected set_compile_fuel")

        def add2(a: Any, b: Any) -> Any:
            return a + b

        self.assertEqual(add2(3, 4), 7)
        info0 = _V16.inspect(add2)
        assert_native_witness(self, info0, label="add2_initial")

        try:
            # Interleave wrong-arity calls, unsupported types, and compile_fuel=0.
            with self.assertRaises(TypeError):
                add2()  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                add2(1)  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                add2(1, 2, 3)  # type: ignore[call-arg]
            self.assertEqual(add2("a", "b"), "ab")
            with self.assertRaises(TypeError):
                add2(None, None)
            with self.assertRaises(TypeError):
                add2(object(), object())
            set_fuel(0)
            self.assertEqual(add2(1.5, 2.5), 4.0)

            info_pre = _V16.inspect(add2)
            self.assertIs(info_pre["compiled"], True, f"errors/fuel wiped specs: {info_pre}")
            self.assertEqual(add2(10, 20), 30)
            self.assertEqual(add2(11, 22), 33)
            info_post = _V16.inspect(add2)
            self.assertIs(info_post["compiled"], True, f"post-call lost specs: {info_post}")
            assert_counter_deltas(
                self,
                info_pre,
                info_post,
                native_ok_returns=2,
                deopt_exits=0,
                stock_fallbacks=0,
                label="post-error/fuel native survival",
            )
        finally:
            set_fuel(None)

    def test_compile_metrics_frame_spills(self) -> None:
        is_x86 = platform.machine().lower() in ("x86_64", "amd64")

        def assert_frame_abi_aligned(frame_bytes: int, label: str) -> None:
            self.assertGreater(frame_bytes, 0, f"{label}: frame_bytes must be > 0")
            if is_x86:
                self.assertEqual(
                    (frame_bytes + 8) % 16,
                    0,
                    f"{label}: x86_64 frame_bytes={frame_bytes} + 8B ret addr must be 16B-aligned",
                )
            else:
                self.assertEqual(
                    frame_bytes % 16,
                    0,
                    f"{label}: frame_bytes={frame_bytes} must be 16B-aligned",
                )

        def leaf_add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(leaf_add(4, 9), 13)
        self.assertEqual(leaf_add(5, 6), 11)
        leaf_info = _V16.inspect(leaf_add)
        assert_native_witness(self, leaf_info, min_calls=2, label="leaf_add_metrics")
        cm = leaf_info["compile_metrics"]
        assert_frame_abi_aligned(cm["frame_bytes"], "leaf_add")
        self.assertGreater(cm["pc_loc_count"], 0, f"expected pc_loc_count > 0: {cm}")
        self.assertEqual(cm["spilled_vregs"], 0, f"leaf should not spill: {cm}")

        def spill_loop(n: int) -> int:
            a0 = 1
            a1 = 2
            a2 = 3
            a3 = 4
            a4 = 5
            a5 = 6
            a6 = 7
            a7 = 8
            a8 = 9
            a9 = 10
            a10 = 11
            a11 = 12
            a12 = 13
            a13 = 14
            a14 = 15
            a15 = 16
            a16 = 17
            a17 = 18
            a18 = 19
            a19 = 20
            a20 = 21
            a21 = 22
            a22 = 23
            a23 = 24
            a24 = 25
            a25 = 26
            a26 = 27
            a27 = 28
            a28 = 29
            a29 = 30
            a30 = 31
            a31 = 32
            for _ in range(n):
                a0 = a0 + a1
                a1 = a1 + a2
                a2 = a2 + a3
                a3 = a3 + a4
                a4 = a4 + a5
                a5 = a5 + a6
                a6 = a6 + a7
                a7 = a7 + a8
                a8 = a8 + a9
                a9 = a9 + a10
                a10 = a10 + a11
                a11 = a11 + a12
                a12 = a12 + a13
                a13 = a13 + a14
                a14 = a14 + a15
                a15 = a15 + a16
                a16 = a16 + a17
                a17 = a17 + a18
                a18 = a18 + a19
                a19 = a19 + a20
                a20 = a20 + a21
                a21 = a21 + a22
                a22 = a22 + a23
                a23 = a23 + a24
                a24 = a24 + a25
                a25 = a25 + a26
                a26 = a26 + a27
                a27 = a27 + a28
                a28 = a28 + a29
                a29 = a29 + a30
                a30 = a30 + a31
                a31 = a31 + a0
            return (
                a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
                + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15
                + a16 + a17 + a18 + a19 + a20 + a21 + a22 + a23
                + a24 + a25 + a26 + a27 + a28 + a29 + a30 + a31
            )

        with _V16.disabled():
            expected_spill = spill_loop(3)
        self.assertEqual(spill_loop(3), expected_spill)
        self.assertEqual(spill_loop(3), expected_spill)
        spill_info = _V16.inspect(spill_loop)
        assert_native_witness(self, spill_info, min_calls=2, label="spill_loop_metrics")
        scm = spill_info["compile_metrics"]
        assert_frame_abi_aligned(scm["frame_bytes"], "spill_loop")
        self.assertGreater(scm["frame_bytes"], cm["frame_bytes"], f"expected larger frame: {scm}")
        self.assertGreater(scm["pc_loc_count"], 0, f"expected pc_loc_count > 0: {scm}")
        self.assertGreater(scm["spilled_vregs"], 0, f"expected spilled_vregs > 0: {scm}")

    def test_unrelated_globals_no_exhaust(self) -> None:
        ns: dict[str, Any] = {"A": 1, "B": object()}
        exec("def wait_for_b(x):\n    return x + A + B\n", ns)
        fn = ns["wait_for_b"]
        with self.assertRaises(TypeError):
            fn(1)
        for idx in range(12):
            ns["A"] = idx + 2
            with self.assertRaises(TypeError):
                fn(1)
        ns["B"] = 10
        info_pre = _V16.inspect(fn)
        self.assertEqual(fn(5), 5 + 13 + 10)
        self.assertEqual(fn(6), 6 + 13 + 10)
        info_post = _V16.inspect(fn)
        self.assertIs(info_post["compiled"], True, f"unrelated global mutations locked out fn: {info_post}")
        self.assertGreaterEqual(info_post["native_ok_returns"], 2)
        self.assertEqual(info_post["deopt_exits"], 0)
        self.assertEqual(info_post["stock_fallbacks"], info_pre["stock_fallbacks"])
        assert_counter_deltas(
            self,
            info_pre,
            info_post,
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="wait_for_b after B initialized",
        )

    def test_non_scalar_method_unhooks(self) -> None:
        class Box:
            def bump(self, delta: int) -> int:
                return delta + 1

        box = Box()
        for i in range(64):
            self.assertEqual(box.bump(i), i + 1)
        info = _V16.inspect(Box.bump)
        self.assertIs(info["vectorcall_bound"], False, f"non-scalar method stayed hooked: {info}")
        # INTENTIONALLY_UNCOMPILABLE: non-scalar receiver method unhooks after bounded misses
        self.assertIs(info["compiled"], False, f"non-scalar method must not compile: {info}")
        self.assertEqual(info["stock_fallbacks"], 4, f"expected bounded unhook after 4 misses: {info}")

        def bit_only(x: Any) -> Any:
            return x & 1

        for _ in range(16):
            with self.assertRaises(TypeError):
                bit_only(1.5)
        binfo = _V16.inspect(bit_only)
        self.assertIs(binfo["vectorcall_bound"], False, f"unsupported arg fn stayed hooked: {binfo}")
        # INTENTIONALLY_UNCOMPILABLE: bitwise op on float fails with UnsupportedArgTypes
        self.assertIs(binfo["compiled"], False, f"unsupported arg fn must not compile: {binfo}")
        self.assertEqual(binfo["stock_fallbacks"], 4, f"expected bounded unhook after 4 misses: {binfo}")

    def test_exc_table_matches_cpython(self) -> None:
        def safe_div(x: int) -> int:
            try:
                return 10 // x
            except ZeroDivisionError:
                return -1

        v16_debug = importlib.import_module("v16.debug")
        dr = v16_debug.dry_run(safe_div, (2,))
        self.assertIs(dr["ok"], False, f"exception table function must be rejected: {dr}")
        self.assertIn("exception table", dr["error"].lower(), f"missing reason: {dr}")

        for x in (5, 2, 0, -3, 0, 1):
            with _V16.disabled():
                expected = safe_div(x)
            self.assertEqual(safe_div(x), expected)
        info = _V16.inspect(safe_div)
        self.assertIs(info["vectorcall_bound"], False, f"exception table fn stayed hooked: {info}")
        # INTENTIONALLY_UNCOMPILABLE: co_exceptiontable is unsupported
        self.assertFalse(info["compiled"], f"exception table fn compiled: {info}")

    def test_liveness_bitset_over_64_locals(self) -> None:
        assigns = "\n".join(f"        l{i} = i + {i}" for i in range(130))
        src = (
            "def live_130(n: int) -> int:\n"
            "    acc = 0\n"
            "    for i in range(n):\n"
            f"{assigns}\n"
            "        acc += l0 + l63 + l64 + l65 + l127 + l128 + l129\n"
            "    return acc\n"
        )
        ns: dict[str, Any] = {}
        exec(src, ns)
        fn = ns["live_130"]
        with _V16.disabled():
            expected = fn(6)
        self.assertEqual(fn(6), expected)
        self.assertEqual(fn(9), sum((i + 0) + (i + 63) + (i + 64) + (i + 65) + (i + 127) + (i + 128) + (i + 129) for i in range(9)))
        info = _V16.inspect(fn)
        assert_native_witness(self, info, min_calls=2, label="live_130")
        self.assertEqual(info["op_names"].count("SafepointPoll"), 1, info["op_names"])

        # Self-referencing store+load sequences inside a loop keep live_in exact.
        def store_load_loop(n: int, x: int) -> int:
            a = x
            b = x + 1
            for _ in range(n):
                a = a + 1
                a, b = b, a
                c = a + b
                a = c - b
            return a + b

        with _V16.disabled():
            exp_sl = store_load_loop(7, 3)
            exp_sl2 = store_load_loop(12, -4)
        self.assertEqual(store_load_loop(7, 3), exp_sl)
        self.assertEqual(store_load_loop(12, -4), exp_sl2)
        sl_info = _V16.inspect(store_load_loop)
        assert_native_witness(self, sl_info, min_calls=2, label="store_load_loop")
        self.assertEqual(sl_info["op_names"].count("SafepointPoll"), 1, sl_info["op_names"])

    def test_range_step_overflow_deopt(self) -> None:
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        self.assertIsNotNone(call_fn, "expected v16._v16.call")

        def sum_step_pos(a: int, b: int) -> int:
            s = 0
            for i in range(a, b, 5):
                s += i
            return s

        def sum_step_neg(a: int, b: int) -> int:
            s = 0
            for i in range(a, b, -3):
                s += i
            return s

        self.assertEqual(call_fn(sum_step_neg, 10, -5), sum(range(10, -5, -3)))
        self.assertEqual(call_fn(sum_step_neg, -5, 10), 0)
        n_info = _V16.inspect(sum_step_neg)
        assert_native_witness(self, n_info, min_calls=2, label="sum_step_neg")
        self.assertEqual(n_info["guards_in_loop"], 0)
        self.assertEqual(n_info["op_names"].count("Compare"), 1)

        i64_max = (1 << 63) - 1
        self.assertEqual(call_fn(sum_step_pos, 0, 12), sum(range(0, 12, 5)))
        info0 = _V16.inspect(sum_step_pos)
        assert_native_witness(self, info0, label="sum_step_pos_warm")
        res_ovf = call_fn(sum_step_pos, i64_max - 2, i64_max)
        self.assertEqual(res_ovf, i64_max - 2)
        info1 = _V16.inspect(sum_step_pos)
        assert_counter_deltas(
            self,
            info0,
            info1,
            native_ok_returns=0,
            deopt_exits=1,
            stock_fallbacks=0,
            label="sum_step_pos overflow deopt",
        )

    def test_maglev_outer_loop_propagation(self) -> None:
        # `v` is untouched by the inner loop, only read on outer next iteration (or killed).
        def outer_live_across_inner(n: int, m: int, seed: int) -> int:
            v = seed
            acc = 0
            i = 0
            while i < n:
                if i == 2:
                    v = seed + 99
                else:
                    acc += v
                j = 0
                while j < m:
                    acc += j
                    j += 1
                i += 1
            return acc

        def sibling_loops_outer_invariant(n: int, k: int) -> int:
            acc = 0
            i = 0
            while i < n:
                j = 0
                while j < 3:
                    acc += j + k
                    j += 1
                t = 0
                while t < 2:
                    acc ^= t + k + i
                    t += 1
                i += 1
            return acc

        for fn, args_list, exp_sp in (
            (outer_live_across_inner, [(5, 3, 7), (1, 4, -2), (0, 2, 11)], 2),
            (sibling_loops_outer_invariant, [(4, 5), (0, 9), (7, -1)], 3),
        ):
            for args in args_list:
                with _V16.disabled():
                    expected = fn(*args)  # type: ignore[operator]
                self.assertEqual(fn(*args), expected, f"{fn.__name__}{args}")  # type: ignore[operator]
            info = _V16.inspect(fn)
            assert_native_witness(self, info, min_calls=len(args_list), label=fn.__name__)
            self.assertEqual(info["op_names"].count("SafepointPoll"), exp_sp, info["op_names"])

    def test_leaf_profile_and_trace_observed(self) -> None:
        """Per-thread setprofile/settrace must observe compiled narrow and wide leaf functions."""
        import sys

        def leaf(a: int, b: int) -> int:
            return a + b * 2

        def leaf_wide(
            a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int
        ) -> int:
            return a + b + c + d + e + f + g + h + i

        cases = (
            (leaf, (3, 4), 11),
            (leaf_wide, (1, 2, 3, 4, 5, 6, 7, 8, 9), 45),
        )
        def make_hook(code: Any, events: list[str], ret_self: bool) -> Any:
            def hook(frame: Any, event: str, _arg: Any) -> Any:
                if frame.f_code is code:
                    events.append(event)
                return hook if ret_self else None

            return hook

        # Pre-allocate every callback before warming so releasing a prior hook cannot bump
        # g_hot_epoch and send the observed wide call down the slow path.
        probes: list[tuple[Any, str, Any, tuple[int, ...], int, list[str], Any]] = []
        for installer, setter_name in (
            (sys.setprofile, "setprofile"),
            (sys.settrace, "settrace"),
        ):
            for fn, args, want in cases:
                events: list[str] = []
                hook = make_hook(fn.__code__, events, setter_name == "settrace")
                probes.append((installer, setter_name, fn, args, want, events, hook))

        for fn, args, want in cases:
            for i in range(4):
                self.assertEqual(fn(*args), want, f"{fn.__name__}{args} warmup#{i}")
            assert_native_witness(self, _V16.inspect(fn), min_calls=4, label=fn.__name__)

        for installer, setter_name, fn, args, want, events, hook in probes:
            before = _V16.inspect(fn)
            installer(hook)
            try:
                self.assertEqual(fn(*args), want, f"{setter_name}/{fn.__name__}{args} obs")
            finally:
                installer(None)
            after_obs = _V16.inspect(fn)
            self.assertIn("call", events, f"{setter_name}/{fn.__name__}{args}: {events}")
            self.assertIn("return", events, f"{setter_name}/{fn.__name__}{args}: {events}")
            assert_counter_deltas(
                self,
                before,
                after_obs,
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label=f"{setter_name}/{fn.__name__}{args}/obs",
            )
            for i in range(4):
                self.assertEqual(fn(*args), want, f"{setter_name}/{fn.__name__}{args} post#{i}")
            assert_counter_deltas(
                self,
                after_obs,
                _V16.inspect(fn),
                native_ok_returns=4,
                stock_fallbacks=0,
                deopt_exits=0,
                label=f"{setter_name}/{fn.__name__}{args}/post",
            )


if __name__ == "__main__":
    unittest.main()
