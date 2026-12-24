# SPDX-License-Identifier: MIT
import hashlib
import importlib
import math
import os
import struct
import sys
import sysconfig
import types
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import benchkit

REPO_ROOT = Path(__file__).resolve().parents[3]
IS_PRIM_ENGINE = not (REPO_ROOT / "cpp/src/v16/flat_ssa/driver.cpp").exists()
ENABLED_PRIM_SLICES: frozenset[str] = frozenset({
    "zero_tax_lifecycle",
    "scalar_algebra",
    "callable_dispatch",
})

COMPILE_METRIC_KEYS = (
    "compile_ns",
    "frame_bytes",
    "prim_nodes_initial",
    "prim_nodes_final",
    "rc_ops_elided",
    "rc_ops_survived",
    "virt_allocs_elided",
    "virt_commits_emitted",
    "guards_hoisted_licm",
    "guards_in_loop",
    "hot_code_bytes",
    "cold_code_bytes",
    "pc_loc_count",
    "spilled_vregs",
    "cutpoint_count",
    "strip_mode",
    "recompile_epoch",
)


def extract_target_functions(callable_obj):
    """Extract underlying Python functions referenced by a benchmark kernel callable."""
    found = []
    if isinstance(callable_obj, types.FunctionType):
        found.append(callable_obj)
    for cell in getattr(callable_obj, "__closure__", None) or ():
        try:
            item = cell.cell_contents
        except ValueError:
            continue
        if isinstance(item, types.FunctionType) and item.__name__ != "<lambda>":
            found.append(item)
    return found


@dataclass(frozen=True)
class BuildCapabilityContext:
    abi: str
    island: bool
    debug: bool
    prim_metrics: bool

    def slice_enabled(self, name: str) -> bool:
        return self.prim_metrics and name in ENABLED_PRIM_SLICES

    @classmethod
    def detect(cls, runtime):
        """Detect build ABI and require compile_metrics unconditionally on 32-primitive builds."""
        metrics = runtime.stats()
        if IS_PRIM_ENGINE:
            assert "guards_in_loop" in metrics, "32-primitive engine cannot omit compile_metrics"
        has_prim = IS_PRIM_ENGINE or ("guards_in_loop" in metrics or "prim" in metrics)
        return cls("ft" if sysconfig.get_config_var("Py_GIL_DISABLED") else "gil",
                   bool(metrics.get("core_island", False)), hasattr(runtime, "debug"),
                   has_prim)

@dataclass(frozen=True)
class BenchCase:
    number: int
    id: str
    cpp: bool
    pr: bool

    @property
    def operation(self):
        return self.id.split("/")[0]

    @property
    def workload(self):
        return self.id.split("/")[1]

    @property
    def regime(self):
        return self.id.split("/")[2].split("@")[0]

    @property
    def execution(self):
        return self.id.split("@")[1]

    @property
    def lane(self):
        return "py315t" if self.regime == "ft_core" else "py315"

    @property
    def work_units(self):
        if self.operation == "strip_simd":
            if self.workload == "pep3118_narrow_ints_bitmap":
                return 130560
            return stream_length(self.regime) * (16 if self.workload == "pep3118_f64" else 8)
        return 4096 if self.workload == "awfy_deltablue" else 1

    def prepare(self, col, seed):
        module = importlib.import_module(f"suites.{self.operation}")
        return Kernel(self, col, seed, module)

    def descriptor(self):
        impls = ["v16", "cpython"] + (["cpp-o3"] if self.cpp else [])
        return benchkit.CaseDef(self.id, self.operation,
            {"workload": self.workload, "regime": self.regime}, self.work_units,
            [f"{impl}/{self.execution}" for impl in impls], self.prepare,
            "bytes" if self.operation == "strip_simd" else "calls")


def stream_length(regime):
    return {"short_64": 64, "l2_4k": 4096, "strip_256k": 262144}.get(regime, 1024)


def canonical(value):
    if isinstance(value, float):
        return b"f" + (b"nan" if math.isnan(value) else struct.pack("!d", value))
    if isinstance(value, (list, tuple)):
        return (b"l" if isinstance(value, list) else b"t") + b"".join(
            len(part).to_bytes(8, "little") + part for part in map(canonical, value))
    if isinstance(value, bytes):
        return b"b" + value
    return (type(value).__name__ + ":" + str(value)).encode()


class Kernel:
    def __init__(self, case, col, seed, module):
        import v16
        self.runtime = v16
        self.case, self.col, self.seed, self.module = case, col, seed, module
        self.mode = col.split("/")[0]
        self.capabilities = BuildCapabilityContext.detect(v16)
        if case.lane == "py315t":
            assert self.capabilities.abi == "ft" and not sys._is_gil_enabled()
        v16.enable(warmup=2)
        self.python = module.prepare(case, seed)
        self.target = self.python
        if self.mode == "cpp-o3":
            from v16 import _bench_ref
            self.target = module.prepare_cpp(case, seed, _bench_ref)
        self.cursor = 1
        self.compile_stats = {}
        with self.context():
            for seq in (-2, -1):
                self.target(seq)
            self.canary = canonical(self.target(0))
            if self.mode == "v16":
                snap = dict(self.runtime.stats())
                for fn in extract_target_functions(self.python):
                    info = self.runtime.inspect(fn)
                    if info.get("compiled") and isinstance(info.get("compile_metrics"), dict):
                        snap.update(info["compile_metrics"])
                        if "recompile_epoch" in info:
                            snap["recompile_epoch"] = info["recompile_epoch"]
                self.compile_stats = {k: snap[k] for k in COMPILE_METRIC_KEYS if k in snap}
        self.digest = hashlib.sha256(self.canary).hexdigest()

    def context(self):
        return self.runtime.disabled() if self.mode != "v16" else nullcontext()

    def restore(self, batch):
        self.base = self.cursor
        self.cursor += batch
        self.outputs = [None] * batch
        if hasattr(self.target, "restore"):
            self.target.restore(batch)
        self.before = self.runtime.stats()

    def run_batch(self, batch):
        with self.context():
            for idx in range(batch):
                self.outputs[idx] = self.target(self.base + idx)

    def verify(self, batch):
        after = dict(self.runtime.stats())
        indices = {0, batch - 1, int.from_bytes(os.urandom(4), "little") % batch}
        with self.runtime.disabled():
            for idx in indices:
                expected = self.python(self.base + idx)
                if canonical(expected) != canonical(self.outputs[idx]):
                    return benchkit.VerifyResult(False, "", error=f"{self.case.id}: seq={self.base + idx}")
        if self.mode == "v16":
            if after.get("compiled_fns") == self.before.get("compiled_fns"):
                for k, v in self.compile_stats.items():
                    after[k] = v
            for fn in extract_target_functions(self.python):
                info = self.runtime.inspect(fn)
                if info.get("compiled") and isinstance(info.get("compile_metrics"), dict):
                    after.update(info["compile_metrics"])
                    if "recompile_epoch" in info:
                        after["recompile_epoch"] = info["recompile_epoch"]
        if self.mode == "v16" and self.capabilities.prim_metrics:
            self.module.verify(self.case, self.before, after, self.capabilities)
        if self.case.lane == "py315t":
            assert not sys._is_gil_enabled()
        aux = {key: float(value) for key, value in after.items()
               if isinstance(value, (int, float)) and math.isfinite(value)}
        if self.mode == "v16":
            targets = extract_target_functions(self.python)
            compiled_targets = sum(bool(self.runtime.inspect(fn).get("compiled")) for fn in targets)
            compiled_total = max(0, int(after.get("compiled_functions", 0)))
            compiled_delta = max(0, compiled_total -
                                    int(self.before.get("compiled_functions", 0)))
            compiled = max(compiled_targets, compiled_total, compiled_delta)
            native_calls_delta = max(0, int(after.get("native_calls", 0) -
                                            self.before.get("native_calls", 0)))
            unit_allocs_delta = max(0, int(after.get("unit_allocs", 0) -
                                           self.before.get("unit_allocs", 0)))
            is_active = compiled > 0 and native_calls_delta > 0
            aux["compiled_functions"] = float(compiled)
            aux["native_calls"] = float(native_calls_delta)
            aux["unit_allocs"] = float(unit_allocs_delta)
            aux["execution_tier"] = 1.0 if is_active else 0.0
            aux["fallback"] = 0.0 if is_active else 1.0
        return benchkit.VerifyResult(True, self.digest, aux=aux)

    def close(self):
        if hasattr(self.target, "close"):
            self.target.close()

CASES = tuple(BenchCase(*row) for row in [(1, 'zero_tax_lifecycle/uncompiled_leaf_exact/pr_core@serial', False, True), (2, 'zero_tax_lifecycle/uncompiled_kw_defaults/pr_core@serial', False, True), (3, 'zero_tax_lifecycle/rejected_generator_coro/pr_core@serial', False, True), (4, 'zero_tax_lifecycle/monitoring_and_trace_recovery/pr_core@serial', False, True), (5, 'zero_tax_lifecycle/sync_compile_latency/pr_core@serial', False, True), (6, 'zero_tax_lifecycle/subpage_reclaim_churn/pr_core@serial', False, True), (7, 'scalar_algebra/int64_multiword_mix/pr_core@serial', True, True), (8, 'scalar_algebra/floor_divmod_int_and_f64/pr_core@serial', True, True), (9, 'scalar_algebra/f64_ieee_signed_zero_nan/pr_core@serial', True, True), (10, 'scalar_algebra/cast_2p53_and_u64_narrow/pr_core@serial', False, True), (11, 'scalar_algebra/branch_join_rep_duality/pr_core@serial', False, True), (12, 'scalar_algebra/ext_locals_128/pr_core@serial', False, True), (13, 'scalar_algebra/libm_frame_pure/pr_core@serial', True, True), (14, 'callable_dispatch/sig_table_tuple_ret/pr_core@serial', False, True), (15, 'callable_dispatch/sig_table_12arg_slot4_generic/pr_core@serial', False, True), (16, 'callable_dispatch/sig_table_mutual_recursion/pr_core@serial', False, True), (17, 'callable_dispatch/staticmethod_classmethod_closure/pr_core@serial', False, True), (18, 'callable_dispatch/inherited_method_dedup/pr_core@serial', False, True), (19, 'callable_dispatch/pic_non_self_2_4_8way/pr_core@serial', False, True), (20, 'object_layout_sroa/plain_split_dict_chain/pr_core@serial', False, True), (21, 'object_layout_sroa/slotted_dataclass/pr_core@serial', True, True), (22, 'object_layout_sroa/optional_none_narrow/pr_core@serial', False, True), (23, 'object_layout_sroa/property_descriptor/pr_core@serial', False, True), (24, 'object_layout_sroa/virtual_obj_zero_escape/pr_core@serial', True, True), (25, 'object_layout_sroa/virtual_obj_cold_escape_alias/pr_core@serial', False, True), (26, 'object_layout_sroa/comprehension_2level_deforest/pr_core@serial', False, True), (27, 'container_bytes_str/list_indexed_stack/pr_core@serial', False, True), (28, 'container_bytes_str/tuple_unpack_records/pr_core@serial', False, True), (29, 'container_bytes_str/dict_watched_and_churn/pr_core@serial', False, True), (30, 'container_bytes_str/combinator_enumerate_zip/pr_core@serial', False, True), (31, 'container_bytes_str/bytes_bytearray_bitstream/pr_core@serial', True, True), (32, 'container_bytes_str/unicode_ascii_utf8/pr_core@serial', False, True), (33, 'strip_simd/pep3118_f64/short_64@serial', True, True), (34, 'strip_simd/pep3118_f64/strip_256k@serial', True, True), (35, 'strip_simd/pep3118_f32/pr_core@serial', True, True), (36, 'strip_simd/pep3118_narrow_ints_bitmap/pr_core@serial', True, True), (37, 'strip_simd/pep3118_f64/inplace_alias@serial', True, True), (38, 'strip_simd/pep3118_f64/hazard_overlap@serial', False, True), (39, 'strip_simd/pep3118_f64/strided_2d@serial', True, True), (40, 'strip_simd/pylist_int_exact_acc/pr_core@serial', False, True), (41, 'strip_simd/pylist_f64_map_seq_sum/pr_core@serial', True, True), (42, 'deopt_exceptions/strip_midlane_buffer_raii/pr_core@serial', False, True), (43, 'deopt_exceptions/widened_cutpoint_steady_post_widen/pr_core@serial', False, True), (44, 'deopt_exceptions/thrash_demote_stop_loss/pr_core@serial', False, True), (45, 'deopt_exceptions/intra_fn_try_except_finally/pr_core@serial', False, True), (46, 'deopt_exceptions/uncaught_tb_plain_closure/pr_core@serial', False, True), (47, 'free_threading_315t/ft_thread_owned_elision/ft_core@t4', False, True), (47, 'free_threading_315t/ft_thread_owned_elision/ft_core@serial', False, True), (47, 'free_threading_315t/ft_thread_owned_elision/ft_core@t2', False, False), (48, 'free_threading_315t/ft_shared_readonly_ic/ft_core@t4', False, True), (48, 'free_threading_315t/ft_shared_readonly_ic/ft_core@serial', False, True), (48, 'free_threading_315t/ft_shared_readonly_ic/ft_core@t2', False, False), (49, 'free_threading_315t/ft_shared_critical_suspend/ft_core@t4', False, True), (49, 'free_threading_315t/ft_shared_critical_suspend/ft_core@serial', False, True), (49, 'free_threading_315t/ft_shared_critical_suspend/ft_core@t2', False, False), (50, 'free_threading_315t/ft_c_ext_boundary_mix/ft_core@t4', False, True), (50, 'free_threading_315t/ft_c_ext_boundary_mix/ft_core@serial', False, True), (50, 'free_threading_315t/ft_c_ext_boundary_mix/ft_core@t2', False, False), (51, 'free_threading_315t/ft_compile_pinned_callee_stw/ft_core@t4', False, True), (51, 'free_threading_315t/ft_compile_pinned_callee_stw/ft_core@serial', False, True), (51, 'free_threading_315t/ft_compile_pinned_callee_stw/ft_core@t2', False, False), (52, 'canonical_suites/awfy_deltablue/pr_core@serial', False, True), (53, 'canonical_suites/awfy_bounce/pr_core@serial', False, True), (54, 'canonical_suites/awfy_towers/pr_core@serial', False, True), (55, 'canonical_suites/awfy_mandelbrot/pr_core@serial', True, True), (56, 'canonical_suites/clbg_nbody/pr_core@serial', True, True), (57, 'canonical_suites/clbg_spectral_norm/pr_core@serial', True, True), (58, 'canonical_suites/clbg_binarytrees/pr_core@serial', False, True), (59, 'canonical_suites/clbg_fannkuch/pr_core@serial', True, True), (60, 'canonical_suites/polybench_jacobi2d/pr_core@serial', True, True), (61, 'realworld_composites/crown_v7_pipeline/pr_core@serial', False, True), (62, 'realworld_composites/json_recursive_parser/pr_core@serial', False, True), (63, 'realworld_composites/tessera_keyed_sort/pr_core@serial', True, True), (64, 'realworld_composites/binary_vlq_smf_codec/pr_core@serial', True, True), (65, 'realworld_composites/csr_graph_dijkstra/pr_core@serial', True, True), (0, 'zero_tax_lifecycle/warmup_k1/extended@serial', False, False), (0, 'zero_tax_lifecycle/warmup_k8/extended@serial', False, False), (0, 'zero_tax_lifecycle/warmup_k32/extended@serial', False, False), (0, 'zero_tax_lifecycle/import_2k_fns/extended@serial', False, False), (0, 'zero_tax_lifecycle/setprofile_active_overhead/extended@serial', False, False), (0, 'zero_tax_lifecycle/debug_step_line_attach/extended@serial', False, False), (0, 'scalar_algebra/slots_16/extended@serial', False, False), (0, 'scalar_algebra/slots_64/extended@serial', False, False), (0, 'scalar_algebra/slots_256/extended@serial', False, False), (0, 'scalar_algebra/slots_512/extended@serial', False, False), (0, 'scalar_algebra/i64_shl_ovf_boundary/extended@serial', False, False), (0, 'scalar_algebra/u32_bit_rotations/extended@serial', False, False), (0, 'scalar_algebra/f32_to_f64_exact_widen/extended@serial', False, False), (0, 'callable_dispatch/arity_17_fallback/extended@serial', False, False), (0, 'callable_dispatch/decorator_chain_3deep/extended@serial', False, False), (0, 'callable_dispatch/callable_dunder_call/extended@serial', False, False), (0, 'callable_dispatch/inline_depth_cap/extended@serial', False, False), (0, 'callable_dispatch/kwargs_bridge_call/extended@serial', False, False), (0, 'callable_dispatch/c_profile_c_call_fallback/extended@serial', False, False), (0, 'object_layout_sroa/split_to_combined_dk_deopt/extended@serial', False, False), (0, 'object_layout_sroa/del_attr_survival/extended@serial', False, False), (0, 'object_layout_sroa/multiple_inheritance_slots/extended@serial', False, False), (0, 'object_layout_sroa/custom_getattr_reject_guard/extended@serial', False, False), (0, 'object_layout_sroa/deep_nested_virt_struct/extended@serial', False, False), (0, 'object_layout_sroa/dict_inline_values_overflow/extended@serial', False, False), (0, 'object_layout_sroa/public_fallback_peer_ratio/extended@serial', False, False), (0, 'container_bytes_str/set_membership_dedup/extended@serial', False, False), (0, 'container_bytes_str/dict_collision_funnel/extended@serial', False, False), (0, 'container_bytes_str/ucs2_bmp_scan/extended@serial', False, False), (0, 'container_bytes_str/ucs4_emoji_scan/extended@serial', False, False), (0, 'container_bytes_str/list_negative_slice_step/extended@serial', False, False), (0, 'container_bytes_str/bytearray_resize_guard/extended@serial', False, False), (0, 'container_bytes_str/dict_items_view_loop/extended@serial', False, False), (0, 'container_bytes_str/frozen_dataclass_hash/extended@serial', False, False), (0, 'deopt_exceptions/widened_cutpoint_fixed_2plus64_txn/extended@serial', False, False), (0, 'deopt_exceptions/nested_finally_context_chain/extended@serial', False, False), (0, 'deopt_exceptions/f32_316_overflow_vs_value_err/extended@serial', False, False), (0, 'deopt_exceptions/midloop_pep669_line_stepper/extended@serial', False, False), (0, 'deopt_exceptions/midloop_c_tracefunc_bdb_quit/extended@serial', False, False), (0, 'canonical_suites/awfy_richards/extended@serial', False, False), (0, 'canonical_suites/awfy_list/extended@serial', False, False), (0, 'canonical_suites/awfy_sieve/extended@serial', False, False), (0, 'canonical_suites/awfy_queens/extended@serial', False, False), (0, 'canonical_suites/awfy_storage/extended@serial', False, False), (0, 'canonical_suites/awfy_permute/extended@serial', False, False), (0, 'canonical_suites/clbg_fasta/extended@serial', False, False), (0, 'canonical_suites/polybench_gemm/extended@serial', False, False), (0, 'realworld_composites/json_recursive_parser_deep/extended@serial', False, False), (0, 'realworld_composites/json_recursive_parser_escaped/extended@serial', False, False), (0, 'realworld_composites/tessera_keyed_sort_skewed/extended@serial', False, False), (0, 'realworld_composites/tessera_keyed_sort_ties/extended@serial', False, False), (0, 'realworld_composites/binary_vlq_smf_codec_long/extended@serial', False, False), (0, 'realworld_composites/binary_vlq_smf_codec_dense/extended@serial', False, False), (0, 'realworld_composites/csr_graph_dijkstra_skewed/extended@serial', False, False), (0, 'strip_simd/pep3118_b/short_64@serial', False, False), (0, 'strip_simd/pep3118_b/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_b/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_B/short_64@serial', False, False), (0, 'strip_simd/pep3118_B/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_B/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_h/short_64@serial', False, False), (0, 'strip_simd/pep3118_h/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_h/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_H/short_64@serial', False, False), (0, 'strip_simd/pep3118_H/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_H/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_i/short_64@serial', False, False), (0, 'strip_simd/pep3118_i/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_i/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_I/short_64@serial', False, False), (0, 'strip_simd/pep3118_I/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_I/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_l/short_64@serial', False, False), (0, 'strip_simd/pep3118_l/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_l/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_L/short_64@serial', False, False), (0, 'strip_simd/pep3118_L/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_L/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_q/short_64@serial', False, False), (0, 'strip_simd/pep3118_q/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_q/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_Q/short_64@serial', False, False), (0, 'strip_simd/pep3118_Q/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_Q/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_f/short_64@serial', False, False), (0, 'strip_simd/pep3118_f/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_f/strip_256k@serial', False, False), (0, 'strip_simd/pep3118_f64/l2_4k@serial', False, False), (0, 'strip_simd/pep3118_f64/unaligned_base@serial', False, False), (61, 'realworld_composites/crown_v7_pipeline/ft_core@t4', False, False)])

PRIM_OBLIGATION_MAP = {('constant', 'i64'): ('scalar_algebra/int64_multiword_mix/pr_core@serial',), ('unary', 'i64'): ('scalar_algebra/int64_multiword_mix/pr_core@serial',), ('binary', 'i64'): ('scalar_algebra/int64_multiword_mix/pr_core@serial',), ('divmod_floor', 'i64'): ('scalar_algebra/floor_divmod_int_and_f64/pr_core@serial',), ('divmod_floor', 'f64'): ('scalar_algebra/floor_divmod_int_and_f64/pr_core@serial',), ('compare', 'bool_'): ('scalar_algebra/f64_ieee_signed_zero_nan/pr_core@serial',), ('compare', 'f64'): ('scalar_algebra/f64_ieee_signed_zero_nan/pr_core@serial',), ('select', 'f64'): ('scalar_algebra/f64_ieee_signed_zero_nan/pr_core@serial',), ('cast', 'i64'): ('strip_simd/pep3118_q/short_64@serial', 'strip_simd/pep3118_q/l2_4k@serial', 'strip_simd/pep3118_q/strip_256k@serial'), ('cast', 'u64'): ('strip_simd/pep3118_Q/short_64@serial', 'strip_simd/pep3118_Q/l2_4k@serial', 'strip_simd/pep3118_Q/strip_256k@serial'), ('cast', 'f64'): ('strip_simd/pep3118_f32/pr_core@serial',), ('unbox', 'i64'): ('scalar_algebra/int64_multiword_mix/pr_core@serial',), ('box', 'obj_ref'): ('object_layout_sroa/virtual_obj_cold_escape_alias/pr_core@serial',), ('guard_pred', 'void_'): ('object_layout_sroa/optional_none_narrow/pr_core@serial',), ('guard_epoch', 'void_'): ('container_bytes_str/dict_watched_and_churn/pr_core@serial',), ('depend_watch', 'obj_ref'): ('container_bytes_str/dict_watched_and_churn/pr_core@serial',), ('load_field', 'i64'): ('object_layout_sroa/slotted_dataclass/pr_core@serial',), ('load_field', 'f64'): ('object_layout_sroa/slotted_dataclass/pr_core@serial',), ('store_field', 'void_'): ('object_layout_sroa/slotted_dataclass/pr_core@serial',), ('load_indexed', 'obj_ref'): ('container_bytes_str/list_indexed_stack/pr_core@serial',), ('store_indexed', 'void_'): ('container_bytes_str/list_indexed_stack/pr_core@serial',), ('alloc_virt', 'obj_ref'): ('object_layout_sroa/virtual_obj_zero_escape/pr_core@serial',), ('commit_virt', 'obj_ref'): ('object_layout_sroa/virtual_obj_cold_escape_alias/pr_core@serial',), ('retain_ref', 'obj_ref'): ('container_bytes_str/list_indexed_stack/pr_core@serial',), ('release_ref', 'void_'): ('container_bytes_str/list_indexed_stack/pr_core@serial',), ('borrow_pin', 'obj_ref'): ('object_layout_sroa/plain_split_dict_chain/pr_core@serial',), ('critical_enter', 'locked_tok'): ('free_threading_315t/ft_shared_critical_suspend/ft_core@t4', 'free_threading_315t/ft_shared_critical_suspend/ft_core@serial', 'free_threading_315t/ft_shared_critical_suspend/ft_core@t2'), ('critical_exit', 'void_'): ('free_threading_315t/ft_shared_critical_suspend/ft_core@t4', 'free_threading_315t/ft_shared_critical_suspend/ft_core@serial', 'free_threading_315t/ft_shared_critical_suspend/ft_core@t2'), ('region_branch', 'void_'): ('scalar_algebra/branch_join_rep_duality/pr_core@serial',), ('region_jump', 'void_'): ('scalar_algebra/branch_join_rep_duality/pr_core@serial',), ('call_direct', 'i64'): ('callable_dispatch/sig_table_tuple_ret/pr_core@serial',), ('call_frame_pure', 'f64'): ('scalar_algebra/libm_frame_pure/pr_core@serial',), ('safepoint_poll', 'void_'): ('free_threading_315t/ft_compile_pinned_callee_stw/ft_core@t4', 'free_threading_315t/ft_compile_pinned_callee_stw/ft_core@serial', 'free_threading_315t/ft_compile_pinned_callee_stw/ft_core@t2'), ('deopt_continue', 'void_'): ('deopt_exceptions/strip_midlane_buffer_raii/pr_core@serial',), ('span_acquire', 'span_view'): ('strip_simd/pep3118_f64/short_64@serial',), ('span_release', 'void_'): ('strip_simd/pep3118_f64/short_64@serial',), ('stream_kernel', 'exact_acc'): ('strip_simd/pylist_int_exact_acc/pr_core@serial',), ('cast', 'i8'): ('strip_simd/pep3118_b/short_64@serial', 'strip_simd/pep3118_b/l2_4k@serial', 'strip_simd/pep3118_b/strip_256k@serial'), ('load_indexed', 'i8'): ('strip_simd/pep3118_b/short_64@serial', 'strip_simd/pep3118_b/l2_4k@serial', 'strip_simd/pep3118_b/strip_256k@serial'), ('store_indexed', 'i8'): ('strip_simd/pep3118_b/short_64@serial', 'strip_simd/pep3118_b/l2_4k@serial', 'strip_simd/pep3118_b/strip_256k@serial'), ('stream_kernel', 'i8'): ('strip_simd/pep3118_b/short_64@serial', 'strip_simd/pep3118_b/l2_4k@serial', 'strip_simd/pep3118_b/strip_256k@serial'), ('cast', 'u8'): ('strip_simd/pep3118_B/short_64@serial', 'strip_simd/pep3118_B/l2_4k@serial', 'strip_simd/pep3118_B/strip_256k@serial'), ('load_indexed', 'u8'): ('strip_simd/pep3118_B/short_64@serial', 'strip_simd/pep3118_B/l2_4k@serial', 'strip_simd/pep3118_B/strip_256k@serial'), ('store_indexed', 'u8'): ('strip_simd/pep3118_B/short_64@serial', 'strip_simd/pep3118_B/l2_4k@serial', 'strip_simd/pep3118_B/strip_256k@serial'), ('stream_kernel', 'u8'): ('strip_simd/pep3118_B/short_64@serial', 'strip_simd/pep3118_B/l2_4k@serial', 'strip_simd/pep3118_B/strip_256k@serial'), ('cast', 'i16'): ('strip_simd/pep3118_h/short_64@serial', 'strip_simd/pep3118_h/l2_4k@serial', 'strip_simd/pep3118_h/strip_256k@serial'), ('load_indexed', 'i16'): ('strip_simd/pep3118_h/short_64@serial', 'strip_simd/pep3118_h/l2_4k@serial', 'strip_simd/pep3118_h/strip_256k@serial'), ('store_indexed', 'i16'): ('strip_simd/pep3118_h/short_64@serial', 'strip_simd/pep3118_h/l2_4k@serial', 'strip_simd/pep3118_h/strip_256k@serial'), ('stream_kernel', 'i16'): ('strip_simd/pep3118_h/short_64@serial', 'strip_simd/pep3118_h/l2_4k@serial', 'strip_simd/pep3118_h/strip_256k@serial'), ('cast', 'u16'): ('strip_simd/pep3118_H/short_64@serial', 'strip_simd/pep3118_H/l2_4k@serial', 'strip_simd/pep3118_H/strip_256k@serial'), ('load_indexed', 'u16'): ('strip_simd/pep3118_H/short_64@serial', 'strip_simd/pep3118_H/l2_4k@serial', 'strip_simd/pep3118_H/strip_256k@serial'), ('store_indexed', 'u16'): ('strip_simd/pep3118_H/short_64@serial', 'strip_simd/pep3118_H/l2_4k@serial', 'strip_simd/pep3118_H/strip_256k@serial'), ('stream_kernel', 'u16'): ('strip_simd/pep3118_H/short_64@serial', 'strip_simd/pep3118_H/l2_4k@serial', 'strip_simd/pep3118_H/strip_256k@serial'), ('cast', 'i32'): ('strip_simd/pep3118_i/short_64@serial', 'strip_simd/pep3118_i/l2_4k@serial', 'strip_simd/pep3118_i/strip_256k@serial'), ('load_indexed', 'i32'): ('strip_simd/pep3118_i/short_64@serial', 'strip_simd/pep3118_i/l2_4k@serial', 'strip_simd/pep3118_i/strip_256k@serial'), ('store_indexed', 'i32'): ('strip_simd/pep3118_i/short_64@serial', 'strip_simd/pep3118_i/l2_4k@serial', 'strip_simd/pep3118_i/strip_256k@serial'), ('stream_kernel', 'i32'): ('strip_simd/pep3118_i/short_64@serial', 'strip_simd/pep3118_i/l2_4k@serial', 'strip_simd/pep3118_i/strip_256k@serial'), ('cast', 'u32'): ('strip_simd/pep3118_I/short_64@serial', 'strip_simd/pep3118_I/l2_4k@serial', 'strip_simd/pep3118_I/strip_256k@serial'), ('load_indexed', 'u32'): ('strip_simd/pep3118_I/short_64@serial', 'strip_simd/pep3118_I/l2_4k@serial', 'strip_simd/pep3118_I/strip_256k@serial'), ('store_indexed', 'u32'): ('strip_simd/pep3118_I/short_64@serial', 'strip_simd/pep3118_I/l2_4k@serial', 'strip_simd/pep3118_I/strip_256k@serial'), ('stream_kernel', 'u32'): ('strip_simd/pep3118_I/short_64@serial', 'strip_simd/pep3118_I/l2_4k@serial', 'strip_simd/pep3118_I/strip_256k@serial'), ('load_indexed', 'i64'): ('strip_simd/pep3118_q/short_64@serial', 'strip_simd/pep3118_q/l2_4k@serial', 'strip_simd/pep3118_q/strip_256k@serial'), ('store_indexed', 'i64'): ('strip_simd/pep3118_q/short_64@serial', 'strip_simd/pep3118_q/l2_4k@serial', 'strip_simd/pep3118_q/strip_256k@serial'), ('stream_kernel', 'i64'): ('strip_simd/pep3118_q/short_64@serial', 'strip_simd/pep3118_q/l2_4k@serial', 'strip_simd/pep3118_q/strip_256k@serial'), ('load_indexed', 'u64'): ('strip_simd/pep3118_Q/short_64@serial', 'strip_simd/pep3118_Q/l2_4k@serial', 'strip_simd/pep3118_Q/strip_256k@serial'), ('store_indexed', 'u64'): ('strip_simd/pep3118_Q/short_64@serial', 'strip_simd/pep3118_Q/l2_4k@serial', 'strip_simd/pep3118_Q/strip_256k@serial'), ('stream_kernel', 'u64'): ('strip_simd/pep3118_Q/short_64@serial', 'strip_simd/pep3118_Q/l2_4k@serial', 'strip_simd/pep3118_Q/strip_256k@serial'), ('cast', 'f32'): ('strip_simd/pep3118_f/short_64@serial', 'strip_simd/pep3118_f/l2_4k@serial', 'strip_simd/pep3118_f/strip_256k@serial'), ('load_indexed', 'f32'): ('strip_simd/pep3118_f/short_64@serial', 'strip_simd/pep3118_f/l2_4k@serial', 'strip_simd/pep3118_f/strip_256k@serial'), ('store_indexed', 'f32'): ('strip_simd/pep3118_f/short_64@serial', 'strip_simd/pep3118_f/l2_4k@serial', 'strip_simd/pep3118_f/strip_256k@serial'), ('stream_kernel', 'f32'): ('strip_simd/pep3118_f/short_64@serial', 'strip_simd/pep3118_f/l2_4k@serial', 'strip_simd/pep3118_f/strip_256k@serial'), ('load_indexed', 'f64'): ('strip_simd/pep3118_f32/pr_core@serial',), ('store_indexed', 'f64'): ('strip_simd/pep3118_f32/pr_core@serial',), ('stream_kernel', 'f64'): ('strip_simd/pep3118_f32/pr_core@serial',)}

PRIM_OPS = ('constant', 'unary', 'binary', 'divmod_floor', 'compare', 'select', 'cast', 'unbox', 'box', 'guard_pred', 'guard_epoch', 'depend_watch', 'load_field', 'store_field', 'load_indexed', 'store_indexed', 'alloc_virt', 'commit_virt', 'retain_ref', 'release_ref', 'borrow_pin', 'critical_enter', 'critical_exit', 'region_branch', 'region_jump', 'call_direct', 'call_frame_pure', 'safepoint_poll', 'deopt_continue', 'span_acquire', 'span_release', 'stream_kernel')
VAL_REPS = ('void_', 'bool_', 'i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64', 'f32', 'f64', 'obj_ref', 'exact_acc', 'span_view', 'locked_tok')

assert len(CASES) == len({case.id for case in CASES}) == 165
assert {op for op, rep in PRIM_OBLIGATION_MAP} == set(PRIM_OPS)
assert {rep for op, rep in PRIM_OBLIGATION_MAP} == set(VAL_REPS)


def cases_for_lane(lane, pr=False):
    return [case for case in CASES if case.lane == lane and (not pr or case.pr)]
