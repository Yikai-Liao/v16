// SPDX-License-Identifier: MIT
#include "v16/flat_ssa.hpp"

#include <atomic>
#include <memory>
#include <string>

#include "mixed_compiler.hpp"
#include "tiled_loops.hpp"
#include "unboxed_recursion.hpp"
#include "v16/watcher_graph.hpp"

namespace v16 {
namespace detail {

inline int classify_reflection_name(PyObject* nm) noexcept {
    const Py_ssize_t n = (nm && PyUnicode_Check(nm)) ? PyUnicode_GET_LENGTH(nm) : 0;
    const Py_UCS4 c = (n >= 3 && n <= 12 && n != 10 && n != 11) ? PyUnicode_READ_CHAR(nm, 0) : 0;
    if (c != '_' && c != 'c' && c != 'd' && c != 'e' && c != 'f' &&
        c != 'g' && c != 'l' && c != 's' && c != 'v') return 0;
    const std::string_view s = rt::py_unicode_sv(nm);
    return (s == "dir" || s == "super") ? 2 : ((s == "locals" || s == "globals" || s == "vars" ||
        s == "eval" || s == "exec" || s == "_getframe" || s == "_caller" || s == "currentframe" ||
        s == "stack" || s == "f_back" || s == "f_locals" || s == "f_globals") ? 1 : 0);
}

bool code_uses_frame_reflection(PyCodeObject* co) noexcept {
    if (!co || !co->co_names || !PyTuple_Check(co->co_names)) return false;
    const Py_ssize_t n_names = PyTuple_GET_SIZE(co->co_names);
    bool has_dir_or_super = false;
    for (Py_ssize_t i = 0; i < n_names; ++i) {
        const int c = classify_reflection_name(PyTuple_GET_ITEM(co->co_names, i));
        if (c == 1) return true;
        if (c == 2) has_dir_or_super = true;
    }
    if (!has_dir_or_super) return false;
    bool prev_frame_zero_arg = false, uses_zero_arg = false;
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        if (prev_frame_zero_arg && ins.base_op == CALL && ins.arg == 0) {
            uses_zero_arg = true;
            return false;
        }
        prev_frame_zero_arg = ins.base_op == LOAD_GLOBAL && (ins.arg >> 1) < n_names &&
            classify_reflection_name(PyTuple_GET_ITEM(co->co_names, ins.arg >> 1)) == 2;
        return true;
    });
    return uses_zero_arg;
}

inline bool is_provably_local_pure(PyFunctionObject* fn, PyCodeObject* co, MixedSsaState& comp,
    bool allow_list_f64_store_only = false, bool self_rec_only = false) noexcept {
    if (!fn || !co || co->co_nfreevars != 0 ||
        !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
    bool ok = true;
    uint8_t cstk[64];
    size_t csp = 0;
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        if (is_pure_local_scalar_op(b) || b == BUILD_TUPLE) return true;
        if (b == UNPACK_SEQUENCE)
            return ok = self_rec_only && (ins.raw_op == UNPACK_SEQUENCE_TUPLE ||
                                          ins.raw_op == UNPACK_SEQUENCE_TWO_TUPLE);
        if (b == LOAD_FAST_AND_CLEAR || b == BINARY_OP || b == GET_ITER || b == END_FOR ||
            b == POP_ITER || b == STORE_SUBSCR || b == RERAISE)
            return ok = (!self_rec_only || (b == BINARY_OP && a >= 0 && a < 13));
        if (b == BUILD_LIST || b == LIST_APPEND || b == LIST_EXTEND ||
            b == BINARY_SLICE || b == STORE_SLICE || b == BUILD_SLICE)
            return ok = (!self_rec_only && !allow_list_f64_store_only);
        if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE || b == POP_JUMP_IF_NONE ||
            b == POP_JUMP_IF_NOT_NONE || b == JUMP_FORWARD || b == JUMP_BACKWARD ||
            b == JUMP_BACKWARD_NO_INTERRUPT || b == FOR_ITER) {
            csp = 0;
            return ok = !(self_rec_only &&
                (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT || b == FOR_ITER));
        }
        if (b == LOAD_GLOBAL) {
            const int nidx = a >> 1;
            if (nidx < 0 || nidx >= PyTuple_GET_SIZE(co->co_names)) return ok = false;
            PyObject* nm = PyTuple_GET_ITEM(co->co_names, nidx);
            if (self_rec_only) {
                PyObject* g = nullptr;
                const bool s = (a & 1) && csp < 32 &&
                    WatcherGraph::instance().watched_dict_lookup(fn->func_globals, nm, g) &&
                    g == reinterpret_cast<PyObject*>(fn);
                if (s) {
                    comp.unit.watched_dict_keys.push_back({fn->func_globals, nm, g});
                    comp.keep_py_ref(nm);
                    cstk[csp++] = 1u;
                }
                Py_XDECREF(g);
                return ok = s;
            }
            bool pure_fn = false;
            if (!comp.watch_pure_global(fn, nm, true, pure_fn) || ((a & 1) && csp >= 64))
                return ok = false;
            if (a & 1) cstk[csp++] = pure_fn ? 1u : 0u;
            return true;
        }
        if (b == PUSH_NULL)
            return (ok = (!self_rec_only && csp < 64)) ? (cstk[csp++] = 0u, true) : false;
        if (b == CALL) return ok = (csp > 0 && cstk[--csp] != 0u);
        return ok = false;
    });
    return ok;
}

inline void apply_all_param_hints(
    CompiledPyUnit& u, const ParamHints& hints, bool mark_used) noexcept {
    u.compiled_param_hints = hints;
    for (size_t hi = 0; hi < hints.size(); ++hi) {
        if (hints[hi].kind != HintKind::None) {
            if (mark_used) u.used_type_hints = true;
            u.hinted_param_mask |= (1ULL << hi);
        }
    }
}

inline bool sample_fits_i64(PyObject* o, bool* out_f29 = nullptr) noexcept {
    if (!is_exact_py_int(o)) return false;
    int ov = 0;
    const long long v = PyLong_AsLongLongAndOverflow(o, &ov);
    if (ov != 0 || (v == -1 && PyErr_Occurred())) return PyErr_Clear(), false;
    if (out_f29) *out_f29 = (v >= -I64_BOUND_F29 && v <= I64_BOUND_F29);
    return true;
}

struct ParamPlan {
    HomeKind hk = HomeKind::BorrowedObj;
    PyTypeObject* tp = nullptr;
    ValType evt = ValType::Unknown;
    bool from_hint = false, f29_ok = true, guard_f29 = false, virt_tup = false;
};

inline uint16_t emit_planned_param(
    MixedSsaState& c, substrate::MachProgram& p, substrate::FrameSlot ok_s,
    uint16_t raw_a, uint16_t bail_l, uint32_t ln, const ParamPlan& pl, bool bound_f29) {
    using namespace v16::substrate;
    if (pl.hk == HomeKind::Float64) return emit_unbox_f64(p, raw_a, ok_s, bail_l, ln, pl.from_hint);
    if (pl.hk == HomeKind::Bool) return c.emit_unbox_bool(p, raw_a, bail_l, ln);
    if (pl.hk == HomeKind::Int64) {
        uint16_t iv = emit_unbox_i64(p, raw_a, ok_s, bail_l, ln);
        if (bound_f29) {
            p.br_cmp(CondCode::Lt, iv, p.imm_i64(-I64_BOUND_F29, ln), bail_l, ln);
            p.br_cmp(CondCode::Gt, iv, p.imm_i64(I64_BOUND_F29, ln), bail_l, ln);
        }
        return iv;
    }
    if (pl.tp) {
        c.emit_guard_type(p, raw_a, pl.tp, bail_l, ln);
        if ((pl.tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && pl.tp->tp_version_tag != 0u) {
            uint16_t ver = p.new_vreg(false);
            p.emit({.op = MachOp::LoadU32, .dst = ver,
                    .lhs = p.ld_i64(raw_a, abi::PYOBJECT_TYPE_OFF, ln),
                    .imm32 = rt::kTpVersionOff, .py_line = ln});
            p.br_cmp_imm(CondCode::Ne, ver, int32_t(pl.tp->tp_version_tag), bail_l, ln);
        }
    }
    return raw_a;
}

} // namespace detail

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs, uint64_t current_watcher_epoch,
    v16::substrate::TargetArch target_arch, bool materialize_exec, bool allow_type_hints,
    bool require_profitable, const CompileProfileView* profile_view) {
    using namespace detail;
    using namespace v16::substrate;

    auto unit = std::make_shared<CompiledPyUnit>();
    static std::atomic<uint64_t> g_next_id{1};
    unit->unit_uid = g_next_id.fetch_add(1u, std::memory_order_relaxed);
    unit->code_id = static_cast<uint32_t>(unit->unit_uid);
    register_unit_pending_calls(unit->unit_uid);
    if (code_obj->co_qualname && PyUnicode_Check(code_obj->co_qualname))
        if (const char* q = PyUnicode_AsUTF8(code_obj->co_qualname)) unit->qualname = q;
    unit->expected_nargs = int(nargs);
    unit->target_arch = target_arch;
    unit->compile_watcher_epoch = current_watcher_epoch;
    unit->code_obj = reinterpret_cast<PyObject*>(code_obj);
    unit->compiled_globals = func_obj ? func_obj->func_globals : nullptr;
    unit->compiled_builtins = func_obj ? func_obj->func_builtins : nullptr;
    unit->param_types.fill(ValType::PyObj);

    const bool inspect_mode = !materialize_exec;
    if (inspect_mode) unit->inspect_data = std::make_unique<InspectPayload>();
    if (!func_obj || !code_obj || nargs < 0 || nargs > 16 ||
        code_obj->co_nlocalsplus > MAX_JIT_LOCALS) {
        unit->error = "UNSUPPORTED_SIGNATURE";
        return unit;
    }

    const uint64_t trusted_hint_mask =
        allow_type_hints ? (profile_view ? profile_view->trusted_hint_mask : ~0ULL) : 0ULL;
    const uint64_t param_poly_mask = profile_view ? profile_view->param_poly_mask : 0ULL;
    const ParamHints hints = (trusted_hint_mask != 0ULL)
        ? extract_param_hints(func_obj, code_obj, trusted_hint_mask) : ParamHints{};

    PyTypeObject* sample_self_tp = (nargs > 0 && sample_args && sample_args[0] &&
         (Py_TYPE(sample_args[0])->tp_flags & Py_TPFLAGS_HEAPTYPE))
            ? Py_TYPE(sample_args[0]) : nullptr;
    dct8::lexical_scope outer_scope;
    CompileArena outer_arena(outer_scope);
    ArenaVec<int32_t> attr_nidxs(outer_arena);
    LocalMask pre_defs{}, must_pyslot_mask{}, root_join_live{};
    uint32_t pstk[32]{};
    size_t psp = 0;
    uint16_t non_fwd_mask = 0, range_stop_mask = 0;
    bool has_br = false, mut = false, has_del_attr = false;
    const Py_ssize_t n_nm = code_obj->co_names ? PyTuple_GET_SIZE(code_obj->co_names) : 0;
    auto pbit = [&](int s) noexcept -> uint32_t {
        return (s >= 0 && s < nargs) ? (1u << unsigned(s)) : 0u;
    };
    auto ppush = [&](uint32_t m) noexcept {
        if (psp < 32) pstk[psp++] = m;
        else non_fwd_mask |= uint16_t(m);
    };
    auto ppop = [&](int cnt, bool use) noexcept {
        for (int k = 0; k < cnt; ++k) {
            uint32_t m = psp ? pstk[--psp] : 0u;
            if (use) non_fwd_mask |= uint16_t(m);
        }
    };
    rt::for_each_bytecode<false>(code_obj, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == LOAD_FAST_CHECK || b == LOAD_FAST_AND_CLEAR || b == DELETE_FAST)
            must_pyslot_mask.set(a);
        if (b == STORE_FAST || b == LOAD_FAST_AND_CLEAR || b == DELETE_FAST) pre_defs.set(a);
        else if (b == STORE_FAST_STORE_FAST || b == STORE_FAST_LOAD_FAST) {
            pre_defs.set((a >> 4) & 0xF);
            if (b == STORE_FAST_STORE_FAST) pre_defs.set(a & 0xF);
        } else if (b == JUMP_FORWARD || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                   b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE || b == POP_JUMP_IF_NONE ||
                   b == POP_JUMP_IF_NOT_NONE || b == FOR_ITER) has_br = true;
        else if (b == STORE_ATTR || b == LOAD_ATTR) {
            mut = true;
            const int ni = (b == LOAD_ATTR) ? (a >> 1) : a;
            if ((b == STORE_ATTR || !(a & 1)) && ni >= 0 && ni < n_nm) {
                bool dup = false; for (int32_t p : attr_nidxs) dup |= (p == ni);
                if (!dup) (void)attr_nidxs.push_back(ni);
            }
        } else if (b == DELETE_ATTR) mut = has_del_attr = true;
        else if (b == STORE_SUBSCR || b == DELETE_SUBSCR || b == MAKE_FUNCTION ||
                 b == LOAD_GLOBAL || b == CALL || b == CALL_KW) mut = true;

        if (b == RESUME || b == NOP || b == NOT_TAKEN || b == COPY_FREE_VARS || b == DELETE_FAST) {}
        else if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
                 b == LOAD_FAST_AND_CLEAR) ppush(pbit(a));
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            ppush(pbit((a >> 4) & 0xF)); ppush(pbit(a & 0xF));
        } else if (b == COPY) ppush((a > 0 && psp >= size_t(a)) ? pstk[psp - size_t(a)] : 0u);
        else if (b == SWAP) {
            if (a >= 2 && psp >= size_t(a)) std::swap(pstk[psp - 1], pstk[psp - size_t(a)]);
        } else if (b == LOAD_CONST || b == LOAD_SMALL_INT || b == LOAD_COMMON_CONSTANT ||
                   b == LOAD_DEREF || b == PUSH_NULL || b == FOR_ITER) ppush(0u);
        else if (b == LOAD_GLOBAL) {
            const std::string_view gs = ((a >> 1) < n_nm)
                ? rt::py_unicode_sv(PyTuple_GET_ITEM(code_obj->co_names, a >> 1))
                : std::string_view{};
            ppush((gs == "range" || gs == "xrange") ? 0x10000u : 0u);
            if (a & 1) ppush(0u);
        } else if (b == POP_TOP || b == END_FOR || b == LIST_APPEND || b == SET_ADD ||
                   b == STORE_GLOBAL || b == RETURN_VALUE) {
            ppop(1, false); if (b == RETURN_VALUE) psp = 0;
        } else if (b == MAP_ADD || b == POP_ITER || b == IS_OP) {
            ppop(2, false); if (b == IS_OP) ppush(0u);
        } else if (b == BUILD_TUPLE || b == BUILD_LIST || b == BUILD_SET || b == BUILD_MAP) {
            ppop(a * (b == BUILD_MAP ? 2 : 1), false); ppush(0u);
        } else if (b == STORE_FAST_LOAD_FAST) { ppop(1, true); ppush(pbit(a & 0xF)); }
        else if (b == STORE_FAST || b == DELETE_ATTR || b == POP_JUMP_IF_FALSE ||
                 b == POP_JUMP_IF_TRUE || b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE)
            ppop(1, true);
        else if (b == STORE_FAST_STORE_FAST || b == STORE_ATTR || b == DELETE_SUBSCR) ppop(2, true);
        else if (b == STORE_SUBSCR) ppop(3, true);
        else if (b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT || b == TO_BOOL ||
                 b == MAKE_FUNCTION || b == CALL_INTRINSIC_1 || b == LOAD_ATTR || b == GET_ITER) {
            ppop(1, true); ppush(0u);
            if (b == GET_ITER || (b == LOAD_ATTR && (a & 1))) ppush(0u);
        } else if (b == BINARY_OP || b == COMPARE_OP || b == CONTAINS_OP) {
            ppop(2, true); ppush(0u);
        } else if (b == CALL || b == CALL_KW) {
            if (b == CALL && a == 1 && psp >= 3 && ((pstk[psp - 3] | pstk[psp - 2]) & 0x10000u))
                range_stop_mask |= uint16_t(pstk[psp - 1]);
            ppop(a + 2 + (b == CALL_KW ? 1 : 0), true); ppush(0u);
        } else ppop(int(psp), true);
        return true;
    });
    BytecodeCfg root_cfg = has_br ? analyze_bytecode_cfg(outer_arena, code_obj)
                                  : BytecodeCfg(outer_arena);
    if (!has_br) root_cfg.set_all_defs(pre_defs);
    unit->has_loop = root_cfg.has_loop;
    if (has_br) for (Py_ssize_t pc = 0, n = Py_SIZE(code_obj); pc < n; ++pc)
        if (root_cfg.is_join(pc)) root_cfg.or_live_into(pc, root_join_live);

    ArenaHashSet<std::string_view> mut_attrs(outer_arena);
    ArenaVec<uint8_t> mut_params(outer_arena);
    if (!mut_params.resize_zeroed(static_cast<size_t>(nargs))) {
        unit->error = "ARENA_OOM";
        return unit;
    }
    bool has_self_rec = false, has_external_call = false;
    if (mut) scan_mutations(outer_arena, func_obj, 0, mut_attrs, mut_params,
                            has_self_rec, sample_self_tp, &has_external_call);
    if (outer_arena.oom()) { unit->error = "ARENA_OOM"; return unit; }

    if (unit->has_loop && nargs >= 1 && nargs <= 3 &&
        (!sample_args || !PyLong_Check(sample_args[0]) ||
         (nargs == 3 && !PyLong_Check(sample_args[1]))) &&
        try_compile_tiled_loop(outer_arena, func_obj, code_obj, hints, sample_args, nargs,
                               target_arch, materialize_exec, inspect_mode, *unit, false, false)) {
        apply_all_param_hints(*unit, hints, true);
        return unit;
    }
    if (has_self_rec &&
        try_compile_unboxed_recursion(outer_arena, func_obj, code_obj, hints, sample_args,
                                      nargs, target_arch, materialize_exec, inspect_mode, *unit)) {
        apply_all_param_hints(*unit, hints, false);
        return unit;
    }

    std::array<ParamPlan, 16> plans{};
    bool rec_has_unboxed = false, rec_f29_ok = true;
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        const size_t idx = size_t(i);
        ParamHint ph = (i < Py_ssize_t(hints.size())) ? hints[idx] : ParamHint{};
        PyObject* sa = sample_args ? sample_args[i] : nullptr;
        const bool p_spec = allow_type_hints &&
            (((trusted_hint_mask >> unsigned(i)) & 1ULL) != 0ULL) &&
            (((param_poly_mask >> unsigned(i)) & 1ULL) == 0ULL);
        bool f29 = false;
        const bool fit_i = sample_fits_i64(sa, &f29);
        ParamPlan& pl = plans[idx];
        pl.f29_ok = !sa || f29;
        if (ph.kind == HintKind::Float64 && (!sa || PyFloat_CheckExact(sa) || is_exact_py_int(sa)))
            { pl.hk = HomeKind::Float64; pl.from_hint = true; }
        else if (ph.kind == HintKind::Int64 && (!sa || fit_i))
            { pl.hk = HomeKind::Int64; pl.from_hint = true; }
        else if (ph.kind == HintKind::Bool && (!sa || PyBool_Check(sa)))
            { pl.hk = HomeKind::Bool; pl.from_hint = true; }
        else if ((ph.kind == HintKind::ListF64 || ph.kind == HintKind::ListI64) &&
                 (!sa || PyList_CheckExact(sa))) {
            pl.tp = &PyList_Type; pl.from_hint = true;
            pl.evt = (ph.kind == HintKind::ListF64) ? ValType::Float64 : ValType::Int64;
        } else if (ph.kind == HintKind::BytesBuf && sa &&
                   (PyBytes_CheckExact(sa) || PyByteArray_CheckExact(sa))) {
            pl.tp = Py_TYPE(sa); pl.from_hint = true;
        } else if (ph.kind == HintKind::ExactClass && ph.cls && (!sa || Py_TYPE(sa) == ph.cls)) {
            PyUnstable_Type_AssignVersionTag(ph.cls);
            pl.tp = ph.cls; pl.from_hint = true;
        } else if (p_spec && sa) {
            if (PyBool_Check(sa)) pl.hk = HomeKind::Bool;
            else if (fit_i &&
                     (((non_fwd_mask >> unsigned(i)) & 1u) != 0u || root_cfg.is_def(int(i))))
                pl.hk = HomeKind::Int64;
            else if (PyFloat_CheckExact(sa)) pl.hk = HomeKind::Float64;
            else if (PyList_CheckExact(sa)) {
                pl.tp = &PyList_Type;
                pl.evt = mut_params[idx] ? ValType::Unknown : sample_list_elem_vt(sa);
            } else if (PyBytes_CheckExact(sa)) pl.tp = &PyBytes_Type;
            else if (PyByteArray_CheckExact(sa)) pl.tp = &PyByteArray_Type;
            else if (PyUnicode_CheckExact(sa)) pl.tp = &PyUnicode_Type;
            else if (PyDict_CheckExact(sa)) pl.tp = &PyDict_Type;
            else if (rt::get_array_type() && Py_TYPE(sa) == rt::get_array_type()) {
                pl.tp = rt::get_array_type();
                const auto* d = *reinterpret_cast<const void* const*>(
                    reinterpret_cast<const char*>(sa) + abi::PYARRAY_DESCR_OFF);
                if (rt::get_array_double_descr() && d == rt::get_array_double_descr())
                    pl.evt = ValType::Float64;
            } else if (PyTuple_CheckExact(sa) && Py_SIZE(sa) >= 1 && Py_SIZE(sa) <= 4 &&
                       !root_join_live.test(int(i))) pl.virt_tup = true;
            else if (Py_TYPE(sa)->tp_flags & Py_TPFLAGS_HEAPTYPE) {
                PyUnstable_Type_AssignVersionTag(Py_TYPE(sa));
                pl.tp = Py_TYPE(sa);
            }
        }
        if (pl.hk == HomeKind::Int64 && unit->has_loop && !root_cfg.is_def(int(i)) &&
            ((range_stop_mask >> unsigned(i)) & 1u) != 0u && sa && f29) pl.guard_f29 = true;
        if (pl.hk != HomeKind::BorrowedObj) {
            rec_has_unboxed = true;
            if (pl.hk == HomeKind::Int64 && !pl.f29_ok) rec_f29_ok = false;
        }
    }

    bool box_joins = false, en_sroa = true, en_self_promote = true;
    bool en_proven_list_f64 = true, force_rec_se = false, drop_unboxed_rec = false;
    std::array<uint32_t, 16> forced_se_hdrs{};
    size_t forced_se_hdr_n = 0;

    for (int attempt = 0; attempt < 7; ++attempt) {
        if (attempt > 0) unit->reset_for_retry();
        dct8::lexical_scope attempt_scope;
        CompileArena attempt_arena(attempt_scope);

        ScopedMixedCompiler comp_holder(
            attempt_arena, func_obj, code_obj, *unit, box_joins, en_sroa, inspect_mode);
        MixedSsaState& comp = *comp_holder.ptr;
        comp.cur_line = uint32_t(code_obj->co_firstlineno);
        comp.forced_se_hdrs = &forced_se_hdrs;
        comp.forced_se_hdr_n = &forced_se_hdr_n;

        const bool rec_has_side_effects = has_self_rec &&
            (force_rec_se || has_external_call || !mut_attrs.empty() ||
             !is_provably_local_pure(func_obj, code_obj, comp, false, true));
        comp.self_rec_has_side_effects = rec_has_side_effects;
        const bool params_immut = (root_cfg.all_defs & ((1ULL << nargs) - 1ULL)) == 0;
        const bool use_unboxed_rec =
            has_self_rec && rec_has_unboxed && (!rec_has_side_effects || rec_f29_ok) &&
            !drop_unboxed_rec && (!box_joins || params_immut) &&
            allow_type_hints && materialize_exec &&
            target_arch == host_arch() && nargs >= 1 && nargs <= 4 &&
            code_obj->co_nfreevars == 0 && code_obj->co_kwonlyargcount == 0 &&
            !(code_obj->co_flags & (CO_VARARGS | CO_VARKEYWORDS)) &&
            (must_pyslot_mask.w[0] & ((1ULL << nargs) - 1ULL)) == 0;
        uint16_t lbl_rec_err = 0;

        if (use_unboxed_rec) {
            comp.unboxed_self_rec = true;
            comp.unboxed_rec_bounded_i64 = rec_has_side_effects;
            comp.inner_param_count = size_t(nargs);
            comp.inner_param_kinds.fill(HomeKind::BorrowedObj);
            comp.inner_param_tps.fill(nullptr);
            comp.mp.num_params = uint8_t(nargs + 2);
            for (Py_ssize_t i = 0; i < nargs; ++i) {
                comp.inner_param_kinds[size_t(i)] = plans[size_t(i)].hk;
                comp.inner_param_tps[size_t(i)] = plans[size_t(i)].tp;
                comp.mp.new_vreg(plans[size_t(i)].hk == HomeKind::Float64);
            }
            comp.v_depth_rem = comp.mp.new_vreg(false);
            comp.v_bail = comp.mp.new_vreg(false);
        } else {
            comp.mp.num_params = 4;
            comp.v_args = comp.mp.new_vreg(false);
            (void)comp.mp.new_vreg(false);
            comp.v_ctx = comp.mp.new_vreg(false);
            comp.v_bail = comp.mp.new_vreg(false);
        }
        comp.v_ret_obj = comp.mp.new_vreg(false);

        comp.lbl_func_ret = comp.mp.new_label();
        uint16_t lbl_entry_bail = comp.mp.new_label();
        comp.lbl_bail_type = comp.mp.new_label();
        comp.lbl_bail_ovf = comp.mp.new_label();
        comp.lbl_raise_div0 = comp.mp.new_label();
        comp.lbl_raise_overflow = comp.mp.new_label();
        comp.lbl_callee_exc = comp.mp.new_label();
        comp.lbl_prop_bail = comp.mp.new_label();
        if (use_unboxed_rec) {
            lbl_rec_err = comp.mp.new_label();
            comp.mp.br_cmp_imm(CondCode::Le, comp.v_depth_rem, 0, lbl_rec_err, comp.cur_line);
        }

        ArenaVec<BVal> init_args(attempt_arena);
        if (!init_args.resize(static_cast<size_t>(nargs))) {
            unit->error = "ARENA_OOM";
            return unit;
        }

        for (Py_ssize_t i = 0; i < nargs; ++i) {
            const size_t idx = size_t(i);
            const ParamPlan& pl = plans[idx];
            PyObject* sa = sample_args ? sample_args[i] : nullptr;
            if (pl.from_hint && !use_unboxed_rec) {
                unit->used_type_hints = true;
                unit->hinted_param_mask |= (1ULL << idx);
                if (idx < ParamHints::kMax) {
                    unit->compiled_param_hints[idx] = hints[idx];
                    unit->compiled_param_hints.count =
                        std::max(unit->compiled_param_hints.count, idx + 1u);
                }
            }
            if (!use_unboxed_rec && pl.virt_tup && sa) {
                uint16_t raw_a = comp.mp.ld_i64(comp.v_args, int32_t(i * 8), comp.cur_line);
                const Py_ssize_t tk = Py_SIZE(sa);
                comp.emit_guard_type(raw_a, &PyTuple_Type, lbl_entry_bail, "PyTuple_Type");
                comp.mp.br_cmp_imm(CondCode::Ne,
                    comp.mp.ld_i64(raw_a, abi::PYVAR_SIZE_OFF, comp.cur_line),
                    int32_t(tk), lbl_entry_bail, comp.cur_line);
                BVal vt; vt.kind = BKind::VirtTuple; vt.agg_n = uint8_t(tk);
                for (Py_ssize_t ti = 0; ti < tk; ++ti) {
                    const size_t tidx = size_t(ti);
                    PyObject* tel = PyTuple_GET_ITEM(sa, ti);
                    uint16_t tev = comp.mp.ld_i64(
                        raw_a, int32_t(abi::PYTUPLE_ITEM_OFF + ti * 8), comp.cur_line);
                    if (sample_fits_i64(tel)) {
                        vt.agg_v[tidx] = emit_unbox_i64(
                            comp.mp, tev, comp.ok_slot, lbl_entry_bail, comp.cur_line);
                        vt.agg_vt[tidx] = ValType::Int64;
                    } else if (PyFloat_CheckExact(tel)) {
                        vt.agg_v[tidx] = emit_unbox_f64(
                            comp.mp, tev, comp.ok_slot, lbl_entry_bail, comp.cur_line, false);
                        vt.agg_vt[tidx] = ValType::Float64;
                    } else if (PyList_CheckExact(tel)) {
                        comp.emit_guard_type(tev, &PyList_Type, lbl_entry_bail, "PyList_Type");
                        vt.agg_v[tidx] = tev; vt.agg_vt[tidx] = ValType::PyObj;
                        vt.agg_tp[tidx] = &PyList_Type; vt.agg_evt[tidx] = sample_list_elem_vt(tel);
                    } else {
                        vt.agg_v[tidx] = tev; vt.agg_vt[tidx] = ValType::PyObj;
                    }
                }
                init_args[idx] = vt;
                comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                continue;
            }
            const bool bd_f29 = use_unboxed_rec ? rec_has_side_effects : pl.guard_f29;
            uint16_t pv = use_unboxed_rec
                ? uint16_t(i)
                : emit_planned_param(comp, comp.mp, comp.ok_slot,
                                     comp.mp.ld_i64(comp.v_args, int32_t(i * 8), comp.cur_line),
                                     lbl_entry_bail, comp.cur_line, pl, bd_f29);
            if (pl.hk == HomeKind::Float64) {
                init_args[idx] = BVal::make_f64(pv);
                unit->param_types[idx] = ValType::Float64;
                comp.emit_ssa_rec(SsaOp::ParamFloat64, ValType::Float64);
            } else if (pl.hk == HomeKind::Int64) {
                init_args[idx] = BVal::make_i64(
                    pv, false, 0, bd_f29 ? I64Bound::Fits29 : I64Bound::Unknown);
                unit->param_types[idx] = ValType::Int64;
                comp.emit_ssa_rec(SsaOp::ParamInt64, ValType::Int64);
            } else if (pl.hk == HomeKind::Bool) {
                init_args[idx] = BVal::make_bool(pv);
                unit->param_types[idx] = ValType::Bool;
                comp.emit_ssa_rec(SsaOp::ParamBool, ValType::Bool);
            } else {
                const bool not_seq = (pl.tp != &PyList_Type && pl.tp != rt::get_array_type());
                init_args[idx] = BVal::make_obj(
                    pv, nullptr, pl.tp, pl.evt, (pl.tp != &PyList_Type) ? sa : nullptr,
                    use_unboxed_rec || not_seq);
                if (pl.tp == &PyList_Type && sa) {
                    comp.classify_list_elems(sa, mut_params[idx] != 0, init_args[idx].elem_vt,
                                             init_args[idx].elem_tp, init_args[idx].elem_poly_id);
                } else if (!pl.tp && profile_view && idx < 16u &&
                           profile_view->param_tp_counts[idx] >= 2u) {
                    init_args[idx].poly_id = comp.intern_poly_tps(
                        {profile_view->param_tps[idx].data(), profile_view->param_tp_counts[idx]});
                }
                comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
            }
        }

        if (attempt_arena.oom()) { unit->error = "ARENA_OOM"; return unit; }

        int self_idx = -1;
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            const BVal& ia = init_args[size_t(i)];
            if (ia.kind == BKind::PyObj && ia.exact_tp && ia.sample_inst &&
                !root_cfg.is_def(int(i)) && (ia.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
                ia.exact_tp->tp_getattro == PyObject_GenericGetAttr &&
                PyUnstable_Type_AssignVersionTag(ia.exact_tp) != 0 &&
                ia.exact_tp->tp_version_tag != 0) {
#if defined(Py_GIL_DISABLED)
                if (ia.exact_tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) continue;
#endif
                self_idx = int(i);
                break;
            }
        }
        uint16_t v_self_raw = (self_idx >= 0) ? init_args[size_t(self_idx)].vreg : kInvalidVReg;
        if (allow_type_hints && !has_external_call && !has_del_attr && !box_joins &&
            self_idx >= 0) {
            comp.v_root_self = v_self_raw;
            PyTypeObject* stp = init_args[size_t(self_idx)].exact_tp;
            PyObject* sinst = init_args[size_t(self_idx)].sample_inst;
            bool may_alias = false;
            for (Py_ssize_t j = 0; j < nargs; ++j) {
                if (int(j) == self_idx) continue;
                PyTypeObject* jtp = init_args[size_t(j)].exact_tp
                    ? init_args[size_t(j)].exact_tp
                    : (sample_args && sample_args[j] ? Py_TYPE(sample_args[j]) : nullptr);
                if (!jtp || PyType_IsSubtype(jtp, stp) || PyType_IsSubtype(stp, jtp)) {
                    may_alias = true;
                    break;
                }
            }
            uint16_t otp = use_unboxed_rec
                ? comp.emit_guard_tp_ver(v_self_raw, stp->tp_version_tag, lbl_entry_bail)
                : comp.mp.ld_i64(v_self_raw, abi::PYOBJECT_TYPE_OFF, comp.cur_line);
            if (stp->tp_flags & Py_TPFLAGS_INLINE_VALUES)
                comp.emit_inline_values_guard(v_self_raw, otp, stp, lbl_entry_bail);

            for (int32_t nidx : attr_nidxs) if (![&]() {
                PyObject* nm_o = PyTuple_GET_ITEM(code_obj->co_names, nidx);
                const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                if (nm_sv.empty()) return true;
                AttrLayout lay = resolve_attr_offset(stp, nm_o);
                PyObject* fv = peek_live_attr_value(sinst, lay);
                if (!lay.found || !fv) return true;

                if (!mut_attrs.contains(nm_sv)) {
                    const bool hoist_list =
                        unit->has_loop && PyList_CheckExact(fv) && Py_SIZE(fv) > 0;
                    const bool fit_i = sample_fits_i64(fv);
                    if (!PyBool_Check(fv) && !PyFloat_CheckExact(fv) &&
                        !fit_i && !hoist_list) return true;
                    uint16_t sv = comp.mp.ld_i64(v_self_raw, lay.offset, comp.cur_line);
                    comp.mp.emit({.op = MachOp::BranchZero, .lhs = sv,
                                  .target_label = lbl_entry_bail, .py_line = comp.cur_line});
                    if (PyBool_Check(fv)) {
                        (void)comp.hoisted_self_attrs.insert(
                            nm_sv, BVal::make_bool(comp.emit_unbox_bool(sv, lbl_entry_bail)));
                    } else if (PyFloat_CheckExact(fv)) {
                        uint16_t uv = emit_unbox_f64(
                            comp.mp, sv, comp.ok_slot, lbl_entry_bail, comp.cur_line, true);
                        (void)comp.hoisted_self_attrs.insert(nm_sv, BVal::make_f64(uv));
                    } else if (fit_i) {
                        uint16_t uv = emit_unbox_i64(
                            comp.mp, sv, comp.ok_slot, lbl_entry_bail, comp.cur_line);
                        (void)comp.hoisted_self_attrs.insert(nm_sv, BVal::make_i64(uv));
                    } else {
                        comp.emit_guard_type(sv, &PyList_Type, lbl_entry_bail, "PyList_Type");
                        BVal hl = BVal::make_obj(sv, nullptr, &PyList_Type,
                                                 ValType::Unknown, nullptr, true);
                        comp.classify_list_elems(fv, true, hl.elem_vt, hl.elem_tp, hl.elem_poly_id);
                        (void)comp.hoisted_self_attrs.insert(nm_sv, hl);
                    }
                } else if (!has_self_rec && en_self_promote && !may_alias) {
                    const bool is_b = PyBool_Check(fv) &&
                                      infer_class_attr_hint(stp, nm_o).vt == ValType::Bool;
                    if (!PyFloat_CheckExact(fv) && !sample_fits_i64(fv) && !is_b) return true;
                    ValType fvt = PyFloat_CheckExact(fv) ? ValType::Float64
                                : is_b                   ? ValType::Bool : ValType::Int64;
                    if (!comp.promote_scalar_self_field(
                            v_self_raw, nm_o, nm_sv, lay.offset, fvt, lbl_entry_bail)) return false;
                }
                return true;
            }()) break;
        }

        if (attempt_arena.oom()) { unit->error = "ARENA_OOM"; return unit; }

        bool no_obs_mut =
            unit->has_loop && !has_self_rec && code_obj->co_nfreevars == 0 && mut_attrs.empty();
        bool has_list_f64_param = false, all_immut_or_list_f64 = no_obs_mut;
        if (no_obs_mut) {
            for (Py_ssize_t i = 0; i < nargs; ++i) {
                const BVal& ia = init_args[size_t(i)];
                const bool immut_param = (ia.kind == BKind::Scalar) ||
                    (ia.kind == BKind::PyObj &&
                     (ia.exact_tp == &PyUnicode_Type || ia.exact_tp == &PyBytes_Type ||
                      ia.known_const == Py_None));
                const bool list_f64_param =
                    (ia.kind == BKind::PyObj && ia.exact_tp == &PyList_Type &&
                     ia.elem_vt == ValType::Float64 && !((root_cfg.all_defs >> i) & 1ULL));
                if (!immut_param) no_obs_mut = false;
                if (list_f64_param) has_list_f64_param = true;
                else if (!immut_param) all_immut_or_list_f64 = false;
            }
        }
        if (no_obs_mut) no_obs_mut = is_provably_local_pure(func_obj, code_obj, comp, false);
#if !defined(Py_GIL_DISABLED)
        if (!no_obs_mut && en_proven_list_f64 && all_immut_or_list_f64 && has_list_f64_param &&
            is_provably_local_pure(func_obj, code_obj, comp, true)) {
            for (Py_ssize_t i = 0; i < nargs; ++i) {
                BVal& ia = init_args[size_t(i)];
                if (ia.kind == BKind::PyObj && ia.exact_tp == &PyList_Type &&
                    ia.elem_vt == ValType::Float64) {
                    uint16_t ok_l = comp.call_rt(
                        &v16_rt_list_all_exact_f64, "v16_rt_list_all_exact_f64", {ia.vreg});
                    comp.mp.emit({.op = MachOp::BranchZero, .lhs = ok_l,
                                  .target_label = lbl_entry_bail, .py_line = comp.cur_line});
                    ia.proven_list_f64 = true;
                }
            }
            comp.has_proven_all_f64_lists = true;
        }
#else
        (void)en_proven_list_f64; (void)has_list_f64_param; (void)all_immut_or_list_f64;
#endif
        comp.lbl_prologue_hook = comp.mp.new_label();
        comp.mp.mark(comp.lbl_prologue_hook, comp.cur_line);
        comp.no_observable_mutations = no_obs_mut;

        auto take_retry = [&]() noexcept -> bool {
            return comp.retry_with_se_loop_hdr ||
                (comp.retry_without_proven_list_f64 && en_proven_list_f64 &&
                 !(en_proven_list_f64 = false)) ||
                (comp.retry_without_sroa && en_sroa && !(en_sroa = false)) ||
                (comp.retry_without_self_promote && en_self_promote &&
                 !(en_self_promote = false)) ||
                (comp.retry_with_boxed_joins &&
                 (!box_joins
                      ? (box_joins = true)
                      : (use_unboxed_rec && !drop_unboxed_rec && (drop_unboxed_rec = true))));
        };

        LocalMask root_home_mask = root_join_live;
        if (unit->has_loop && (!box_joins || use_unboxed_rec))
            for (Py_ssize_t i = 0; i < nargs; ++i)
            if (init_args[size_t(i)].kind != BKind::VirtTuple && !root_cfg.is_def(int(i)) &&
                !must_pyslot_mask.test(int(i)))
                root_home_mask.set(int(i));
        if (!compile_root_frame(comp, func_obj, code_obj, init_args.span(), root_home_mask,
                                must_pyslot_mask, mut_attrs, root_cfg,
                                self_idx >= 0 ? self_idx : 0)) {
            if (take_retry()) continue;
            unit->error = attempt_arena.oom() ? "ARENA_OOM" : "UNSUPPORTED_BYTECODE";
            return unit;
        }
        if (has_self_rec && !rec_has_side_effects && comp.seen_side_effect && !force_rec_se) {
            force_rec_se = true;
            continue;
        }
        if (take_retry()) continue;

        const bool need_py_frame = comp.num_pyslots > 0;
        if (need_py_frame) {
            const uint32_t fln = uint32_t(code_obj->co_firstlineno);
            ArenaVec<MachInst> pro(attempt_arena);
            uint16_t z = comp.mp.new_vreg(false), sa = comp.mp.new_vreg(false);
            if (!pro.push_back(MachInst{.op = MachOp::MovImm64, .dst = z,
                                        .imm64 = 0, .py_line = fln}) ||
                !pro.push_back(comp.mp.make_slot_addr_inst(sa, comp.pyslot_arr, 0, fln))) {
                unit->error = "ARENA_OOM";
                return unit;
            }
            for (int s = 0; s < comp.num_pyslots; ++s) {
                if (!pro.push_back(MachInst{.op = MachOp::StoreI64, .lhs = sa, .rhs = z,
                                            .imm32 = s * 8, .py_line = fln})) {
                    unit->error = "ARENA_OOM";
                    return unit;
                }
            }
            comp.mp.insert_before_label(comp.lbl_prologue_hook, pro.span());
        }

        auto emit_cleanup = [&](bool cold) {
            if (comp.num_pyslots <= 0) return;
            uint16_t sa = comp.mp.slot_addr(comp.pyslot_arr, 0, comp.cur_line);
            if (!cold && comp.num_pyslots <= 8) {
                for (int s = 0; s < comp.num_pyslots; ++s)
                    comp.emit_inline_decref_nullable(comp.mp.ld_i64(sa, s * 8, comp.cur_line));
            } else {
                uint16_t n_v = comp.mp.imm_i64(comp.num_pyslots, comp.cur_line);
                (void)comp.call_rt(&v16_rt_clear_pyslots, "v16_rt_clear_pyslots", {sa, n_v}, cold);
            }
        };

        auto emit_commits = [&](bool cold) {
            for (const auto& pf : comp.promoted_self_fields) {
                if (pf.mutated) comp.emit_slot_commit_scalar(v_self_raw, pf, cold);
            }
        };

        auto emit_ret_zero = [&]() {
            comp.mp.emit({.op = MachOp::RetI64, .lhs = comp.mp.imm_i64(0, comp.cur_line),
                          .py_line = comp.cur_line});
        };
        auto emit_bail_epilogue = [&](uint16_t lbl, BailoutReason r, bool clean_frame) {
            comp.mp.mark(lbl, comp.cur_line);
            if (clean_frame) emit_cleanup(true);
            int64_t code = (r == BailoutReason::None)
                ? 0 : ((int64_t(code_obj->co_firstlineno) << 8) | int64_t(r));
            comp.mp.st_i64(comp.v_bail, 0, comp.mp.imm_i64(code, comp.cur_line), comp.cur_line);
            emit_ret_zero();
        };

        comp.mp.mark(comp.lbl_func_ret, comp.cur_line);
        emit_commits(false);
        emit_cleanup(false);
        comp.mp.emit({.op = MachOp::RetI64, .lhs = comp.v_ret_obj, .py_line = comp.cur_line});

        comp.mp.mark(comp.lbl_raise_div0, comp.cur_line);
        (void)comp.call_rt(&v16_rt_raise_div0, "v16_rt_raise_div0", {}, true);
        comp.mp.jmp(comp.lbl_callee_exc, comp.cur_line);

        comp.mp.mark(comp.lbl_raise_overflow, comp.cur_line);
        (void)comp.call_rt(&v16_rt_raise_overflow, "v16_rt_raise_overflow", {}, true);
        comp.mp.jmp(comp.lbl_callee_exc, comp.cur_line);

        emit_bail_epilogue(lbl_entry_bail, BailoutReason::TypeGuardMismatch, false);
        emit_bail_epilogue(comp.lbl_bail_type, BailoutReason::TypeGuardMismatch, need_py_frame);
        emit_bail_epilogue(comp.lbl_bail_ovf, BailoutReason::Int64Overflow, need_py_frame);

        comp.mp.mark(comp.lbl_prop_bail, comp.cur_line);
        emit_commits(true);
        if (need_py_frame) emit_cleanup(true);
        emit_ret_zero();

        comp.mp.mark(comp.lbl_callee_exc, comp.cur_line);
        {
            uint16_t saved_exc = comp.call_rt(&v16_rt_exc_save, "v16_rt_exc_save", {}, true);
            emit_commits(true);
            (void)comp.call_rt(&v16_rt_exc_restore, "v16_rt_exc_restore", {saved_exc}, true);
        }
        if (need_py_frame) emit_cleanup(true);
        comp.mp.st_i64(comp.v_bail, 0, comp.mp.imm_i64(0, comp.cur_line), comp.cur_line);
        emit_ret_zero();

        if (use_unboxed_rec) {
            comp.mp.mark(lbl_rec_err, comp.cur_line);
            (void)comp.call_rt(&v16_rt_raise_rec_error, "v16_rt_raise_rec_error", {}, true);
            comp.mp.st_i64(comp.v_bail, 0, comp.mp.imm_i64(0, comp.cur_line), comp.cur_line);
            emit_ret_zero();
        }

        if (require_profitable && !is_profitable_native_unit(*unit)) {
            unit->error = "UNPROFITABLE_GENERIC_IR";
            return unit;
        }
        if (attempt_arena.oom()) { unit->error = "ARENA_OOM"; return unit; }
        InspectArtifact inspect_art;
        InspectArtifact* inspect_ptr = inspect_mode ? &inspect_art : nullptr;
        CompiledArtifact main_art = compile_mach_program(comp.mp, target_arch, inspect_ptr);
        if (!main_art.ok() || attempt_arena.oom()) {
            unit->compile_ok = false;
            unit->error = main_art.error ? main_art.error : "ARENA_OOM";
            return unit;
        }
        unit->compile_ok = true;
        unit->native_code_bytes = main_art.code_size();
        if (inspect_mode && unit->inspect_data) {
            unit->copy_inspect_const_pool(comp.mp);
            unit->inspect_data->reg_alloc = std::move(inspect_art.reg_alloc);
            unit->inspect_data->disasm = std::move(inspect_art.disasm);
        }
        if (materialize_exec && target_arch == host_arch()) {
            if (use_unboxed_rec) {
                const int64_t eb_code = (int64_t(code_obj->co_firstlineno) << 8) |
                                        int64_t(BailoutReason::TypeGuardMismatch);
                MachProgram wmp(attempt_arena);
                wmp.num_params = 4;
                uint16_t w_args = wmp.new_vreg(false);
                (void)wmp.new_vreg(false);
                (void)wmp.new_vreg(false);
                uint16_t w_bail = wmp.new_vreg(false), w_ebail = wmp.new_label();
                FrameSlot w_ok = wmp.alloc_slot(8);
                uint32_t wl = uint32_t(code_obj->co_firstlineno);
                std::array<uint16_t, 6> wca{};
                wca.fill(kInvalidVReg);
                for (Py_ssize_t i = 0; i < nargs; ++i) {
                    wca[size_t(i)] = emit_planned_param(
                        comp, wmp, w_ok, wmp.ld_i64(w_args, int32_t(i * 8), wl),
                        w_ebail, wl, plans[size_t(i)], rec_has_side_effects);
                }
                wca[size_t(nargs)] = wmp.imm_i64(900, wl);
                wca[size_t(nargs + 1)] = w_bail;
                uint16_t w_ret = wmp.new_vreg(false);
                wmp.emit_call_bundle(1, RetKind::I64, w_ret,
                    std::span<const uint16_t>{wca.data(), static_cast<size_t>(nargs + 2)}, wl);
                wmp.emit({.op = MachOp::RetI64, .lhs = w_ret, .py_line = wl});
                wmp.mark(w_ebail, wl);
                wmp.st_i64(w_bail, 0, wmp.imm_i64(eb_code, wl), wl);
                wmp.emit({.op = MachOp::RetI64, .lhs = wmp.imm_i64(0, wl), .py_line = wl});
                CompiledArtifact outer_art = compile_mach_program(wmp, target_arch, nullptr);
                if (!outer_art.ok() || attempt_arena.oom() ||
                    !materialize_unit_bundle(attempt_arena, *unit, outer_art, &main_art,
                                             nullptr, inspect_ptr)) {
                    unit->compile_ok = false;
                    unit->error = attempt_arena.oom()
                        ? "ARENA_OOM"
                        : (outer_art.error ? outer_art.error : "MATERIALIZE_FAILED");
                }
            } else if (!materialize_unit_bundle(
                           attempt_arena, *unit, main_art, nullptr, inspect_ptr, nullptr)) {
                unit->compile_ok = false;
                unit->error = attempt_arena.oom() ? "ARENA_OOM" : "MATERIALIZE_FAILED";
            }
        }
        return unit;
    }
    return unit;
}

bool is_profitable_native_unit(const CompiledPyUnit& u) noexcept {
    if (u.has_inner_exec) return true;
    for (const auto& intr : u.intrinsics) if (intr.kind != "inline_py_func") return true;
    if (u.has_loop) {
        const uint32_t floor_ops = u.used_type_hints ? (u.generic_fallback_ops / 2u)
                                                     : u.generic_fallback_ops;
        return u.fast_ops > 0 && u.fast_ops >= floor_ops;
    }
    if (u.generic_fallback_ops == 0) return u.fast_ops > 0;
    return u.fast_ops >= u.generic_fallback_ops * 2 && u.fast_ops >= 3;
}

bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept {
    (void)explicit_jit;
    out_has_loop = false;
    if (!co || detail::code_uses_frame_reflection(co)) return false;
    bool work = false;
    const bool ok = rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            out_has_loop = work = true;
        } else if (b == BINARY_OP || b == BINARY_SLICE || b == STORE_SLICE || b == COMPARE_OP ||
                   b == CONTAINS_OP || b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT ||
                   b == CALL || b == CALL_KW || b == MAKE_FUNCTION || b == LOAD_ATTR ||
                   b == STORE_ATTR || b == DELETE_ATTR || b == LOAD_SUPER_ATTR ||
                   b == STORE_SUBSCR || b == DELETE_SUBSCR) {
            work = true;
        } else if (b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                   b == IMPORT_NAME || b == STORE_DEREF || b == DELETE_DEREF) {
            return false;
        }
        return true;
    });
    return ok && work;
}

bool verify_cpython_ic_contract(std::string& out_detail) noexcept {
    return rt::verify_cpython_ic_contract(out_detail);
}

} // namespace v16
