// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <algorithm>
#include <array>

#include "swar_object.hpp"

namespace v16::detail {

namespace {

constexpr size_t MAX_POLY_INLINE_GROUPS = 6u;
constexpr Py_ssize_t POLY_SINGLE_BC_CAP = 140;
constexpr Py_ssize_t POLY_TOTAL_BC_CAP = 360;

struct MethTargetGroup {
    PyFunctionObject* fn = nullptr;
    PyCodeObject* co = nullptr;
    std::array<PyTypeObject*, MAX_POLY_INLINE_GROUPS> tps{};
    std::array<uint32_t, MAX_POLY_INLINE_GROUPS> vers{};
    uint8_t num_tps = 0;
};

ValType callee_param_vt(PyFunctionObject* fn, PyCodeObject* co, int p) noexcept {
    const ParamHints ph = extract_param_hints(fn, co, 1ULL << p);
    if (size_t(p) < ph.count && ph[size_t(p)].kind != HintKind::None) {
        const HintKind hk = ph[size_t(p)].kind;
        return (hk == HintKind::Int64)   ? ValType::Int64
             : (hk == HintKind::Float64) ? ValType::Float64
             : (hk == HintKind::Bool)    ? ValType::Bool : ValType::Unknown;
    }
    ValType out = ValType::Unknown;
    int s0 = -1, s1 = -1;
    rt::for_each_bytecode<true>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op, r = ins.raw_op;
        if (b == STORE_FAST && ins.arg == p) return false;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW) { s0 = s1; s1 = ins.arg; return true; }
        if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            s0 = (ins.arg >> 4) & 15; s1 = ins.arg & 15; return true;
        }
        if (s0 == p || s1 == p) {
            const int op = (b == BINARY_OP && ins.arg >= 13 && ins.arg <= 25)
                ? (ins.arg - 13) : ins.arg;
            if (r == BINARY_OP_ADD_INT || r == BINARY_OP_SUBTRACT_INT ||
                r == BINARY_OP_MULTIPLY_INT || r == COMPARE_OP_INT ||
                (b == BINARY_OP && op >= 0 && op < 16 && ((1u << op) & 0x128Au))) {
                out = ValType::Int64; return false;
            }
            if (r == BINARY_OP_ADD_FLOAT || r == BINARY_OP_SUBTRACT_FLOAT ||
                r == BINARY_OP_MULTIPLY_FLOAT || r == COMPARE_OP_FLOAT) {
                out = ValType::Float64; return false;
            }
        }
        s0 = (b == LOAD_SMALL_INT || b == LOAD_CONST) ? s1 : -1;
        s1 = -1;
        return true;
    });
    return out;
}

int collect_meth_groups(MixedSsaCompiler& c, const BVal& fn_val, const BVal& self_val,
                        PyObject* mname, int depth,
                        std::array<MethTargetGroup, MAX_POLY_INLINE_GROUPS>& groups) {
    std::array<PyTypeObject*, MAX_POLY_INLINE_GROUPS> raw_tps{};
    size_t n_raw = 0;
    auto push_tp = [&](PyTypeObject* tp) {
        if (!tp || n_raw >= raw_tps.size()) return;
        for (size_t i = 0; i < n_raw; ++i) if (raw_tps[i] == tp) return;
        raw_tps[n_raw++] = tp;
    };
    if (self_val.exact_tp) {
        push_tp(self_val.exact_tp);
    } else {
        if (self_val.poly_id != 0u && size_t(self_val.poly_id - 1u) < c.poly_tp_sets.size()) {
            const auto& pg = c.poly_tp_sets[size_t(self_val.poly_id - 1u)];
            for (uint8_t k = 0; k < pg.count; ++k) push_tp(pg.tps[k]);
        }
        if (fn_val.meth_fn && fn_val.meth_tp_ver != 0) {
            PyObject* glb = c.root_fn ? c.root_fn->func_globals : nullptr;
            PyTypeObject* ic_tp = find_type_by_ver(fn_val.meth_fn->func_globals,
                                                   fn_val.meth_tp_ver);
            push_tp(ic_tp ? ic_tp : (glb ? find_type_by_ver(glb, fn_val.meth_tp_ver) : nullptr));
        }
    }

    int ng = 0;
    Py_ssize_t total_bc = 0;
    for (size_t i = 0; i < n_raw; ++i) {
        PyTypeObject* tp = raw_tps[i];
        if (!(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) ||
            (tp->tp_getattro != PyObject_GenericGetAttr && !swar::has_swar_getattro(tp)) ||
            PyUnstable_Type_AssignVersionTag(tp) == 0 || tp->tp_version_tag == 0u ||
            !WatcherGraph::instance().watch_before_read_type(tp)) continue;
        PyObject* mo = _PyType_Lookup(tp, mname);
        if (!mo || !PyFunction_Check(mo)) continue;
        auto* fn = reinterpret_cast<PyFunctionObject*>(mo);
        auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
        if (!c.can_inline_callee(fn, co, depth + 1)) continue;
        bool merged = false;
        for (int g = 0; g < ng; ++g) {
            if (groups[size_t(g)].fn != fn) continue;
            if (groups[size_t(g)].num_tps < MAX_POLY_INLINE_GROUPS) {
                uint8_t idx = groups[size_t(g)].num_tps++;
                groups[size_t(g)].tps[idx] = tp;
                groups[size_t(g)].vers[idx] = tp->tp_version_tag;
            }
            merged = true; break;
        }
        if (merged) continue;
        const Py_ssize_t bsz = Py_SIZE(co);
        if (ng == 0) {
            groups[size_t(ng++)] = {fn, co, {tp}, {tp->tp_version_tag}, 1u};
            total_bc = bsz;
        } else if (size_t(ng) < MAX_POLY_INLINE_GROUPS && depth <= 1 &&
                   Py_SIZE(groups[0].co) <= POLY_SINGLE_BC_CAP && bsz <= POLY_SINGLE_BC_CAP &&
                   (total_bc + bsz) <= POLY_TOTAL_BC_CAP) {
            groups[size_t(ng++)] = {fn, co, {tp}, {tp->tp_version_tag}, 1u};
            total_bc += bsz;
        }
    }
    if (ng == 0 && !self_val.exact_tp && fn_val.meth_fn && fn_val.meth_tp_ver != 0) {
        auto* mco = reinterpret_cast<PyCodeObject*>(fn_val.meth_fn->func_code);
        if (c.can_inline_callee(fn_val.meth_fn, mco, depth + 1))
            groups[size_t(ng++)] = {fn_val.meth_fn, mco, {nullptr}, {fn_val.meth_tp_ver}, 1u};
    }
    return ng;
}

bool run_ckpt_callee(MixedSsaCompiler& c, PyFunctionObject* fn, PyCodeObject* co,
                     const BVal* self_p, std::span<const BVal> args, int depth,
                     BVal& out_ret, bool restore_rs = true) {
    auto ck = c.save_ckpt();
    const bool prev_rs = c.retry_without_sroa;
    if (c.run_inlined_callee(fn, co, self_p, args, depth, out_ret) && !c.retry_without_sroa)
        return true;
    if (restore_rs) c.retry_without_sroa = prev_rs;
    c.restore_ckpt(ck);
    return false;
}

} // namespace

void MixedSsaCompiler::record_inlined_func(PyFunctionObject* inl_fn, const char* intr_kind,
                                           const char* intr_detail, PyTypeObject* keep_tp) {
    if (keep_tp && (keep_tp->tp_flags & Py_TPFLAGS_HEAPTYPE))
        (void)WatcherGraph::instance().watch_before_read_type(keep_tp);
    if (!inl_fn) return;
    (void)WatcherGraph::instance().watch_before_read_func(inl_fn);
    keep_py_ref(reinterpret_cast<PyObject*>(inl_fn));
    record_watched_func(inl_fn);
    for (PyObject* d : {inl_fn->func_globals, inl_fn->func_builtins}) {
        if (d && PyDict_CheckExact(d) && d != root_fn->func_globals && d != root_fn->func_builtins)
            unit.watched_dicts.push_back(d);
    }
    if (intr_kind) {
        const char* det = intr_detail ? intr_detail
            : PyUnicode_AsUTF8(reinterpret_cast<PyCodeObject*>(inl_fn->func_code)->co_qualname);
        unit.intrinsics.push_back({cur_line, intr_kind, det ? det : "fn"});
    }
}

bool MixedSsaCompiler::can_inline_callee(PyFunctionObject* fn, PyCodeObject* co,
                                         int depth) const noexcept {
    if (!fn || !co || depth >= 4 || fn == root_fn ||
        (depth >= 2 && unit.has_loop && mp.insts.size() > 750) ||
        !fn->func_globals || !PyDict_CheckExact(fn->func_globals) ||
        (fn->func_builtins && !PyDict_CheckExact(fn->func_builtins)) ||
        !WatcherGraph::instance().watch_before_read_func(fn) || co->co_kwonlyargcount != 0 ||
        co->co_nfreevars > 0 || co->co_ncellvars > 0 ||
        (co->co_flags &
         (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) ||
        Py_SIZE(co) > 450 || code_uses_frame_reflection(co)) return false;
    return rt::for_each_bytecode<false>(co, [fn, co, depth](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (depth >= 3 && b == LOAD_GLOBAL && co->co_names &&
            (ins.arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
            PyObject* gv = PyDict_GetItemWithError(
                fn->func_globals, PyTuple_GET_ITEM(co->co_names, ins.arg >> 1));
            if (!gv) PyErr_Clear();
            if (gv == reinterpret_cast<PyObject*>(fn)) return false;
        }
        return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                 b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE ||
                 b == SEND || b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR ||
                 b == DELETE_FAST || b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
    });
}

bool MixedSsaCompiler::resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co,
                                           ArenaVec<BVal>& args) {
    if (arena.oom() || !WatcherGraph::instance().watch_before_read_func(fn)) return false;
    record_watched_func(fn);
    const int exp = co->co_argcount;
    if (int(args.size()) == exp) return true;
    if (int(args.size()) > exp || !fn->func_defaults || !PyTuple_Check(fn->func_defaults))
        return false;
    int min_a = exp - int(PyTuple_GET_SIZE(fn->func_defaults));
    if (int(args.size()) < min_a) return false;
    for (int i = int(args.size()); i < exp; ++i) {
        if (!args.push_back(load_const_val(PyTuple_GET_ITEM(fn->func_defaults, i - min_a))))
            return false;
    }
    return !arena.oom();
}

bool MixedSsaCompiler::run_inlined_callee(PyFunctionObject* fn, PyCodeObject* co,
                                          const BVal* prefix_self, std::span<const BVal> args,
                                          int depth, BVal& out_ret) {
    const auto* cur_mut = active_mut_attrs;
    if (!cur_mut || arena.oom()) return false;
    ArenaVec<BVal> iargs(arena);
    if (!iargs.reserve(args.size() + (prefix_self ? 1u : 0u))) return false;
    if (prefix_self && !iargs.push_back(*prefix_self)) return false;
    for (const auto& a : args) if (!iargs.push_back(a)) return false;
    const bool ok = resolve_inline_args(fn, co, iargs) &&
                    compile_frame(fn, co, iargs.span(), {}, *cur_mut, depth, out_ret) &&
                    !arena.oom();
    active_mut_attrs = cur_mut;
    return ok;
}

bool MixedSsaCompiler::try_inline_dunder(PyTypeObject* dtp, const char* dnm,
                                         std::initializer_list<BVal> args, int depth,
                                         BVal& out_ret, bool preserve_rs, bool bump) {
    if (!active_mut_attrs || !dtp || !(dtp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return false;
    PyObject* dm = _PyType_Lookup(dtp, PyUnicode_InternFromString(dnm));
    auto* dfn = (dm && PyFunction_Check(dm)) ? reinterpret_cast<PyFunctionObject*>(dm) : nullptr;
    auto* dco = dfn ? reinterpret_cast<PyCodeObject*>(dfn->func_code) : nullptr;
    if (!dfn || !can_inline_callee(dfn, dco, depth + 1) ||
        !run_ckpt_callee(*this, dfn, dco, nullptr, {args.begin(), args.size()}, depth + 1, out_ret,
                         preserve_rs)) return false;
    record_inlined_func(dfn, "inline_py_func", dnm, dtp);
    if (bump) ++unit.fast_ops;
    return true;
}

bool MixedSsaCompiler::try_inline_method_call(const BVal& fn_val, const BVal& self_val,
    std::span<const BVal> pos_args, int depth, bool discard, int dest_ps, BVal& out_res) {
    PyObject* mname = fn_val.known_const;
    if (!mname) return false;
    Checkpoint ck_all = save_ckpt();
    std::array<MethTargetGroup, MAX_POLY_INLINE_GROUPS> groups{};
    const int ng = collect_meth_groups(*this, fn_val, self_val, mname, depth, groups);
    if (ng == 0) { restore_ckpt(ck_all); return false; }

    const bool prev_forbid = forbid_new_bails, prev_emit = emitted_forbidden_bail;
    const bool prev_rs = retry_without_sroa, prev_rsp = retry_without_self_promote;
    const bool prev_se = seen_side_effect;
    const uint16_t saved_bt = lbl_bail_type, saved_bo = lbl_bail_ovf;
    bool bail_local = true;
    for (const auto& opf : promoted_self_fields) if (opf.mutated) { bail_local = false; break; }
    uint16_t self_o = box_val(self_val);
    uint16_t otp = mp.ld_i64(self_o, abi::PYOBJECT_TYPE_OFF, cur_line);
    uint16_t slow_m = mp.new_label(), done_m = mp.new_label();
    PyTypeObject* seed_tp = (ng == 1 && groups[0].num_tps == 1u) ? groups[0].tps[0] : nullptr;
    MethPicSite* mpic = alloc_meth_pic(mname, seed_tp, seed_tp ? groups[0].fn : nullptr,
                                       seed_tp ? groups[0].vers[0] : 0u);

    auto inline_group = [&](const MethTargetGroup& g, uint16_t next_lbl, BVal& out_ret) -> bool {
        emitted_forbidden_bail = retry_without_self_promote = false;
        forbid_new_bails = !bail_local;
        seen_side_effect = bail_local ? false : prev_se;
        if (bail_local) lbl_bail_type = lbl_bail_ovf = slow_m;
        auto chk_ver = [&](uint32_t exp_v, PyTypeObject* gtp) {
            uint16_t ver = mp.new_vreg(false);
            mp.emit({.op = MachOp::LoadU32, .dst = ver, .lhs = otp, .imm32 = rt::kTpVersionOff,
                     .py_line = cur_line});
            mp.br_cmp_imm(CondCode::Ne, ver, int32_t(exp_v), slow_m, cur_line);
            emit_method_unshadowed_guard(self_o, otp, gtp, mname, slow_m);
        };
        if (g.num_tps == 1u && !g.tps[0]) {
            chk_ver(g.vers[0], nullptr);
        } else {
            uint16_t hit_g = (g.num_tps > 1u) ? mp.new_label() : 0;
            for (uint8_t ti = 0; ti < g.num_tps; ++ti) {
                uint16_t miss_t = (ti + 1u < g.num_tps) ? mp.new_label() : next_lbl;
                if (g.tps[ti]->tp_flags & Py_TPFLAGS_HEAPTYPE)
                    (void)WatcherGraph::instance().watch_before_read_type(g.tps[ti]);
                mp.br_cmp(CondCode::Ne, otp, ld_cp_ptr(g.tps[ti], g.tps[ti]->tp_name), miss_t,
                          cur_line);
                chk_ver(g.vers[ti], g.tps[ti]);
                if (ti + 1u < g.num_tps) { mp.jmp(hit_g, cur_line); mp.mark(miss_t, cur_line); }
            }
            if (g.num_tps > 1u) mp.mark(hit_g, cur_line);
        }
        PyTypeObject* guard_cls = (g.num_tps == 1u) ? g.tps[0] : nullptr;
        auto* mfn = g.fn;
        auto* mco = g.co;
        std::array<BVal, 16> uargs{};
        for (size_t i = 0; i < pos_args.size(); ++i) {
            uargs[i] = pos_args[i];
            if (bail_local && uargs[i].kind == BKind::GuardedScalar) {
                br_nz(uargs[i].aux_v1, slow_m);
                uargs[i] = (uargs[i].vt == ValType::Float64)
                    ? BVal::make_f64(uargs[i].vreg)
                    : BVal::make_i64(uargs[i].vreg, false, 0, uargs[i].i64_bound);
                continue;
            }
            if (!bail_local || uargs[i].kind != BKind::PyObj || uargs[i].known_const ||
                int(i + 1) >= mco->co_argcount) continue;
            const ValType vt = callee_param_vt(mfn, mco, int(i + 1));
            if (vt == ValType::Unknown) continue;
            PyTypeObject* etp = (vt == ValType::Int64) ? &PyLong_Type
                : (vt == ValType::Float64) ? &PyFloat_Type : &PyBool_Type;
            if (uargs[i].exact_tp && uargs[i].exact_tp != etp) continue;
            uargs[i] = (vt == ValType::Int64)
                ? BVal::make_i64(emit_unbox_i64(mp, uargs[i].vreg, ok_slot, slow_m, cur_line))
                : (vt == ValType::Float64)
                ? BVal::make_f64(emit_unbox_f64(mp, uargs[i].vreg, ok_slot, slow_m, cur_line,
                                                false))
                : BVal::make_bool(emit_unbox_bool(uargs[i].vreg, slow_m));
        }

        uint16_t saved_root_self = v_root_self;
        auto saved_pmap = std::move(promoted_self_map);
        auto saved_pfields = std::move(promoted_self_fields);
        promoted_self_map = ArenaHashMap<std::string_view, size_t>(arena);
        promoted_self_fields = ArenaVec<PromotedSelfField>(arena);
        bool did_prom = false, has_mut_prom = false;
#if defined(Py_GIL_DISABLED)
        const bool iv_ok = guard_cls && guard_cls->tp_getattro == PyObject_GenericGetAttr &&
                           !(guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES);
#else
        const bool iv_ok = guard_cls && guard_cls->tp_getattro == PyObject_GenericGetAttr;
#endif
        if (iv_ok && (guard_cls->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
            ArenaHashSet<std::string_view> m_mut(arena), seen_m(arena);
            ArenaVec<uint8_t> m_mp(arena);
            bool m_rec = false, m_ext = false;
            if (m_mp.resize_zeroed(size_t(mco->co_argcount))) {
                scan_mutations(arena, mfn, 0, m_mut, m_mp, m_rec, guard_cls, &m_ext);
                if (!m_ext && !m_rec && !arena.oom()) {
                    if (guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES)
                        emit_inline_values_guard(self_o, otp, guard_cls, slow_m);
                    rt::for_each_bytecode<false>(mco, [&](const rt::DecodedBc& ins) {
                        if (arena.oom()) return false;
                        const bool ld = (ins.base_op == LOAD_ATTR && !(ins.arg & 1));
                        if (!ld && ins.base_op != STORE_ATTR) return true;
                        int nidx = ld ? (ins.arg >> 1) : ins.arg;
                        if (nidx >= PyTuple_GET_SIZE(mco->co_names)) return true;
                        PyObject* nm_o = PyTuple_GET_ITEM(mco->co_names, nidx);
                        std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                        if (nm_sv.empty() || seen_m.contains(nm_sv)) return true;
                        if (!seen_m.insert(nm_sv)) return false;
                        AttrLayout lay = resolve_attr_offset(guard_cls, nm_o);
                        ValType fvt = (lay.found && lay.can_store)
                            ? infer_class_attr_hint(guard_cls, nm_o).vt : ValType::Unknown;
                        if ((fvt != ValType::Int64 && fvt != ValType::Float64) ||
                            (!bail_local && fvt == ValType::Int64 && m_mut.contains(nm_sv)))
                            return true;
                        PyObject* lfv = (self_val.sample_inst &&
                                         Py_TYPE(self_val.sample_inst) == guard_cls)
                            ? peek_live_attr_value(self_val.sample_inst, lay) : nullptr;
                        if (lfv && ((fvt == ValType::Float64 && !PyFloat_CheckExact(lfv)) ||
                                    (fvt == ValType::Int64 && !is_exact_py_int(lfv)))) return true;
                        if (!promote_scalar_self_field(self_o, nm_o, nm_sv, lay.offset, fvt,
                                                       slow_m)) return false;
                        did_prom = true;
                        has_mut_prom |= m_mut.contains(nm_sv);
                        return true;
                    });
                    if (did_prom) v_root_self = self_o;
                }
            }
        }

        uint16_t saved_exc = lbl_callee_exc, saved_div0 = lbl_raise_div0;
        uint16_t saved_ovf = lbl_raise_overflow, inl_exc = 0, inl_div0 = 0, inl_ovf = 0;
        if (has_mut_prom) {
            lbl_callee_exc = inl_exc = mp.new_label();
            lbl_raise_div0 = inl_div0 = mp.new_label();
            lbl_raise_overflow = inl_ovf = mp.new_label();
        }
        PyObject* g_smp = (self_val.sample_inst && Py_TYPE(self_val.sample_inst) == guard_cls)
            ? self_val.sample_inst : nullptr;
        BVal g_self = make_borrowed_obj(self_o, guard_cls, self_val.elem_vt, g_smp), inl_ret;
        const bool inl_ok =
            run_inlined_callee(mfn, mco, &g_self, {uargs.data(), pos_args.size()}, depth + 1,
                               inl_ret) &&
            !emitted_forbidden_bail && !retry_without_sroa && !retry_without_self_promote &&
            (discard || inl_ret.kind == BKind::Scalar || inl_ret.kind == BKind::GuardedScalar ||
             inl_ret.kind == BKind::PyObj);
        lbl_callee_exc = saved_exc; lbl_raise_div0 = saved_div0; lbl_raise_overflow = saved_ovf;

        if (inl_ok && has_mut_prom) {
            bool any_mut = false;
            for (const auto& pf : promoted_self_fields) any_mut |= pf.mutated;
            auto emit_commits = [&](bool cold_exc) {
                for (const auto& pf : promoted_self_fields) {
                    if (!pf.mutated) continue;
                    if (pf.vt == ValType::Float64) {
                        emit_slot_commit_f64(self_o, pf.byte_off, pf.vreg, !cold_exc);
                    } else if (!cold_exc) {
                        (void)call_rt_nz(&v16_rt_slot_store_i64_fast, "v16_rt_slot_store_i64_fast",
                                         {self_o, mp.imm_i64(pf.byte_off, cur_line), pf.vreg});
                    } else {
                        (void)call_rt(&v16_rt_slot_store_i64_fast, "v16_rt_slot_store_i64_fast",
                                      {self_o, mp.imm_i64(pf.byte_off, cur_line), pf.vreg}, true);
                    }
                }
            };
            uint16_t after_exc = mp.new_label();
            if (any_mut) emit_commits(false);
            mp.jmp(after_exc, cur_line);
            mp.mark(inl_div0, cur_line);
            (void)call_rt(&v16_rt_raise_div0, "v16_rt_raise_div0", {}, true);
            mp.jmp(inl_exc, cur_line);
            mp.mark(inl_ovf, cur_line);
            (void)call_rt(&v16_rt_raise_overflow, "v16_rt_raise_overflow", {}, true);
            mp.mark(inl_exc, cur_line);
            if (any_mut) {
                uint16_t se_o = call_rt(&v16_rt_exc_save, "v16_rt_exc_save", {}, true);
                emit_commits(true);
                (void)call_rt(&v16_rt_exc_restore, "v16_rt_exc_restore", {se_o}, true);
            }
            mp.jmp(lbl_callee_exc, cur_line);
            mp.mark(after_exc, cur_line);
        }
        v_root_self = saved_root_self;
        promoted_self_map = std::move(saved_pmap);
        promoted_self_fields = std::move(saved_pfields);
        out_ret = inl_ret;
        return inl_ok;
    };

    std::array<BVal, MAX_POLY_INLINE_GROUPS> grp_ret{};
    std::array<uint16_t, MAX_POLY_INLINE_GROUPS> grp_join{}, next_lbls{};
    for (int gi = 0; gi < ng; ++gi)
        next_lbls[size_t(gi)] = (gi + 1 < ng) ? mp.new_label() : slow_m;
    int actual_ng = 0;
    for (int gi = 0; gi < ng; ++gi) {
        if (gi > 0) mp.mark(next_lbls[size_t(gi - 1)], cur_line);
        Checkpoint ckg = save_ckpt();
        if (inline_group(groups[size_t(gi)], next_lbls[size_t(gi)], grp_ret[size_t(gi)])) {
            grp_join[size_t(gi)] = mp.new_label();
            mp.jmp(grp_join[size_t(gi)], cur_line);
            actual_ng = gi + 1;
        } else {
            if (gi == 0 || retry_without_sroa) { actual_ng = 0; break; }
            restore_ckpt(ckg);
            mp.jmp(slow_m, cur_line);
            break;
        }
    }

    lbl_bail_type = saved_bt; lbl_bail_ovf = saved_bo;
    forbid_new_bails = prev_forbid; emitted_forbidden_bail = prev_emit;
    retry_without_self_promote = prev_rsp;
    if (actual_ng > 0) {
        bool all_b = !discard, all_i = !discard, all_f = !discard;
        for (int gi = 0; gi < actual_ng; ++gi) {
            const BVal& gr = grp_ret[size_t(gi)];
            all_b &= (gr.kind == BKind::Scalar && gr.vt == ValType::Bool);
            all_i &= ((gr.kind == BKind::Scalar && gr.vt == ValType::Int64) || gr.is_guarded_i64());
            all_f &= ((gr.kind == BKind::Scalar && gr.vt == ValType::Float64) ||
                      gr.is_guarded_f64());
        }
        uint16_t out_s = (!discard && (all_i || all_f)) ? mp.new_vreg(all_f) : kInvalidVReg;
        uint16_t out_v = discard ? kInvalidVReg : mp.new_vreg(false);
        for (int gi = 0; gi < actual_ng; ++gi) {
            mp.mark(grp_join[size_t(gi)], cur_line);
            const BVal& gr = grp_ret[size_t(gi)];
            if (!discard) {
                if (all_f) {
                    mov_f64(out_s, gr.vreg);
                    mov_i64(out_v, gr.is_guarded_f64() ? gr.aux_v1 : mp.imm_i64(0, cur_line));
                } else if (all_i) {
                    mov_i64(out_s, gr.vreg);
                    mov_i64(out_v, gr.is_guarded_i64() ? gr.aux_v1 : mp.imm_i64(0, cur_line));
                } else {
                    mov_i64(out_v, all_b ? gr.vreg : box_val(gr));
                }
            }
            mp.jmp(done_m, cur_line);
            record_inlined_func(groups[size_t(gi)].fn, "inline_py_func", nullptr,
                                groups[size_t(gi)].tps[0]);
            ++unit.fast_ops;
        }
        mp.mark(slow_m, cur_line);
        seen_side_effect = true;
        uint16_t r = emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_o, pos_args,
                                            int64_t(1 + pos_args.size()), mp.imm_i64(0, cur_line),
                                            true);
        if (discard) {
            emit_inline_decref(r);
        } else if (all_f) {
            emit_unbox_or_keep_maybe_f64(r, out_s, out_v);
        } else if (all_i) {
            uint16_t not_i = mp.new_label(), end_i = mp.new_label();
            mov_i64(out_s, emit_try_unbox_1digit_i64(r, not_i));
            emit_inline_decref(r); mov_imm(out_v, 0); mp.jmp(end_i, cur_line);
            mp.mark(not_i, cur_line);
            mov_imm(out_s, 0); mov_i64(out_v, keep_in_nursery(r));
            mp.mark(end_i, cur_line);
        } else {
            uint16_t nr = keep_in_nursery(r);
            mov_i64(out_v, all_b ? to_truthy_i64(BVal::make_obj(nr)) : nr);
        }
        mp.mark(done_m, cur_line);
        out_res = discard ? BVal::make_pad() : deliver_call_res_at(
            dest_ps, all_f ? BVal::make_maybe_f64(out_s, out_v)
                   : all_i ? BVal::make_guarded_i64(out_s, out_v)
                   : all_b ? BVal::make_bool(out_v) : make_borrowed_obj(out_v));
        return true;
    }
    retry_without_sroa = prev_rs; seen_side_effect = prev_se;
    restore_ckpt(ck_all);
    return false;
}

bool MixedSsaCompiler::try_inline_known_callable(PyObject* kc, std::span<const BVal> full_args,
    int depth, bool discard, int dest_ps, BVal& out_res) {
    if (PyType_Check(kc)) {
        auto* tp = reinterpret_cast<PyTypeObject*>(kc);
        PyObject* io = _PyType_Lookup(tp, PyUnicode_InternFromString("__init__"));
        auto* ifn = (io && PyFunction_Check(io)) ? reinterpret_cast<PyFunctionObject*>(io)
                                                 : nullptr;
        auto* ico = ifn ? reinterpret_cast<PyCodeObject*>(ifn->func_code) : nullptr;
        const bool ok_ic = ifn && can_inline_callee(ifn, ico, depth + 1);
        if (ok_ic && allow_sroa && !discard && dest_ps < 0 && tp->tp_dict &&
            PyDict_Check(tp->tp_dict)) {
            SroaClassSchema sch = inspect_sroa_class(tp);
            if (sch.ok) {
                Checkpoint ck = save_ckpt();
                const bool prev_rs = retry_without_sroa;
                const int sid = int(sroa_objs.size());
                BVal vself{}, dummy;
                vself.kind = BKind::VirtStruct; vself.sroa_id = sid; vself.exact_tp = tp;
                if (sroa_objs.push_back(VirtualObjState{tp, sch, {}, {}, false}) &&
                    run_inlined_callee(ifn, ico, &vself, full_args, depth + 1, dummy)) {
                    const auto& st = sroa_objs[size_t(sid)];
                    bool ok_init = !st.escaped;
                    for (int i = 0; i < st.schema.num_fields; ++i) ok_init &= st.init[size_t(i)];
                    if (ok_init) {
                        record_inlined_func(ifn, "sroa_virt_struct", tp->tp_name, tp);
                        out_res = vself; return true;
                    }
                }
                retry_without_sroa = prev_rs; restore_ckpt(ck);
            }
        }
        if (ok_ic && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && tp->tp_itemsize == 0 &&
            tp->tp_new == PyBaseObject_Type.tp_new && !tp->tp_finalize) {
            auto ck = save_ckpt();
            uint16_t held = keep_in_nursery(call_rt_nz(&v16_rt_alloc_heap_obj,
                "v16_rt_alloc_heap_obj", {const_pyobj(kc, tp->tp_name)}));
            BVal inst_bv = BVal::make_obj(held, nullptr, tp, ValType::Unknown, nullptr, false);
            BVal dummy;
            if (run_ckpt_callee(*this, ifn, ico, &inst_bv, full_args, depth + 1, dummy)) {
                seen_side_effect = true; ++unit.fast_ops;
                record_inlined_func(ifn, "fast_alloc_init", tp->tp_name);
                out_res = discard ? BVal::make_pad() : deliver_call_res_at(dest_ps, inst_bv);
                return true;
            }
            restore_ckpt(ck);
        }
    }
    if (PyFunction_Check(kc)) {
        auto* cfn = reinterpret_cast<PyFunctionObject*>(kc);
        auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
        BVal inl_ret;
        if (can_inline_callee(cfn, cco, depth + 1)) {
            if (run_ckpt_callee(*this, cfn, cco, nullptr, full_args, depth + 1, inl_ret, false)) {
                record_inlined_func(cfn, "inline_py_func"); ++unit.fast_ops;
                out_res = discard ? BVal::make_pad() : deliver_call_res_at(dest_ps, inl_ret);
                return true;
            }
            if (retry_without_sroa) { out_res = BVal::make_null(); return true; }
        }
    }
    return false;
}

} // namespace v16::detail
