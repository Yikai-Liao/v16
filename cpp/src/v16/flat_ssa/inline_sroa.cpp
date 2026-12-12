// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

namespace v16::detail {

void MixedSsaCompiler::record_inlined_func(PyFunctionObject* inl_fn, const char* intr_kind,
                                           const char* intr_detail, PyTypeObject* keep_tp) {
    if (keep_tp) keep_py_ref(reinterpret_cast<PyObject*>(keep_tp));
    if (!inl_fn) return;
    (void)WatcherGraph::instance().watch_before_read_func(inl_fn);
    keep_py_ref(reinterpret_cast<PyObject*>(inl_fn));
    record_watched_func(inl_fn);
    for (PyObject* d : {inl_fn->func_globals, inl_fn->func_builtins}) {
        if (d && PyDict_CheckExact(d) && d != root_fn->func_globals &&
            d != root_fn->func_builtins) {
            unit.watched_dicts.push_back(d);
        }
    }
    if (intr_kind) {
        auto* co = reinterpret_cast<PyCodeObject*>(inl_fn->func_code);
        const char* det = intr_detail ? intr_detail : PyUnicode_AsUTF8(co->co_qualname);
        unit.intrinsics.push_back({cur_line, intr_kind, det ? det : "fn"});
    }
}

bool MixedSsaCompiler::can_inline_callee(PyFunctionObject* fn, PyCodeObject* co,
                                         int depth) const noexcept {
    if (!fn || !co || depth >= 4 || fn == root_fn ||
        !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
    if (fn->func_builtins && !PyDict_CheckExact(fn->func_builtins)) return false;
    if (!WatcherGraph::instance().watch_before_read_func(fn)) return false;
    if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
    if (co->co_flags &
        (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) {
        return false;
    }
    if (Py_SIZE(co) > 450 || code_uses_frame_reflection(co)) return false;
    return rt::for_each_bytecode<false>(co, [](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                 b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE ||
                 b == SEND || b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR ||
                 b == DELETE_FAST || b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
    });
}

bool MixedSsaCompiler::resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co,
                                           arena_vec<BVal>& args) {
    if (arena.oom() || !WatcherGraph::instance().watch_before_read_func(fn)) return false;
    record_watched_func(fn);
    const int exp = co->co_argcount;
    if (int(args.size()) == exp) return true;
    if (int(args.size()) > exp || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) {
        return false;
    }
    int ndef = int(PyTuple_GET_SIZE(fn->func_defaults)), min_a = exp - ndef;
    if (int(args.size()) < min_a) return false;
    for (int i = int(args.size()); i < exp; ++i) {
        if (!args.push_back(load_const_val(PyTuple_GET_ITEM(fn->func_defaults, i - min_a)))) {
            return false;
        }
    }
    return !arena.oom();
}

bool MixedSsaCompiler::run_inlined_callee(PyFunctionObject* fn, PyCodeObject* co,
                                          const BVal* prefix_self, std::span<const BVal> args,
                                          int depth, BVal& out_ret) {
    const auto* cur_mut = active_mut_attrs;
    if (!cur_mut || arena.oom()) return false;
    arena_vec<BVal> iargs(arena);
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
    if (!dm || !PyFunction_Check(dm)) return false;
    auto* dfn = reinterpret_cast<PyFunctionObject*>(dm);
    auto* dco = reinterpret_cast<PyCodeObject*>(dfn->func_code);
    if (!can_inline_callee(dfn, dco, depth + 1)) return false;
    Checkpoint ck = save_ckpt();
    const bool prev_rs = retry_without_sroa;
    if (run_inlined_callee(dfn, dco, nullptr, {args.begin(), args.size()}, depth + 1, out_ret) &&
        !retry_without_sroa) {
        record_inlined_func(dfn, "inline_py_func", dnm, dtp);
        if (bump) ++unit.fast_ops;
        return true;
    }
    if (preserve_rs) retry_without_sroa = prev_rs;
    restore_ckpt(ck);
    return false;
}

bool MixedSsaCompiler::try_inline_method_call(const BVal& fn_val, const BVal& self_val,
    std::span<const BVal> pos_args, int depth, bool discard, int dest_ps, BVal& out_res) {
    PyObject* mname = fn_val.known_const;
    if (fn_val.meth_fn && fn_val.meth_tp_ver != 0 &&
        can_inline_callee(fn_val.meth_fn,
                          reinterpret_cast<PyCodeObject*>(fn_val.meth_fn->func_code),
                          depth + 1)) {
        auto* mfn = fn_val.meth_fn;
        auto* mco = reinterpret_cast<PyCodeObject*>(mfn->func_code);
        PyTypeObject* guard_cls = self_val.exact_tp
            ? self_val.exact_tp : find_type_by_ver(mfn->func_globals, fn_val.meth_tp_ver);
        if (!guard_cls || guard_cls->tp_getattro == PyObject_GenericGetAttr) {
            Checkpoint ck = save_ckpt();
            const bool prev_forbid = forbid_new_bails, prev_emit = emitted_forbidden_bail;
            const bool prev_rs = retry_without_sroa, prev_rsp = retry_without_self_promote;
            const bool prev_se = seen_side_effect;
            const uint16_t saved_bt = lbl_bail_type, saved_bo = lbl_bail_ovf;
            bool outer_dirty = false;
            for (const auto& opf : promoted_self_fields) {
                if (opf.mutated) { outer_dirty = true; break; }
            }
            const bool bail_local = !outer_dirty;
            emitted_forbidden_bail = retry_without_self_promote = false;
            uint16_t self_o = box_val(self_val);
            uint16_t slow_m = mp.new_label(), done_m = mp.new_label();
            if (bail_local) {
                forbid_new_bails = seen_side_effect = false;
                lbl_bail_type = lbl_bail_ovf = slow_m;
            } else forbid_new_bails = true;
            uint16_t otp = emit_guard_tp_ver(self_o, fn_val.meth_tp_ver, slow_m);
            emit_method_unshadowed_guard(self_o, otp, guard_cls, mname, slow_m);

            uint16_t saved_root_self = v_root_self;
            auto saved_pmap = std::move(promoted_self_map);
            auto saved_pfields = std::move(promoted_self_fields);
            promoted_self_map = arena_hash_map<std::string_view, size_t>(arena);
            promoted_self_fields = arena_vec<PromotedSelfField>(arena);
            bool did_prom = false, has_mut_prom = false;
            if (guard_cls && (guard_cls->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                arena_hash_set<std::string_view> m_mut(arena);
                arena_vec<uint8_t> m_mp(arena);
                if (m_mp.resize_zeroed(size_t(mco->co_argcount))) {
                    bool m_rec = false, m_ext = false;
                    scan_mutations(arena, mfn, 0, m_mut, m_mp, m_rec, guard_cls, &m_ext);
#if defined(Py_GIL_DISABLED)
                    const bool iv_ok = !(guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES);
#else
                    const bool iv_ok = true;
#endif
                    if (!m_ext && !m_rec && iv_ok && !arena.oom()) {
                        if (guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES) {
                            emit_inline_values_guard(self_o, otp, guard_cls, slow_m);
                        }
                        arena_hash_set<std::string_view> seen_m(arena);
                        rt::for_each_bytecode<false>(mco, [&](const rt::DecodedBc& ins) {
                            if (arena.oom()) return false;
                            const bool ld = (ins.base_op == LOAD_ATTR && !(ins.arg & 1));
                            if (!ld && ins.base_op != STORE_ATTR) return true;
                            int nidx = ld ? (ins.arg >> 1) : ins.arg;
                            if (nidx >= PyTuple_GET_SIZE(mco->co_names)) return true;
                            PyObject* nm_o = PyTuple_GET_ITEM(mco->co_names, nidx);
                            const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                            if (nm_sv.empty() || seen_m.contains(nm_sv)) return true;
                            if (!seen_m.insert(nm_sv)) return false;
                            AttrLayout lay = resolve_attr_offset(guard_cls, nm_o);
                            if (!lay.found || !lay.can_store) return true;
                            ValType fvt = infer_class_attr_hint(guard_cls, nm_o).vt;
                            if (fvt != ValType::Int64 && fvt != ValType::Float64) return true;
                            if (self_val.sample_inst &&
                                Py_TYPE(self_val.sample_inst) == guard_cls) {
                                if (PyObject* lfv =
                                        peek_live_attr_value(self_val.sample_inst, lay)) {
                                    if ((fvt == ValType::Float64 && !PyFloat_CheckExact(lfv)) ||
                                        (fvt == ValType::Int64 && !is_exact_py_int(lfv))) {
                                        return true;
                                    }
                                }
                            }
                            if (!bail_local && fvt == ValType::Int64 && m_mut.contains(nm_sv)) {
                                return true;
                            }
                            if (!promote_scalar_self_field(self_o, nm_o, nm_sv, lay.offset, fvt,
                                                           slow_m)) return false;
                            did_prom = true;
                            if (m_mut.contains(nm_sv)) has_mut_prom = true;
                            return true;
                        });
                        if (did_prom) v_root_self = self_o;
                    }
                }
            }

            uint16_t saved_exc = lbl_callee_exc, saved_div0 = lbl_raise_div0;
            uint16_t saved_ovf = lbl_raise_overflow;
            uint16_t inl_exc = 0, inl_div0 = 0, inl_ovf = 0;
            if (has_mut_prom) {
                lbl_callee_exc = inl_exc = mp.new_label();
                lbl_raise_div0 = inl_div0 = mp.new_label();
                lbl_raise_overflow = inl_ovf = mp.new_label();
            }

            PyObject* g_smp = (self_val.sample_inst &&
                               Py_TYPE(self_val.sample_inst) == guard_cls)
                ? self_val.sample_inst : nullptr;
            BVal g_self = make_borrowed_obj(self_o, guard_cls, self_val.elem_vt, g_smp);
            BVal inl_ret;
            const bool inl_ok =
                run_inlined_callee(mfn, mco, &g_self, pos_args, depth + 1, inl_ret) &&
                !emitted_forbidden_bail && !retry_without_sroa && !retry_without_self_promote &&
                (discard || inl_ret.kind == BKind::Scalar ||
                 inl_ret.kind == BKind::PyObj);
            lbl_callee_exc = saved_exc; lbl_raise_div0 = saved_div0;
            lbl_raise_overflow = saved_ovf;

            bool any_pf_mut = false;
            if (inl_ok && has_mut_prom) {
                for (const auto& pf : promoted_self_fields) {
                    if (pf.mutated) { any_pf_mut = true; break; }
                }
                auto emit_commits = [&](bool cold_exc) {
                    for (const auto& pf : promoted_self_fields) {
                        if (!pf.mutated) continue;
                        if (pf.vt == ValType::Float64) {
                            emit_slot_commit_f64(self_o, pf.byte_off, pf.vreg, !cold_exc);
                        } else if (!cold_exc) {
                            uint16_t old_i = mp.ld_i64(self_o, pf.byte_off, cur_line);
                            uint16_t bx = box_val(pf.vt == ValType::Bool
                                ? BVal::make_bool(pf.vreg) : BVal::make_i64(pf.vreg));
                            emit_inline_incref(bx);
                            mp.st_i64(self_o, pf.byte_off, bx, cur_line);
                            emit_inline_decref(old_i);
                        } else {
                            (void)call_rt(&v16_rt_slot_store_i64_fast,
                                          "v16_rt_slot_store_i64_fast",
                                          {self_o, mp.imm_i64(pf.byte_off, cur_line), pf.vreg},
                                          true);
                        }
                    }
                };
                uint16_t after_exc = mp.new_label();
                if (any_pf_mut) emit_commits(false);
                mp.jmp(after_exc, cur_line);
                if (any_pf_mut) {
                    mp.mark(inl_div0, cur_line);
                    (void)call_rt(&v16_rt_raise_div0, "v16_rt_raise_div0", {}, true);
                    mp.jmp(inl_exc, cur_line);
                    mp.mark(inl_ovf, cur_line);
                    (void)call_rt(&v16_rt_raise_overflow, "v16_rt_raise_overflow", {}, true);
                    mp.mark(inl_exc, cur_line);
                    uint16_t se_o = call_rt(&v16_rt_exc_save, "v16_rt_exc_save", {}, true);
                    emit_commits(true);
                    (void)call_rt(&v16_rt_exc_restore, "v16_rt_exc_restore", {se_o}, true);
                    mp.jmp(lbl_callee_exc, cur_line);
                } else {
                    mp.mark(inl_div0, cur_line); mp.jmp(lbl_raise_div0, cur_line);
                    mp.mark(inl_ovf, cur_line); mp.jmp(lbl_raise_overflow, cur_line);
                    mp.mark(inl_exc, cur_line); mp.jmp(lbl_callee_exc, cur_line);
                }
                mp.mark(after_exc, cur_line);
            }
            v_root_self = saved_root_self;
            promoted_self_map = std::move(saved_pmap);
            promoted_self_fields = std::move(saved_pfields);
            lbl_bail_type = saved_bt; lbl_bail_ovf = saved_bo;
            if (inl_ok) {
                const bool callee_se = seen_side_effect;
                forbid_new_bails = prev_forbid; emitted_forbidden_bail = prev_emit;
                retry_without_self_promote = prev_rsp;
                seen_side_effect = prev_se || callee_se || any_pf_mut;
                record_inlined_func(mfn, "inline_py_func", nullptr, guard_cls);
                ++unit.fast_ops;

                MethPicSite* mpic = alloc_meth_pic(mname, guard_cls, mfn, fn_val.meth_tp_ver);
                uint32_t mpic_cp = mp.add_const_u64(reinterpret_cast<uint64_t>(mpic),
                                                    "meth_pic");
                const bool ret_bool = !discard && inl_ret.kind == BKind::Scalar &&
                                      inl_ret.vt == ValType::Bool;
                uint16_t out_v = discard ? kInvalidVReg : mp.new_vreg(false);
                if (!discard) mov_i64(out_v, ret_bool ? inl_ret.vreg : box_val(inl_ret));
                mp.jmp(done_m, cur_line);
                mp.mark(slow_m, cur_line);
                seen_side_effect = true;
                uint16_t r = emit_pic_vcmethod_call(
                    mp.ld_cp(mpic_cp, cur_line), self_o, pos_args, int64_t(1 + pos_args.size()),
                    mp.imm_i64(0, cur_line), true);
                if (discard) emit_inline_decref(r);
                else {
                    uint16_t nr = keep_in_nursery(r);
                    mov_i64(out_v, ret_bool ? to_truthy_i64(BVal::make_obj(nr)) : nr);
                }
                mp.mark(done_m, cur_line);
                out_res = discard ? BVal::make_pad() : (ret_bool ? BVal::make_bool(out_v)
                    : deliver_call_res_at(dest_ps, make_borrowed_obj(out_v)));
                return true;
            }
            forbid_new_bails = prev_forbid; emitted_forbidden_bail = prev_emit;
            retry_without_sroa = prev_rs; retry_without_self_promote = prev_rsp;
            restore_ckpt(ck);
        }
    }
    return false;
}

bool MixedSsaCompiler::try_inline_known_callable(PyObject* kc, std::span<const BVal> full_args,
    int depth, bool discard, int dest_ps, BVal& out_res) {
    if (PyType_Check(kc)) {
        auto* tp = reinterpret_cast<PyTypeObject*>(kc);
        auto lookup_init = [&](PyFunctionObject*& ifn, PyCodeObject*& ico) {
            PyObject* io = _PyType_Lookup(tp, PyUnicode_InternFromString("__init__"));
            if (!io || !PyFunction_Check(io)) return false;
            ifn = reinterpret_cast<PyFunctionObject*>(io);
            ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
            return can_inline_callee(ifn, ico, depth + 1);
        };
        PyFunctionObject* ifn = nullptr;
        PyCodeObject* ico = nullptr;
        if (allow_sroa && !discard && dest_ps < 0) {
            SroaClassSchema sch = inspect_sroa_class(tp);
            if (sch.ok && tp->tp_dict && PyDict_Check(tp->tp_dict) && lookup_init(ifn, ico)) {
                Checkpoint ck = save_ckpt();
                const bool prev_rs = retry_without_sroa;
                const int sid = int(sroa_objs.size());
                if (sroa_objs.push_back(VirtualObjState{tp, sch, {}, {}, false})) {
                    BVal vself, dummy_ret;
                    vself.kind = BKind::VirtStruct; vself.sroa_id = sid; vself.exact_tp = tp;
                    if (run_inlined_callee(ifn, ico, &vself, full_args, depth + 1, dummy_ret)) {
                        const auto& st = sroa_objs[size_t(sid)];
                        bool ok_init = !st.escaped;
                        for (int i = 0; i < st.schema.num_fields; ++i) {
                            ok_init &= st.init[size_t(i)];
                        }
                        if (ok_init) {
                            record_inlined_func(ifn, "sroa_virt_struct", tp->tp_name, tp);
                            out_res = vself; return true;
                        }
                    }
                }
                retry_without_sroa = prev_rs;
                restore_ckpt(ck);
            }
        }
        if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && tp->tp_itemsize == 0 &&
            tp->tp_new == PyBaseObject_Type.tp_new && !tp->tp_finalize &&
            lookup_init(ifn, ico)) {
            Checkpoint ck = save_ckpt();
            const bool prev_rs = retry_without_sroa;
            uint16_t tp_v = const_pyobj(reinterpret_cast<PyObject*>(tp), tp->tp_name);
            uint16_t held = keep_in_nursery(
                call_rt_nz(&v16_rt_alloc_heap_obj, "v16_rt_alloc_heap_obj", {tp_v}));
            BVal inst_bv = BVal::make_obj(held, nullptr, tp, ValType::Unknown, nullptr, false);
            BVal dummy_ret;
            if (run_inlined_callee(ifn, ico, &inst_bv, full_args, depth + 1, dummy_ret) &&
                !retry_without_sroa) {
                seen_side_effect = true;
                record_inlined_func(ifn, "fast_alloc_init", tp->tp_name);
                ++unit.fast_ops;
                out_res = discard ? BVal::make_pad() : deliver_call_res_at(dest_ps, inst_bv);
                return true;
            }
            retry_without_sroa = prev_rs;
            restore_ckpt(ck);
        }
    }

    if (PyFunction_Check(kc)) {
        auto* cfn = reinterpret_cast<PyFunctionObject*>(kc);
        auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
        if (can_inline_callee(cfn, cco, depth + 1)) {
            Checkpoint ck = save_ckpt();
            BVal inl_ret;
            if (run_inlined_callee(cfn, cco, nullptr, full_args, depth + 1, inl_ret) &&
                !retry_without_sroa) {
                record_inlined_func(cfn, "inline_py_func");
                ++unit.fast_ops;
                out_res = discard ? BVal::make_pad() : deliver_call_res_at(dest_ps, inl_ret);
                return true;
            }
            restore_ckpt(ck);
            if (retry_without_sroa) { out_res = BVal::make_null(); return true; }
        }
    }
    return false;
}

} // namespace v16::detail
