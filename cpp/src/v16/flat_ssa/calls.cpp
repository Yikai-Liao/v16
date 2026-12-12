// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <cstring>

namespace v16::detail {

BVal MixedSsaCompiler::finalize_call_obj(uint16_t r, bool discard, int dest_ps, PyTypeObject* rtp) {
    if (discard) { emit_inline_decref(r); return BVal::make_pad(); }
    if (dest_ps >= 0) { move_pyslot(dest_ps, r); return BVal::make_pad(); }
    return BVal::make_obj(keep_in_nursery(r), nullptr, rtp);
}

uint16_t MixedSsaCompiler::emit_pic_vcmethod_call(uint16_t mpic_v, uint16_t self_o,
                                                  std::span<const BVal> pargs,
                                                  int64_t total_pos_args, uint16_t kw_o,
                                                  bool cold) {
    std::array<uint16_t, 16> ba{};
    ba[0] = self_o;
    for (size_t i = 0; i < pargs.size(); ++i) ba[i + 1] = box_val(pargs[i]);
    uint16_t raw_stg = mp.slot_addr(vc_raw_slot, 0, cur_line);
    mp.st_i64(raw_stg, 0, mp.imm_i64(0, cur_line), cur_line);
    for (size_t i = 0; i <= pargs.size(); ++i) {
        mp.st_i64(raw_stg, int32_t((i + 1) * 8), ba[i], cur_line);
    }
    return call_rt_nz(&v16_rt_pic_vcmethod, "v16_rt_pic_vcmethod",
                      {mpic_v, mp.slot_addr(vc_raw_slot, 1, cur_line),
                       mp.imm_i64(total_pos_args, cur_line), kw_o}, cold);
}

BVal MixedSsaCompiler::eval_call(const BVal& fn_val, const BVal& self_val,
                                 std::span<const BVal> pos_args, PyObject* kwnames,
                                 const arena_hash_set<std::string_view>& mut_attrs, int depth,
                                 bool discard_result, int dest_pyslot) {
    (void)mut_attrs;
    const bool has_self = (self_val.kind != BKind::NullMarker);
    arena_vec<BVal> full_args(arena);
    if (!full_args.reserve(pos_args.size() + 1)) return BVal::make_pad();
    if (has_self && !full_args.push_back(self_val)) return BVal::make_pad();
    for (const auto& a : pos_args) if (!full_args.push_back(a)) return BVal::make_pad();
    bool is_direct_self = false, direct_self_is_method = false;
    if (!kwnames && depth == 0 && int(full_args.size()) == unit.expected_nargs) {
        if (fn_val.known_const == reinterpret_cast<PyObject*>(root_fn)) is_direct_self = true;
        else if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && self_val.exact_tp &&
                 self_val.exact_tp->tp_getattro == PyObject_GenericGetAttr &&
                 _PyType_Lookup(self_val.exact_tp, fn_val.known_const) ==
                     reinterpret_cast<PyObject*>(root_fn)) {
            is_direct_self = direct_self_is_method = true;
        }
    }
    if (is_direct_self) {
        if (self_rec_has_side_effects) seen_side_effect = true;
        const bool need_shadow = direct_self_is_method &&
            ((self_val.exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) ||
             self_val.exact_tp->tp_dictoffset != 0);
        uint16_t slow_m = need_shadow ? mp.new_label() : 0;
        uint16_t done_m = need_shadow ? mp.new_label() : 0, self_g = kInvalidVReg;
        if (need_shadow) {
            self_g = box_val(self_val);
            uint16_t otp = mp.ld_i64(self_g, abi::PYOBJECT_TYPE_OFF, cur_line);
            mp.br_cmp(CondCode::Ne, otp, const_pyobj(reinterpret_cast<PyObject*>(self_val.exact_tp),
                                  self_val.exact_tp->tp_name), slow_m, cur_line);
            emit_method_unshadowed_guard(self_g, otp, self_val.exact_tp, fn_val.known_const,
                                         slow_m);
        }
        uint16_t out_r = mp.new_vreg(false);
        auto check_self_ret = [&](uint16_t r) {
            uint16_t ok_self = mp.new_label();
            br_nz(r, ok_self);
            br_nz(mp.ld_i64(v_bail, 0, cur_line), lbl_prop_bail);
            mp.jmp(lbl_callee_exc, cur_line);
            mp.mark(ok_self, cur_line);
            mov_i64(out_r, r);
        };
        auto call_orig_self = [&](uint16_t fn_arg, uint16_t stg) {
            mov_i64(out_r, call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                                      {fn_arg, stg, mp.imm_i64(int64_t(full_args.size()),
                                                               cur_line)}, true));
        };
        if (unboxed_self_rec && inner_param_count == full_args.size() && full_args.size() <= 4) {
            std::array<uint16_t, 6> ca{}; ca.fill(kInvalidVReg);
            bool ok_args = true;
            for (size_t i = 0; i < full_args.size(); ++i) {
                const HomeKind pk = inner_param_kinds[i];
                if (pk == HomeKind::Int64 || pk == HomeKind::Bool) {
                    if (full_args[i].kind != BKind::Scalar) { ok_args = false; break; }
                    ca[i] = to_i64(full_args[i]);
                } else if (pk == HomeKind::Float64) {
                    if (full_args[i].kind != BKind::Scalar) { ok_args = false; break; }
                    ca[i] = to_f64(full_args[i]);
                } else {
                    uint16_t ao = box_val(full_args[i]);
                    if (inner_param_tps[i] && full_args[i].exact_tp != inner_param_tps[i] &&
                        !(i == 0 && v_root_self != kInvalidVReg && ao == v_root_self)) {
                        ok_args = false; break;
                    }
                    ca[i] = ao;
                }
            }
            if (!ok_args) { retry_with_boxed_joins = true; return BVal::make_pad(); }
            uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label();
            bool need_bound = false;
            if (unboxed_rec_bounded_i64) {
                for (size_t i = 0; i < full_args.size(); ++i) {
                    if (inner_param_kinds[i] == HomeKind::Int64 &&
                        full_args[i].i64_bound != I64Bound::Fits29) {
                        need_bound = true;
                        mp.br_cmp(CondCode::Lt, ca[i], mp.imm_i64(-I64_BOUND_F29, cur_line),
                                  rec_slow, cur_line);
                        mp.br_cmp(CondCode::Gt, ca[i], mp.imm_i64(I64_BOUND_F29, cur_line),
                                  rec_slow, cur_line);
                    }
                }
            }
            ca[full_args.size()] = mp.bin_i64(MachOp::SubI64, v_depth_rem,
                                              mp.imm_i64(1, cur_line), cur_line);
            ca[full_args.size() + 1] = v_bail;
            uint16_t r = mp.new_vreg(false);
            uint16_t arg_off = mp.push_call_args({ca.data(), full_args.size() + 2});
            mp.emit({.op = MachOp::CallSelfI64, .num_call_args = uint8_t(full_args.size() + 2),
                     .dst = r, .call_arg_off = arg_off, .py_line = cur_line});
            check_self_ret(r);
            if (need_bound) {
                mp.jmp(rec_done, cur_line);
                mp.mark(rec_slow, cur_line);
                call_orig_self(const_pyobj(reinterpret_cast<PyObject*>(root_fn), "root_fn"),
                               stage_vc_args(full_args.span()));
                mp.mark(rec_done, cur_line);
            }
        } else {
            uint16_t stg = stage_vc_args(full_args.span());
            uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label();
            br_z(call_rt(&v16_rt_rec_enter, "v16_rt_rec_enter", {}), rec_slow);
            uint16_t r = mp.new_vreg(false);
            uint16_t arg_off = mp.push_call_args(
                {stg, mp.imm_i64(int64_t(full_args.size()), cur_line), v_ctx, v_bail});
            mp.emit({.op = MachOp::CallSelfI64, .num_call_args = 4, .dst = r,
                     .call_arg_off = arg_off, .py_line = cur_line});
            (void)call_rt(&v16_rt_rec_leave, "v16_rt_rec_leave", {});
            check_self_ret(r);
            mp.jmp(rec_done, cur_line);
            mp.mark(rec_slow, cur_line);
            call_orig_self(v_ctx, stg);
            mp.mark(rec_done, cur_line);
        }
        if (need_shadow) {
            mp.jmp(done_m, cur_line);
            mp.mark(slow_m, cur_line);
            MethPicSite* mpic = alloc_meth_pic(fn_val.known_const, self_val.exact_tp, root_fn,
                                               self_val.exact_tp->tp_version_tag);
            mov_i64(out_r, emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_g, pos_args,
                                                  int64_t(1 + pos_args.size()),
                                                  mp.imm_i64(0, cur_line), true));
            mp.mark(done_m, cur_line);
        }
        emit_ssa_rec(SsaOp::CallSelfUnboxed, ValType::PyObj); ++unit.fast_ops;
        return finalize_call_obj(out_r, discard_result, dest_pyslot);
    }

    if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && pos_args.size() <= 15) {
        PyObject* mname = fn_val.known_const;
        if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyList_Type &&
            PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
            seen_side_effect = true;
            (void)call_rt_nz(&v16_rt_list_append, "v16_rt_list_append",
                             {box_val(self_val), box_val(pos_args[0])});
            ++unit.fast_ops;
            return discard_result ? BVal::make_pad()
                : deliver_call_res_at(dest_pyslot,
                                      BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
        }

        if (BVal r; !kwnames && try_inline_method_call(
                fn_val, self_val, pos_args, depth, discard_result, dest_pyslot, r)) return r;

        seen_side_effect = true;
        uint16_t self_o = box_val(self_val);
        int64_t tot = int64_t(1 + pos_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
        MethPicSite* mpic = alloc_meth_pic(mname, self_val.exact_tp, fn_val.meth_fn,
                                           fn_val.meth_tp_ver);
        ++unit.fast_ops;
        uint16_t r = emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_o, pos_args, tot,
                                            kw_o, false);
        emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
        return finalize_call_obj(r, discard_result, dest_pyslot, nullptr);
    }

    PyObject* kc = fn_val.known_const;
    if (!kwnames && kc) {
        int arity = 0;
        LibmId lid = identify_libm(kc, arity);
        if (lid != LibmId::None && int(full_args.size()) == arity &&
            (can_bail() || (full_args[0].kind == BKind::Scalar &&
                            (arity == 1 || full_args[1].kind == BKind::Scalar)))) {
            uint16_t a0 = to_f64(full_args[0]);
            if (lid == LibmId::Sqrt || lid == LibmId::Log) {
                uint16_t dom = mp.new_label();
                mp.br_fcmp((lid == LibmId::Log) ? CondCode::Le : CondCode::Lt, a0,
                           mp.imm_f64(0.0, cur_line), dom, cur_line);
                emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain),
                                     "v16_rt_raise_math_domain", dom);
            }
            if (lid == LibmId::Sqrt || lid == LibmId::Fabs) {
                uint16_t d = mp.new_vreg(true);
                emit_u1((lid == LibmId::Sqrt) ? MachOp::SqrtF64 : MachOp::AbsF64, d, a0);
                emit_ssa_rec((lid == LibmId::Sqrt) ? SsaOp::SqrtF64 : SsaOp::AbsF64,
                             ValType::Float64);
                return BVal::make_f64(d);
            }
            if (arity == 1) {
                emit_ssa_rec(SsaOp::CallLibm1F64, ValType::Float64);
                return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid),
                                                  "libm1", {a0}, cur_line));
            }
            uint16_t a1 = to_f64(full_args[1]);
            if (lid == LibmId::Pow) {
                uint16_t dom = mp.new_label(), z_ok = mp.new_label();
                mp.br_fcmp(CondCode::Lt, a0, mp.imm_f64(0.0, cur_line), dom, cur_line);
                mp.br_fcmp(CondCode::Ne, a0, mp.imm_f64(0.0, cur_line), z_ok, cur_line);
                mp.br_fcmp(CondCode::Lt, a1, mp.imm_f64(0.0, cur_line), dom, cur_line);
                mp.mark(z_ok, cur_line);
                emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain),
                                     "v16_rt_raise_math_domain", dom);
            }
            emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
            return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid),
                                              "libm2", {a0, a1}, cur_line));
        }
        if ((lid == LibmId::Sqrt || lid == LibmId::Fabs) && full_args.size() == 1 &&
            full_args[0].kind == BKind::PyObj) {
            uint16_t py_a = full_args[0].vreg, slow_m = mp.new_label();
            emit_guard_type(py_a, &PyFloat_Type, slow_m, "PyFloat_Type");
            uint16_t f0 = mp.ld_f64(py_a, abi::PYFLOAT_FVAL_OFF, cur_line);
            if (lid == LibmId::Sqrt) {
                uint16_t fast_ok = mp.new_label();
                mp.br_fcmp(CondCode::Ge, f0, mp.imm_f64(0.0, cur_line), fast_ok, cur_line);
                mp.jmp(slow_m, cur_line);
                mp.mark(fast_ok, cur_line);
            }
            uint16_t fast_d = mp.new_vreg(true);
            emit_u1((lid == LibmId::Sqrt) ? MachOp::SqrtF64 : MachOp::AbsF64, fast_d, f0);
            emit_ssa_rec((lid == LibmId::Sqrt) ? SsaOp::SqrtF64 : SsaOp::AbsF64, ValType::Float64);
            ++unit.fast_ops;
            uint16_t out_f = join_vreg(true, fast_d, slow_m, [&] {
                if (!no_observable_mutations) seen_side_effect = true;
                keep_py_ref(kc);
                uint16_t r = kInvalidVReg;
                if (PyCFunction_CheckExact(kc)) {
                    auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
                    const int fl = cf->m_ml->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
                    if (fl == METH_O) {
                        uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self")
                                                 : mp.imm_i64(0, cur_line);
                        r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, py_a}, true);
                    }
                }
                if (r == kInvalidVReg) {
                    uint16_t stg = stage_vc_args(full_args.span());
                    r = call_rt_nz(&v16_rt_vectorcall, "v16_rt_vectorcall",
                                   {const_pyobj(kc, "libm_fn"), stg, mp.imm_i64(1, cur_line),
                                    mp.imm_i64(0, cur_line)}, true);
                }
                uint16_t cf_v = mp.ld_f64(r, abi::PYFLOAT_FVAL_OFF, cur_line);
                emit_inline_decref(r);
                return cf_v;
            });
            return discard_result ? BVal::make_pad()
                                  : deliver_call_res_at(dest_pyslot, BVal::make_f64(out_f));
        }

        if (kc == reinterpret_cast<PyObject*>(&PyFloat_Type) && full_args.size() == 1 &&
            full_args[0].kind == BKind::Scalar) return BVal::make_f64(to_f64(full_args[0]));
        if (kc == reinterpret_cast<PyObject*>(&PyLong_Type) && full_args.size() == 1 &&
            full_args[0].kind == BKind::Scalar) {
            if (full_args[0].vt != ValType::Float64) return BVal::make_i64(full_args[0].vreg);
            emit_ssa_rec(SsaOp::FloatToInt, ValType::PyObj);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
                                     reinterpret_cast<void*>(&v16_rt_f64_to_int),
                                     "v16_rt_f64_to_int", {full_args[0].vreg}, cur_line);
            br_z(r, lbl_callee_exc);
            return BVal::make_obj(keep_in_nursery(r), nullptr, &PyLong_Type);
        }
        if (kc == reinterpret_cast<PyObject*>(&PyBool_Type) && full_args.size() == 1) {
            return BVal::make_bool(to_truthy_i64(full_args[0]));
        }

        if (PyCFunction_CheckExact(kc)) {
            auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
            const char* nm = cf->m_ml->ml_name;
            if (full_args.size() == 1 && !std::strcmp(nm, "abs") &&
                full_args[0].kind == BKind::Scalar) {
                if (full_args[0].vt == ValType::Float64) {
                    uint16_t d = mp.new_vreg(true);
                    emit_u1(MachOp::AbsF64, d, full_args[0].vreg);
                    emit_ssa_rec(SsaOp::AbsF64, ValType::Float64);
                    return BVal::make_f64(d);
                }
                uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false);
                uint16_t ovf_a = can_bail() ? lbl_bail_ovf : mp.new_label();
                mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = x, .target_label = ovf_a, .py_line = cur_line});
                uint16_t d = select_i64(neg, x, cmp_i64(CondCode::Lt, x, mp.imm_i64(0, cur_line)));
                return can_bail() ? BVal::make_i64(d)
                                  : finish_i64_unary_ovf(d, ovf_a, &PyNumber_Absolute,
                                                         "PyNumber_Absolute", full_args[0]);
            }
            if (full_args.size() == 1 && !std::strcmp(nm, "len")) {
                if (full_args[0].kind == BKind::VirtTuple) {
                    return BVal::make_i64(mp.imm_i64(full_args[0].agg_n, cur_line), true,
                                          full_args[0].agg_n);
                }
                PyTypeObject* etp = full_args[0].exact_tp;
                if (full_args[0].kind == BKind::PyObj &&
                    (etp == &PyList_Type || etp == &PyTuple_Type || etp == &PyBytes_Type ||
                     etp == &PyByteArray_Type ||
                     (rt::get_array_type() && etp == rt::get_array_type()))) {
                    uint16_t v0 = full_args[0].vreg;
                    if (full_args[0].proven_list_f64 || can_bail()) {
                        if (!full_args[0].proven_list_f64) emit_guard_type(v0, etp, lbl_bail_type);
                        ++unit.fast_ops;
                        return BVal::make_i64(mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line),
                                              false, 0, I64Bound::Fits61);
                    }
                    ++unit.fast_ops;
                    uint16_t slow_ln = mp.new_label();
                    emit_guard_type(v0, etp, slow_ln);
                    uint16_t fast_ln = mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line);
                    return BVal::make_i64(join_vreg(false, fast_ln, slow_ln, [&] {
                        if (!no_observable_mutations) seen_side_effect = true;
                        return call_rt_nonneg(&PyObject_Length, "PyObject_Length", {v0}, true);
                    }));
                }
            }
            if (full_args.size() == 2 && !std::strcmp(nm, "isinstance")) {
                if (full_args[0].kind == BKind::VirtStruct && full_args[0].exact_tp &&
                    full_args[1].known_const && PyType_Check(full_args[1].known_const)) {
                    int sub = PyType_IsSubtype(full_args[0].exact_tp,
                        reinterpret_cast<PyTypeObject*>(full_args[1].known_const));
                    ++unit.fast_ops;
                    return BVal::make_bool(mp.imm_i64(sub ? 1 : 0, cur_line), true, sub ? 1 : 0);
                }
                ++unit.fast_ops;
                return BVal::make_bool(call_rt_nonneg(&v16_rt_isinstance, "v16_rt_isinstance",
                    {box_val(full_args[0]), box_val(full_args[1])}));
            }
            if (full_args.size() == 2 && (!std::strcmp(nm, "min") || !std::strcmp(nm, "max")) &&
                full_args[0].kind == BKind::Scalar && full_args[1].kind == BKind::Scalar &&
                full_args[0].vt == full_args[1].vt &&
                (full_args[0].vt == ValType::Float64 || full_args[0].vt == ValType::Int64)) {
                const bool is_f = (full_args[0].vt == ValType::Float64);
                CondCode cc = !std::strcmp(nm, "min") ? CondCode::Lt : CondCode::Gt;
                uint16_t a = full_args[0].vreg, b = full_args[1].vreg, d = mp.new_vreg(is_f);
                uint16_t c = is_f ? cmp_f64(cc, b, a) : cmp_i64(cc, b, a);
                mp.emit({.op = is_f ? MachOp::SelectF64 : MachOp::SelectI64,
                         .dst = d, .lhs = b, .rhs = a, .fn_vreg = c, .py_line = cur_line});
                return is_f ? BVal::make_f64(d) : BVal::make_i64(d);
            }
        }

        if (BVal r; try_inline_known_callable(
                kc, full_args.span(), depth, discard_result, dest_pyslot, r)) return r;
        if (PyCFunction_CheckExact(kc) && !has_self) {
            auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
            const int fl = cf->m_ml->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
            const char* tag = (fl == METH_NOARGS && full_args.empty()) ? "c_wheel_meth_noargs"
                : (fl == METH_O && full_args.size() == 1) ? "c_wheel_meth_o"
                : ((fl == METH_FASTCALL || fl == (METH_FASTCALL | METH_KEYWORDS)) &&
                   full_args.size() <= 16) ? "c_wheel_meth_fastcall" : nullptr;
            if (tag) {
                seen_side_effect = true; keep_py_ref(kc);
                uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self")
                                         : mp.imm_i64(0, cur_line);
                uint16_t r = 0; SsaOp sop = SsaOp::CallVectorcall;
                if (fl == METH_NOARGS) {
                    r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                   {ms, mp.imm_i64(0, cur_line)});
                    sop = SsaOp::CallCFunctionNoArgs;
                } else if (fl == METH_O) {
                    r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                   {ms, box_val(full_args[0])});
                    sop = SsaOp::CallCFunctionO;
                } else {
                    uint16_t stg = stage_vc_args(full_args.span());
                    uint16_t n_v = mp.imm_i64(int64_t(full_args.size()), cur_line);
                    r = (fl == METH_FASTCALL)
                        ? call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, stg, n_v})
                        : call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                     {ms, stg, n_v, mp.imm_i64(0, cur_line)});
                }
                emit_ssa_rec(sop, ValType::PyObj); ++unit.fast_ops;
                unit.intrinsics.push_back({cur_line, tag, cf->m_ml->ml_name});
                return finalize_call_obj(r, discard_result, dest_pyslot);
            }
        }

        vectorcallfunc vcf = PyVectorcall_Function(kc);
        if (vcf && !PyFunction_Check(kc) && full_args.size() <= 16) {
            if (!(no_observable_mutations && kc == reinterpret_cast<PyObject*>(&PyRange_Type))) {
                seen_side_effect = true;
            }
            uint16_t fn_o = const_pyobj(kc, "wheel_vc_callable");
            uint16_t stg = stage_vc_args(full_args.span());
            uint16_t r = call_rt_nz(vcf, "wheel_vectorcall",
                                    {fn_o, stg, mp.imm_i64(int64_t(full_args.size()), cur_line),
                                     mp.imm_i64(0, cur_line)});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj); ++unit.fast_ops;
            unit.intrinsics.push_back({cur_line, "c_wheel_vectorcall", Py_TYPE(kc)->tp_name});
            PyTypeObject* rtp = nullptr; ValType revt = ValType::Unknown;
            if (kc == reinterpret_cast<PyObject*>(&PyRange_Type)) rtp = &PyRange_Type;
            else if (kc == reinterpret_cast<PyObject*>(&PyList_Type)) {
                rtp = &PyList_Type;
                if (full_args.size() == 1 && full_args[0].exact_tp == &PyRange_Type) {
                    revt = ValType::Int64;
                }
            } else if (PyType_Check(kc) &&
                       (reinterpret_cast<PyTypeObject*>(kc)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                rtp = reinterpret_cast<PyTypeObject*>(kc);
            }
            BVal res_v = finalize_call_obj(r, discard_result, dest_pyslot, rtp);
            res_v.elem_vt = revt;
            return res_v;
        }
    }

    if (full_args.size() <= 16) {
        seen_side_effect = true;
        uint16_t fn_o = box_val(fn_val), stg = stage_vc_args(full_args.span());
        int64_t pos_cnt = int64_t(full_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
        ++unit.generic_fallback_ops;
        uint16_t r = call_rt_nz(&v16_rt_vectorcall, "v16_rt_vectorcall",
                                {fn_o, stg, mp.imm_i64(pos_cnt, cur_line), kw_o});
        emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
        return finalize_call_obj(r, discard_result, dest_pyslot);
    }
    return BVal::make_null();
}

} // namespace v16::detail
