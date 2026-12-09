// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <cstring>

#include "swar_object.hpp"

namespace v16::detail {

namespace {
extern "C" {
int64_t v16_call_ord(PyObject* fn, PyObject* s) noexcept {
    if (PyUnicode_CheckExact(s) && PyUnicode_GET_LENGTH(s) == 1)
        return int64_t(PyUnicode_READ_CHAR(s, 0));
    if (PyBytes_CheckExact(s) && PyBytes_GET_SIZE(s) == 1)
        return uint8_t(PyBytes_AS_STRING(s)[0]);
    if (PyByteArray_CheckExact(s) && PyByteArray_GET_SIZE(s) == 1)
        return uint8_t(PyByteArray_AS_STRING(s)[0]);
    PyObject* r = PyObject_CallOneArg(fn, s);
    if (!r) return -1;
    const long long v = PyLong_AsLongLong(r);
    Py_DECREF(r);
    return (v == -1 && PyErr_Occurred()) ? -1 : int64_t(v);
}
int64_t v16_call_str_len(PyObject* s) noexcept {
    return PyUnicode_CheckExact(s) ? PyUnicode_GET_LENGTH(s) : PyObject_Length(s);
}
int64_t v16_call_dict_len(PyObject* d) noexcept {
    return PyDict_CheckExact(d) ? PyDict_Size(d) : PyObject_Length(d);
}
int64_t v16_call_ba_append(PyObject* ba, int64_t v) noexcept {
    if (!PyByteArray_CheckExact(ba) || uint64_t(v) > 255ULL) return 0;
    const Py_ssize_t n = PyByteArray_GET_SIZE(ba);
    if (PyByteArray_Resize(ba, n + 1) < 0) return -1;
    PyByteArray_AS_STRING(ba)[n] = char(uint8_t(v));
    return 1;
}
PyObject* v16_call_dict_get(PyObject* d, PyObject* k, PyObject* defv) noexcept {
    if (!PyDict_CheckExact(d)) return reinterpret_cast<PyObject*>(uintptr_t(1));
    PyObject* res = nullptr;
    const int rc = PyDict_GetItemRef(d, k, &res);
    return (rc > 0) ? res : ((rc == 0) ? Py_NewRef(defv) : nullptr);
}
} // extern "C"
} // namespace

BVal MixedSsaCompiler::finalize_call_obj(uint16_t r, bool discard, int dest_ps, PyTypeObject* rtp) {
    if (discard) { emit_inline_decref(r); return BVal::make_pad(); }
    if (dest_ps >= 0) { move_pyslot(dest_ps, r); return BVal::make_pad(); }
    return BVal::make_obj(keep_in_nursery(r), nullptr, rtp);
}

uint16_t MixedSsaCompiler::emit_pic_vcmethod_call(uint16_t mpic_v, uint16_t self_o,
                                                  std::span<const BVal> pargs,
                                                  int64_t total_pos_args, uint16_t kw_o,
                                                  bool cold) {
    std::array<uint16_t, 16> ba{self_o};
    for (size_t i = 0; i < pargs.size(); ++i) ba[i + 1] = box_val(pargs[i]);
    mp.st_i64(mp.slot_addr(vc_raw_slot, 0, cur_line), 0, mp.imm_i64(0, cur_line), cur_line);
    uint16_t stg = stage_qwords_to_vc({ba.data(), pargs.size() + 1});
    return call_rt_nz(&v16_rt_pic_vcmethod, "v16_rt_pic_vcmethod",
                      {mpic_v, stg, mp.imm_i64(total_pos_args, cur_line), kw_o}, cold);
}

BVal MixedSsaCompiler::eval_call(const BVal& fn_val, const BVal& self_val,
                                 std::span<const BVal> pos_args, PyObject* kwnames,
                                 const ArenaHashSet<std::string_view>& mut_attrs, int depth,
                                 bool discard_result, int dest_pyslot) {
    (void)mut_attrs;
    const bool has_self = (self_val.kind != BKind::NullMarker);
    ArenaVec<BVal> full_args(arena);
    if (!full_args.reserve(pos_args.size() + 1)) return BVal::make_pad();
    if (has_self && !full_args.push_back(self_val)) return BVal::make_pad();
    for (const auto& a : pos_args) if (!full_args.push_back(a)) return BVal::make_pad();
    bool is_direct_self = false, direct_self_is_method = false;
    if (!kwnames && depth == 0 && int(full_args.size()) == unit.expected_nargs) {
        if (fn_val.known_const == reinterpret_cast<PyObject*>(root_fn)) is_direct_self = true;
        else if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && self_val.exact_tp &&
                 (self_val.exact_tp->tp_getattro == PyObject_GenericGetAttr ||
                  swar::has_swar_getattro(self_val.exact_tp)) &&
                 _PyType_Lookup(self_val.exact_tp, fn_val.known_const) ==
                     reinterpret_cast<PyObject*>(root_fn))
            is_direct_self = direct_self_is_method = true;
    }
    if (is_direct_self) {
        if (self_rec_has_side_effects) seen_side_effect = true;
        PyTypeObject* stp = self_val.exact_tp;
        const bool is_sw = stp && swar::has_swar_getattro(stp);
        const bool need_sh = direct_self_is_method &&
            (is_sw || (stp->tp_flags & Py_TPFLAGS_MANAGED_DICT) || stp->tp_dictoffset != 0);
        uint16_t slow_m = need_sh ? mp.new_label() : 0, done_m = need_sh ? mp.new_label() : 0;
        uint16_t self_g = kInvalidVReg, out_r = mp.new_vreg(false);
        if (need_sh) {
            self_g = box_val(self_val);
            uint16_t otp = mp.ld_i64(self_g, abi::PYOBJECT_TYPE_OFF, cur_line);
            mp.br_cmp(CondCode::Ne, otp, const_pyobj(reinterpret_cast<PyObject*>(stp),
                      stp->tp_name), slow_m, cur_line);
            emit_method_unshadowed_guard(self_g, otp, stp, fn_val.known_const, slow_m);
        }
        auto emit_self_call = [&](std::span<const uint16_t> cargs, bool leave_rec = false) {
            uint16_t r = mp.new_vreg(false), ok_self = mp.new_label();
            mp.emit({.op = MachOp::CallSelfI64, .num_call_args = uint8_t(cargs.size()), .dst = r,
                     .call_arg_off = mp.push_call_args(cargs), .py_line = cur_line});
            if (leave_rec) (void)call_rt(&v16_rt_rec_leave, "v16_rt_rec_leave", {});
            br_nz(r, ok_self);
            br_nz(mp.ld_i64(v_bail, 0, cur_line), lbl_prop_bail);
            mp.jmp(lbl_callee_exc, cur_line);
            mp.mark(ok_self, cur_line); mov_i64(out_r, r);
        };
        auto emit_orig_tail = [&](uint16_t rec_slow, uint16_t fn_arg, uint16_t stg) {
            uint16_t rec_done = mp.new_label();
            mp.jmp(rec_done, cur_line); mp.mark(rec_slow, cur_line);
            mov_i64(out_r, call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                {fn_arg, stg, mp.imm_i64(int64_t(full_args.size()), cur_line)}, true));
            mp.mark(rec_done, cur_line);
        };
        if (unboxed_self_rec && inner_param_count == full_args.size() && full_args.size() <= 4) {
            std::array<uint16_t, 6> ca{};
            uint16_t rec_slow = mp.new_label();
            bool need_bound = false;
            for (size_t i = 0; i < full_args.size(); ++i) {
                const HomeKind pk = inner_param_kinds[i];
                if (pk == HomeKind::Int64 || pk == HomeKind::Bool || pk == HomeKind::Float64) {
                    if (full_args[i].kind == BKind::Scalar) {
                        ca[i] = (pk == HomeKind::Float64) ? to_f64(full_args[i])
                                                          : to_i64(full_args[i]);
                    } else if ((pk == HomeKind::Int64 && full_args[i].is_guarded_i64()) ||
                               (pk == HomeKind::Float64 && full_args[i].is_guarded_f64())) {
                        need_bound = true;
                        br_nz(full_args[i].aux_v1, rec_slow);
                        ca[i] = full_args[i].vreg;
                    } else {
                        return (retry_with_boxed_joins = true, BVal::make_pad());
                    }
                } else {
                    ca[i] = box_val(full_args[i]);
                    if (inner_param_tps[i] && full_args[i].exact_tp != inner_param_tps[i] &&
                        !(i == 0 && v_root_self != kInvalidVReg && ca[i] == v_root_self))
                        return (retry_with_boxed_joins = true, BVal::make_pad());
                }
            }
            for (size_t i = 0; unboxed_rec_bounded_i64 && i < full_args.size(); ++i) {
                if (inner_param_kinds[i] == HomeKind::Int64 &&
                    full_args[i].i64_bound != I64Bound::Fits29) {
                    need_bound = true;
                    mp.br_cmp(CondCode::Lt, ca[i], mp.imm_i64(-I64_BOUND_F29, cur_line),
                              rec_slow, cur_line);
                    mp.br_cmp(CondCode::Gt, ca[i], mp.imm_i64(I64_BOUND_F29, cur_line),
                              rec_slow, cur_line);
                }
            }
            ca[full_args.size()] = mp.bin_i64(MachOp::SubI64, v_depth_rem,
                                              mp.imm_i64(1, cur_line), cur_line);
            ca[full_args.size() + 1] = v_bail;
            emit_self_call({ca.data(), full_args.size() + 2});
            if (need_bound) {
                uint16_t rec_done = mp.new_label();
                mp.jmp(rec_done, cur_line); mp.mark(rec_slow, cur_line);
                uint16_t c_stg = stage_vc_args(full_args.span());
                mov_i64(out_r, call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                    {const_pyobj(reinterpret_cast<PyObject*>(root_fn), "root_fn"), c_stg,
                     mp.imm_i64(int64_t(full_args.size()), cur_line)}, true));
                mp.mark(rec_done, cur_line);
            }
        } else {
            uint16_t stg = stage_vc_args(full_args.span()), rec_slow = mp.new_label();
            br_z(call_rt(&v16_rt_rec_enter, "v16_rt_rec_enter", {}), rec_slow);
            const uint16_t ba[4] = {stg, mp.imm_i64(int64_t(full_args.size()), cur_line),
                                    v_ctx, v_bail};
            emit_self_call(ba, true); emit_orig_tail(rec_slow, v_ctx, stg);
        }
        if (need_sh) {
            mp.jmp(done_m, cur_line); mp.mark(slow_m, cur_line);
            MethPicSite* mpic = alloc_meth_pic(fn_val.known_const, stp, root_fn,
                                               stp->tp_version_tag);
            mov_i64(out_r, emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_g, pos_args,
                int64_t(1 + pos_args.size()), mp.imm_i64(0, cur_line), true));
            mp.mark(done_m, cur_line);
        }
        emit_ssa_rec(SsaOp::CallSelfUnboxed, ValType::PyObj); ++unit.fast_ops;
        return finalize_call_obj(out_r, discard_result, dest_pyslot);
    }

    const int64_t kw_n = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    auto kw_vreg = [&]() { return kwnames ? const_pyobj(kwnames, "kw") : mp.imm_i64(0, cur_line); };
    auto emit_f64_u1 = [&](bool is_sq, uint16_t src) {
        uint16_t d = mp.new_vreg(true);
        emit_u1(is_sq ? MachOp::SqrtF64 : MachOp::AbsF64, d, src);
        emit_ssa_rec(is_sq ? SsaOp::SqrtF64 : SsaOp::AbsF64, ValType::Float64);
        return d;
    };

    if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && pos_args.size() <= 15) {
        PyObject* mname = fn_val.known_const;
        if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyList_Type &&
            PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
            seen_side_effect = true; ++unit.fast_ops;
            (void)call_rt_nz(&v16_rt_list_append, "v16_rt_list_append",
                             {box_val(self_val), box_val(pos_args[0])});
            return discard_result ? BVal::make_pad() : deliver_call_res_at(
                dest_pyslot, BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
        }
        if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyByteArray_Type &&
            pos_args[0].is_i64_like() && PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
            seen_side_effect = true; ++unit.fast_ops;
            uint16_t slow_ba = mp.new_label(), done_ba = mp.new_label();
            uint16_t self_o = box_val(self_val);
            if (pos_args[0].is_guarded_i64()) br_nz(pos_args[0].aux_v1, slow_ba);
            uint16_t rc = call_rt_nonneg(&v16_call_ba_append, "v16_call_ba_append",
                                         {self_o, pos_args[0].vreg});
            br_z(rc, slow_ba);
            mp.jmp(done_ba, cur_line);
            mp.mark(slow_ba, cur_line);
            MethPicSite* mp_ba = alloc_meth_pic(mname, nullptr, nullptr, 0);
            uint16_t fr = emit_pic_vcmethod_call(
                ld_cp_ptr(mp_ba, "meth_pic"), self_o, pos_args, 2, mp.imm_i64(0, cur_line), true);
            emit_inline_decref(fr);
            mp.mark(done_ba, cur_line);
            return discard_result ? BVal::make_pad() : deliver_call_res_at(
                dest_pyslot, BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
        }
        if (!kwnames && (pos_args.size() == 1 || pos_args.size() == 2) &&
            self_val.exact_tp == &PyDict_Type &&
            PyUnicode_CompareWithASCIIString(mname, "get") == 0) {
            seen_side_effect = true; ++unit.fast_ops;
            uint16_t self_o = box_val(self_val);
            uint16_t def_o = (pos_args.size() == 2) ? box_val(pos_args[1])
                                                    : const_pyobj(Py_None, "None");
            uint16_t slow_dg = mp.new_label();
            uint16_t fast_dg = call_rt_nz(&v16_call_dict_get, "v16_call_dict_get",
                                          {self_o, box_val(pos_args[0]), def_o});
            mp.br_cmp_imm(CondCode::Eq, fast_dg, 1, slow_dg, cur_line);
            uint16_t out_dg = join_vreg(false, fast_dg, slow_dg, [&] {
                MethPicSite* mp_dg = alloc_meth_pic(mname, nullptr, nullptr, 0);
                return emit_pic_vcmethod_call(ld_cp_ptr(mp_dg, "meth_pic"), self_o, pos_args,
                    int64_t(1 + pos_args.size()), mp.imm_i64(0, cur_line), true);
            });
            return finalize_call_obj(out_dg, discard_result, dest_pyslot);
        }
        if (BVal r; !kwnames && try_inline_method_call(
                fn_val, self_val, pos_args, depth, discard_result, dest_pyslot, r)) return r;

        seen_side_effect = true; ++unit.fast_ops;
        MethPicSite* mpic = alloc_meth_pic(mname, self_val.exact_tp, fn_val.meth_fn,
                                           fn_val.meth_tp_ver);
        uint16_t r = emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), box_val(self_val),
                                            pos_args, int64_t(1 + pos_args.size()) - kw_n,
                                            kw_vreg(), false);
        emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
        return finalize_call_obj(r, discard_result, dest_pyslot);
    }

    PyObject* kc = fn_val.known_const;
    if (!kwnames && kc) {
        int arity = 0;
        LibmId lid = identify_libm(kc, arity);
        if (lid != LibmId::None && int(full_args.size()) == arity &&
            (can_bail() || (full_args[0].kind == BKind::Scalar &&
                            (arity == 1 || full_args[1].kind == BKind::Scalar)))) {
            uint16_t a0 = to_f64(full_args[0]), z_f = mp.imm_f64(0.0, cur_line);
            auto raise_dom = [&](uint16_t dom) {
                emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain),
                                     "v16_rt_raise_math_domain", dom);
            };
            if (lid == LibmId::Sqrt || lid == LibmId::Log) {
                uint16_t dom = mp.new_label();
                mp.br_fcmp((lid == LibmId::Log) ? CondCode::Le : CondCode::Lt, a0, z_f, dom,
                           cur_line);
                raise_dom(dom);
            }
            if (lid == LibmId::Sqrt || lid == LibmId::Fabs)
                return BVal::make_f64(emit_f64_u1(lid == LibmId::Sqrt, a0));
            if (arity == 1) {
                emit_ssa_rec(SsaOp::CallLibm1F64, ValType::Float64);
                return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid),
                                                  "libm1", {a0}, cur_line));
            }
            uint16_t a1 = to_f64(full_args[1]);
            if (lid == LibmId::Pow) {
                uint16_t dom = mp.new_label(), z_ok = mp.new_label();
                mp.br_fcmp(CondCode::Lt, a0, z_f, dom, cur_line);
                mp.br_fcmp(CondCode::Ne, a0, z_f, z_ok, cur_line);
                mp.br_fcmp(CondCode::Lt, a1, z_f, dom, cur_line);
                mp.mark(z_ok, cur_line);
                raise_dom(dom);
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
            uint16_t fast_d = emit_f64_u1(lid == LibmId::Sqrt, f0);
            ++unit.fast_ops;
            uint16_t out_f = join_vreg(true, fast_d, slow_m, [&] {
                if (!no_observable_mutations) seen_side_effect = true;
                uint16_t r = call_rt_nz(&v16_rt_vectorcall, "v16_rt_vectorcall",
                    {const_pyobj(kc, "libm_fn"), stage_vc_args(full_args.span()),
                     mp.imm_i64(1, cur_line), mp.imm_i64(0, cur_line)}, true);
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
            full_args[0].is_guarded_i64()) {
            uint16_t slow_l = mp.new_label(), done_l = mp.new_label();
            uint16_t out_i = mp.new_vreg(false), out_o = mp.new_vreg(false);
            br_nz(full_args[0].aux_v1, slow_l);
            mov_i64(out_i, full_args[0].vreg); mov_imm(out_o, 0); mp.jmp(done_l, cur_line);
            mp.mark(slow_l, cur_line);
            if (!no_observable_mutations) seen_side_effect = true;
            mov_imm(out_i, 0);
            mov_i64(out_o, keep_in_nursery(
                call_rt_nz(&PyNumber_Long, "PyNumber_Long", {full_args[0].aux_v1}, true)));
            mp.mark(done_l, cur_line);
            ++unit.fast_ops;
            return BVal::make_guarded_i64(out_i, out_o, full_args[0].i64_bound);
        }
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
        if (kc == reinterpret_cast<PyObject*>(&PyBool_Type) && full_args.size() == 1)
            return BVal::make_bool(to_truthy_i64(full_args[0]));

        if (PyCFunction_CheckExact(kc)) {
            auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
            const char* nm = cf->m_ml->ml_name;
            if (full_args.size() == 1 && !std::strcmp(nm, "abs") &&
                full_args[0].kind == BKind::Scalar) {
                if (full_args[0].vt == ValType::Float64)
                    return BVal::make_f64(emit_f64_u1(false, full_args[0].vreg));
                uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false);
                uint16_t ovf_a = can_bail() ? lbl_bail_ovf : mp.new_label();
                mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = x, .target_label = ovf_a, .py_line = cur_line});
                uint16_t d = select_i64(neg, x, cmp_i64(CondCode::Lt, x, mp.imm_i64(0, cur_line)));
                return can_bail() ? BVal::make_i64(d) : finish_i64_unary_ovf(
                    d, ovf_a, &PyNumber_Absolute, "PyNumber_Absolute", full_args[0]);
            }
            if (full_args.size() == 1 && !std::strcmp(nm, "abs") &&
                full_args[0].kind == BKind::GuardedScalar) {
                const BVal& gx = full_args[0];
                if (gx.vt == ValType::Float64) {
                    uint16_t slow_a = mp.new_label();
                    br_nz(gx.aux_v1, slow_a);
                    ++unit.fast_ops;
                    return join_maybe_f64(emit_f64_u1(false, gx.vreg), slow_a, [&] {
                        if (!no_observable_mutations) seen_side_effect = true;
                        return call_rt_nz(&PyNumber_Absolute, "PyNumber_Absolute",
                                          {gx.aux_v1}, true);
                    });
                }
                uint16_t slow_a = mp.new_label(), done_a = mp.new_label();
                uint16_t neg = mp.new_vreg(false);
                uint16_t out_i = mp.new_vreg(false), out_o = mp.new_vreg(false);
                br_nz(gx.aux_v1, slow_a);
                mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = gx.vreg, .target_label = slow_a, .py_line = cur_line});
                mov_i64(out_i, select_i64(neg, gx.vreg,
                                          cmp_i64(CondCode::Lt, gx.vreg, mp.imm_i64(0, cur_line))));
                mov_imm(out_o, 0); mp.jmp(done_a, cur_line);
                mp.mark(slow_a, cur_line);
                if (!no_observable_mutations) seen_side_effect = true;
                mov_imm(out_i, 0);
                mov_i64(out_o, keep_in_nursery(
                    call_rt_nz(&PyNumber_Absolute, "PyNumber_Absolute", {box_val(gx)}, true)));
                mp.mark(done_a, cur_line);
                ++unit.fast_ops;
                return BVal::make_guarded_i64(out_i, out_o);
            }
            if (full_args.size() == 1 && !std::strcmp(nm, "ord")) {
                if (!no_observable_mutations && full_args[0].exact_tp != &PyUnicode_Type &&
                    full_args[0].exact_tp != &PyBytes_Type) seen_side_effect = true;
                ++unit.fast_ops;
                uint16_t r = call_rt_nonneg(&v16_call_ord, "v16_call_ord",
                                            {const_pyobj(kc, "ord"), box_val(full_args[0])});
                return BVal::make_i64(r, false, 0, I64Bound::Fits29);
            }
            if (full_args.size() == 1 && !std::strcmp(nm, "len")) {
                if (full_args[0].kind == BKind::VirtTuple)
                    return BVal::make_i64(mp.imm_i64(full_args[0].agg_n, cur_line), true,
                                          full_args[0].agg_n);
                PyTypeObject* etp = full_args[0].exact_tp;
                if (full_args[0].kind == BKind::PyObj &&
                    (etp == &PyUnicode_Type || etp == &PyDict_Type)) {
                    ++unit.fast_ops;
                    auto* fn_p = (etp == &PyUnicode_Type) ? &v16_call_str_len : &v16_call_dict_len;
                    const char* sym = (etp == &PyUnicode_Type) ? "v16_call_str_len"
                                                               : "v16_call_dict_len";
                    return BVal::make_i64(
                        call_rt_nonneg(fn_p, sym, {full_args[0].vreg}), false, 0, I64Bound::Fits61);
                }
                if (full_args[0].kind == BKind::PyObj &&
                    (etp == &PyList_Type || etp == &PyTuple_Type || etp == &PyBytes_Type ||
                     etp == &PyByteArray_Type ||
                     (rt::get_array_type() && etp == rt::get_array_type()))) {
                    uint16_t v0 = full_args[0].vreg;
                    ++unit.fast_ops;
                    if (full_args[0].proven_list_f64 || can_bail()) {
                        if (!full_args[0].proven_list_f64) emit_guard_type(v0, etp, lbl_bail_type);
                        return BVal::make_i64(mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line),
                                              false, 0, I64Bound::Fits61);
                    }
                    uint16_t slow_ln = mp.new_label();
                    emit_guard_type(v0, etp, slow_ln);
                    return BVal::make_i64(join_vreg(false,
                        mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line), slow_ln, [&] {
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
            const char* nm = cf->m_ml->ml_name;
            const int fl = cf->m_ml->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
            const char* tag = (fl == METH_NOARGS && full_args.empty()) ? "c_wheel_meth_noargs"
                : (fl == METH_O && full_args.size() == 1) ? "c_wheel_meth_o"
                : ((fl == METH_FASTCALL || fl == (METH_FASTCALL | METH_KEYWORDS)) &&
                   full_args.size() <= 16) ? "c_wheel_meth_fastcall" : nullptr;
            if (tag) {
                seen_side_effect = true; keep_py_ref(kc);
                uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "ms") : mp.imm_i64(0, cur_line);
                uint16_t z = mp.imm_i64(0, cur_line);
                uint16_t nv = mp.imm_i64(int64_t(full_args.size()), cur_line);
                uint16_t r = (fl == METH_NOARGS) ? call_rt_nz(cf->m_ml->ml_meth, nm, {ms, z})
                    : (fl == METH_O) ? call_rt_nz(cf->m_ml->ml_meth, nm,
                                                  {ms, box_val(full_args[0])})
                    : (fl == METH_FASTCALL) ? call_rt_nz(cf->m_ml->ml_meth, nm,
                                                         {ms, stage_vc_args(full_args.span()), nv})
                    : call_rt_nz(cf->m_ml->ml_meth, nm,
                                 {ms, stage_vc_args(full_args.span()), nv, z});
                emit_ssa_rec((fl == METH_NOARGS) ? SsaOp::CallCFunctionNoArgs
                    : (fl == METH_O) ? SsaOp::CallCFunctionO : SsaOp::CallVectorcall,
                    ValType::PyObj);
                ++unit.fast_ops; unit.intrinsics.push_back({cur_line, tag, nm});
                return finalize_call_obj(r, discard_result, dest_pyslot);
            }
        }
        if (vectorcallfunc vcf = PyVectorcall_Function(kc);
            vcf && !PyFunction_Check(kc) && full_args.size() <= 16) {
            if (!(no_observable_mutations && kc == reinterpret_cast<PyObject*>(&PyRange_Type)))
                seen_side_effect = true;
            uint16_t r = call_rt_nz(vcf, "wheel_vectorcall",
                {const_pyobj(kc, "wvc"), stage_vc_args(full_args.span()),
                 mp.imm_i64(int64_t(full_args.size()), cur_line), mp.imm_i64(0, cur_line)});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj); ++unit.fast_ops;
            unit.intrinsics.push_back({cur_line, "c_wheel_vectorcall", Py_TYPE(kc)->tp_name});
            auto* ktp = PyType_Check(kc) ? reinterpret_cast<PyTypeObject*>(kc) : nullptr;
            PyTypeObject* rtp = (ktp == &PyRange_Type || ktp == &PyList_Type ||
                                 (ktp && (ktp->tp_flags & Py_TPFLAGS_HEAPTYPE))) ? ktp : nullptr;
            BVal res_v = finalize_call_obj(r, discard_result, dest_pyslot, rtp);
            if (rtp == &PyList_Type && full_args.size() == 1 &&
                full_args[0].exact_tp == &PyRange_Type) res_v.elem_vt = ValType::Int64;
            return res_v;
        }
    }

    if (full_args.size() <= 16) {
        seen_side_effect = true;
        ++unit.generic_fallback_ops;
        uint16_t r = call_rt_nz(&v16_rt_vectorcall, "v16_rt_vectorcall",
            {box_val(fn_val), stage_vc_args(full_args.span()),
             mp.imm_i64(int64_t(full_args.size()) - kw_n, cur_line), kw_vreg()});
        emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
        return finalize_call_obj(r, discard_result, dest_pyslot);
    }
    return BVal::make_null();
}

} // namespace v16::detail
