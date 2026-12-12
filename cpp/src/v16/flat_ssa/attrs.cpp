// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <memory>

#include "ic_recipe.hpp"
#include "swar_object.hpp"

namespace v16::detail {

namespace {
PyTypeObject* resolve_guard_tp(MixedSsaState& st, PyTypeObject* tp, uint32_t exp_ver) {
    PyTypeObject* g = tp ? tp : (st.root_fn ? find_type_by_ver(st.root_fn->func_globals, exp_ver)
                                            : nullptr);
    if (!g && exp_ver != 0u) {
        for (PyObject* wd : st.unit.watched_dicts) {
            if ((g = find_type_by_ver(wd, exp_ver)) != nullptr) break;
        }
    }
    if (g && (g->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        st.keep_py_ref(reinterpret_cast<PyObject*>(g));
    }
    return g;
}

} // namespace

void MixedSsaCompiler::emit_method_unshadowed_guard(uint16_t self_o, uint16_t otp,
                                                    PyTypeObject* guard_cls, PyObject* mname,
                                                    uint16_t slow_lbl) {
    if (guard_cls) {
        if (guard_cls->tp_getattro != PyObject_GenericGetAttr) {
            mp.jmp(slow_lbl, cur_line);
            return;
        }
        if (!(guard_cls->tp_flags & Py_TPFLAGS_MANAGED_DICT) && guard_cls->tp_dictoffset == 0) {
            return;
        }
#if !defined(Py_GIL_DISABLED)
        if (const auto sg = v16::core::inspect_inline_shadow_guard(guard_cls, mname); sg.ok) {
            emit_inline_values_guard(self_o, otp, guard_cls, slow_lbl);
            uint16_t cur_dk = mp.ld_i64(otp, abi::PYHEAPTYPE_CACHED_KEYS_OFF, cur_line);
            mp.br_cmp(CondCode::Ne, cur_dk, ld_cp_ptr(sg.dk_ptr, "ht_cached_keys"), slow_lbl,
                      cur_line);
            if (sg.match_idx >= 0) {
                int32_t off = int32_t(
                    guard_cls->tp_basicsize + abi::PYDICTV_VALUES_OFF + sg.match_idx * 8);
                br_nz(mp.ld_i64(self_o, off, cur_line), slow_lbl);
            } else {
                mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(cur_dk, sg.dk_nentries_off, cur_line),
                              int32_t(sg.nentries), slow_lbl, cur_line);
            }
            return;
        }
#endif
    } else {
        mp.br_cmp(CondCode::Ne, mp.ld_i64(otp, abi::PYTYPE_GETATTRO_OFF, cur_line),
                  ld_cp_ptr(reinterpret_cast<const void*>(&PyObject_GenericGetAttr),
                            "PyObject_GenericGetAttr"),
                  slow_lbl, cur_line);
    }
    br_z(call_rt(&v16_rt_method_unshadowed, "v16_rt_method_unshadowed",
                 {self_o, const_pyobj(mname, "mname")}), slow_lbl);
}

AttrPicSite* MixedSsaCompiler::alloc_attr_pic(PyObject* attr_name, PyTypeObject* seed_tp) {
    auto pic = std::make_unique<AttrPicSite>();
    pic->attr_name = keep_py_ref(attr_name);
    if (seed_tp && seed_tp->tp_version_tag != 0u) {
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
        (void)ic::populate_attr_pic_entry(*pic, 0, seed_tp, false);
    }
    AttrPicSite* raw = pic.get();
    unit.attr_pics.push_back(std::move(pic));
    return raw;
}

MethPicSite* MixedSsaCompiler::alloc_meth_pic(PyObject* meth_name, PyTypeObject* seed_tp,
                                              PyFunctionObject* seed_fn, uint32_t seed_ver) {
    auto pic = std::make_unique<MethPicSite>();
    pic->meth_name = keep_py_ref(meth_name);
    if (seed_tp && seed_fn && seed_ver != 0u &&
        (seed_tp->tp_getattro == PyObject_GenericGetAttr || swar::has_swar_getattro(seed_tp))) {
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
        keep_py_ref(reinterpret_cast<PyObject*>(seed_fn));
        (void)ic::populate_meth_pic_entry(*pic, 0, seed_tp, seed_fn);
    }
    MethPicSite* raw = pic.get();
    unit.meth_pics.push_back(std::move(pic));
    return raw;
}

void MixedSsaCompiler::emit_attr_store_guard(uint16_t py_o, PyTypeObject* tp, uint32_t exp_ver,
                                             bool is_slot, uint16_t fail_lbl) {
    uint16_t otp = emit_guard_tp_ver(py_o, exp_ver, fail_lbl);
    if (!is_slot) emit_inline_values_guard(py_o, otp, tp, fail_lbl);
}

bool MixedSsaCompiler::eval_load_attr_bc(const BVal& obj, PyObject* anm, bool is_meth,
                                         uint8_t raw_op, const v16::core::CoreCodeUnit* cp,
                                         int depth, arena_vec<BVal>& stk) {
    if (obj.known_const && PyModule_Check(obj.known_const)) {
        PyObject* md = PyModule_GetDict(obj.known_const);
        if (md && PyDict_CheckExact(md)) {
            PyObject* mv = nullptr;
            if (WatcherGraph::instance().watched_dict_lookup(md, anm, mv) && mv) {
                unit.watched_dict_keys.push_back({md, anm, mv});
                const BVal cv = load_const_val(mv);
                Py_DECREF(mv);
                return stk.push_back(cv) && (!is_meth || stk.push_back(BVal::make_null()));
            }
            Py_XDECREF(mv);
        }
    }
    if (!is_meth) return stk.push_back(eval_load_attr(obj, anm, raw_op, cp));

    auto push_mtarget = [&](PyFunctionObject* fn, uint32_t ver) {
        BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
        mt.meth_fn = fn; mt.meth_tp_ver = ver;
        return stk.push_back(mt) && stk.push_back(obj);
    };
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        const auto& st = sroa_objs[size_t(obj.sroa_id)];
        if (st.cls->tp_getattro == PyObject_GenericGetAttr && st.schema.index_of(anm) < 0) {
            if (PyObject* mfn = _PyType_Lookup(st.cls, anm); mfn && PyFunction_Check(mfn)) {
                return stk.push_back(BVal::make_obj(const_pyobj(mfn, "sroa_meth"), mfn)) &&
                       stk.push_back(obj);
            }
        }
    }
    rt::IcMethHint mh = (obj.kind == BKind::PyObj) ? rt::read_ic_method(raw_op, cp)
                                                   : rt::IcMethHint{};
    if (obj.kind == BKind::PyObj && obj.exact_tp &&
        (obj.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
        obj.exact_tp->tp_getattro == PyObject_GenericGetAttr) {
        PyObject* mfn_o = _PyType_Lookup(obj.exact_tp, anm);
        auto* mfn = reinterpret_cast<PyFunctionObject*>(mfn_o);
        if (mfn_o && PyFunction_Check(mfn_o) &&
            can_inline_callee(mfn, reinterpret_cast<PyCodeObject*>(mfn->func_code), depth + 1)) {
            if (!(obj.exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) &&
                obj.exact_tp->tp_dictoffset == 0 && (can_bail() || is_root_self(obj))) {
                keep_py_ref(reinterpret_cast<PyObject*>(obj.exact_tp));
                if (can_bail()) emit_guard_type(obj.vreg, obj.exact_tp, lbl_bail_type);
                return stk.push_back(BVal::make_obj(const_pyobj(mfn_o, "heap_meth"), mfn_o)) &&
                       stk.push_back(obj);
            }
            if (PyUnstable_Type_AssignVersionTag(obj.exact_tp) != 0 &&
                obj.exact_tp->tp_version_tag != 0) {
                return push_mtarget(mfn, obj.exact_tp->tp_version_tag);
            }
        }
    }
    return push_mtarget(mh.valid ? mh.fn : nullptr, mh.valid ? mh.tp_ver : 0u);
}

BVal MixedSsaCompiler::eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op,
                                      const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (!anm.empty()) {
            if (const size_t* pit = promoted_self_map.find(anm)) {
                const auto& pf = promoted_self_fields[*pit];
                ++unit.fast_ops;
                return (pf.vt == ValType::Float64) ? BVal::make_f64(pf.vreg)
                     : (pf.vt == ValType::Bool)    ? BVal::make_bool(pf.vreg)
                                                   : BVal::make_i64(pf.vreg);
            }
            if (const BVal* hit = hoisted_self_attrs.find(anm)) { ++unit.fast_ops; return *hit; }
        }
    }
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        const auto& st = sroa_objs[size_t(obj.sroa_id)];
        int fidx = st.schema.index_of(attr_name);
        if (fidx >= 0 && st.init[size_t(fidx)]) return st.fields[size_t(fidx)];
    }

    PyTypeObject* tp = obj.exact_tp;
    AttrLayout lay = tp ? resolve_attr_offset(tp, attr_name) : AttrLayout{};
    if (tp && !lay.found && active_mut_attrs && PyUnicode_Check(attr_name)) {
        const std::string_view anm_sv = rt::py_unicode_sv(attr_name);
        if (!anm_sv.empty() && !active_mut_attrs->contains(anm_sv)) {
            PyObject* cv = _PyType_Lookup(tp, attr_name);
            if (cv && (PyFloat_CheckExact(cv) || is_exact_py_int(cv)) && can_bail() &&
                tp->tp_getattro == PyObject_GenericGetAttr &&
                !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
                emit_guard_type(box_val(obj), tp, lbl_bail_type);
                return load_const_val(cv);
            }
        }
    }

    uint16_t py_o = box_val(obj);
    rt::IcAttrHint ic = rt::read_ic_attr(raw_op, cache_ptr);
    uint32_t exp_ver = ic.valid ? ic.tp_ver : (tp ? tp->tp_version_tag : 0u);
    PyTypeObject* guard_tp = resolve_guard_tp(*this, tp, exp_ver);
    AttrPicSite* pic = alloc_attr_pic(attr_name, guard_tp);
    const int fb_slot = alloc_pyslot();
    ++unit.fast_ops;
    auto call_pic_getattr = [&](uint16_t pv, bool cold) {
        uint16_t fb_addr = mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line);
        return call_rt_nz(&v16_rt_pic_getattr, "v16_rt_pic_getattr", {py_o, pv, fb_addr}, cold);
    };

    const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
#if defined(Py_GIL_DISABLED)
    const bool can_inl_ld = is_slot;
#else
    const bool can_inl_ld = true;
#endif
    if (exp_ver != 0 && can_inl_ld && (ic.valid || lay.found)) {
        PyTypeObject* attr_tp = nullptr;
        ValType attr_evt = ValType::Unknown, unbox_vt = ValType::Unknown;
        if (tp && obj.sample_inst && Py_TYPE(obj.sample_inst) == tp && lay.found) {
            if (PyObject* fv = peek_live_attr_value(obj.sample_inst, lay)) {
                const auto* dp = reinterpret_cast<const void* const*>(
                    reinterpret_cast<const char*>(fv) + abi::PYARRAY_DESCR_OFF);
                if (rt::get_array_type() && Py_TYPE(fv) == rt::get_array_type() &&
                    *dp == rt::get_array_double_descr()) {
                    attr_tp = rt::get_array_type(); attr_evt = ValType::Float64;
                } else if (PyList_CheckExact(fv) && Py_SIZE(fv) > 0) {
                    attr_tp = &PyList_Type; attr_evt = sample_list_elem_vt(fv);
                }
            }
        }
        if (tp && can_bail()) {
            AttrHint ah = infer_class_attr_hint(tp, attr_name);
            if (ah.vt == ValType::Float64 || ah.vt == ValType::Int64) unbox_vt = ah.vt;
            else if (obj.sample_inst && Py_TYPE(obj.sample_inst) == tp && lay.found) {
                if (PyObject* fv = peek_live_attr_value(obj.sample_inst, lay);
                    fv && PyFloat_CheckExact(fv)) unbox_vt = ValType::Float64;
            }
        }

        uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label(), loaded = mp.new_vreg(false);
        uint16_t otp = emit_guard_tp_ver(py_o, exp_ver, slow_lbl);
        (void)otp;
#if !defined(Py_GIL_DISABLED)
        if (!is_slot) {
            uint16_t valid_b = mp.new_vreg(false);
            uint16_t base = guard_tp ? py_o
                : mp.bin_i64(MachOp::AddI64, py_o,
                             mp.ld_i64(otp, abi::PYTYPE_BASICSIZE_OFF, cur_line), cur_line);
            int32_t v_off = int32_t((guard_tp ? guard_tp->tp_basicsize : 0) +
                                    abi::PYDICTV_VALID_OFF);
            mp.emit({.op = MachOp::LoadU8, .dst = valid_b, .lhs = base, .imm32 = v_off,
                     .py_line = cur_line});
            br_z(valid_b, slow_lbl);
        }
#endif
        uint16_t fv = mp.ld_i64(py_o, ic.valid ? ic.byte_offset : lay.offset, cur_line);
        br_z(fv, slow_lbl); mov_i64(loaded, fv); mp.jmp(done_lbl, cur_line);
        mp.mark(slow_lbl, cur_line);
        mov_i64(loaded, call_pic_getattr(ld_cp_ptr(pic, "attr_pic"), true));
        mp.mark(done_lbl, cur_line);

        if (unbox_vt == ValType::Float64) {
            return BVal::make_f64(emit_unbox_f64(mp, loaded, ok_slot, lbl_bail_type, cur_line,
                                                 true));
        }
        if (unbox_vt == ValType::Int64) {
            return BVal::make_i64(emit_unbox_i64(mp, loaded, ok_slot, lbl_bail_type, cur_line));
        }
        return make_borrowed_obj(loaded, attr_tp, attr_evt);
    }

    uint16_t pic_v = ld_cp_ptr(pic, "attr_pic");
#if !defined(Py_GIL_DISABLED)
    uint16_t slow_pic = mp.new_label(), o_ver = mp.new_vreg(false);
    uint16_t e_ver = mp.new_vreg(false), vb16 = mp.new_vreg(false), boff = mp.new_vreg(false);
    uint16_t otp = mp.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, cur_line);
    mp.br_cmp(CondCode::Ne, otp,
              mp.ld_i64(pic_v, int32_t(offsetof(AttrPicSite, fast_i16_tp)), cur_line),
              slow_pic, cur_line);
    mp.emit({.op = MachOp::LoadU32, .dst = o_ver, .lhs = otp, .imm32 = rt::kTpVersionOff,
             .py_line = cur_line});
    mp.emit({.op = MachOp::LoadU32, .dst = e_ver, .lhs = pic_v,
             .imm32 = int32_t(offsetof(AttrPicSite, fast_i16_ver)), .py_line = cur_line});
    mp.br_cmp(CondCode::Ne, o_ver, e_ver, slow_pic, cur_line);
    mp.emit({.op = MachOp::LoadU8, .dst = vb16, .lhs = py_o,
             .imm32 = abi::PYOBJECT_SIZE + abi::PYDICTV_VALID_OFF, .py_line = cur_line});
    br_z(vb16, slow_pic);
    mp.emit({.op = MachOp::LoadS32, .dst = boff, .lhs = pic_v,
             .imm32 = int32_t(offsetof(AttrPicSite, fast_i16_off)), .py_line = cur_line});
    uint16_t fv0 = mp.ld_i64(mp.bin_i64(MachOp::AddI64, py_o, boff, cur_line), 0, cur_line);
    br_z(fv0, slow_pic);
    return make_borrowed_obj(
        join_vreg(false, fv0, slow_pic, [&] { return call_pic_getattr(pic_v, false); }));
#else
    return make_borrowed_obj(call_pic_getattr(pic_v, false));
#endif
}

void MixedSsaCompiler::eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val,
                                       uint8_t raw_op, const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (!anm.empty()) {
            if (const size_t* pit = promoted_self_map.find(anm)) {
                auto& pf = promoted_self_fields[*pit];
                if (val.kind == BKind::Scalar && pf.vt == ValType::Float64) {
                    mov_f64(pf.vreg, to_f64(val)); pf.mutated = true; ++unit.fast_ops; return;
                }
                if (val.kind == BKind::Scalar &&
                    (pf.vt == ValType::Int64 || pf.vt == ValType::Bool) &&
                    (val.vt == ValType::Int64 || val.vt == ValType::Bool)) {
                    mov_i64(pf.vreg, val.vreg); pf.mutated = true; ++unit.fast_ops; return;
                }
                retry_without_self_promote = true;
            }
        }
    }
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        auto& st = sroa_objs[size_t(obj.sroa_id)];
        if (int fidx = st.schema.index_of(attr_name); fidx >= 0) {
            st.fields[size_t(fidx)] = val; st.init[size_t(fidx)] = true; return;
        }
    }
    seen_side_effect = true;
    uint16_t py_o = box_val(obj);
    rt::IcAttrHint ic = rt::read_ic_attr(raw_op, cache_ptr);
    PyTypeObject* tp = obj.exact_tp;
    AttrLayout lay = tp ? resolve_attr_offset(tp, attr_name) : AttrLayout{};
    uint32_t exp_ver = ic.valid ? ic.tp_ver : (tp ? tp->tp_version_tag : 0u);
    PyTypeObject* guard_tp = resolve_guard_tp(*this, tp, exp_ver);
    auto ld_store_pic = [&]() {
        return ld_cp_ptr(alloc_attr_pic(attr_name, guard_tp), "attr_pic_st");
    };

    if (exp_ver != 0 && (ic.valid || (lay.found && lay.can_store))) {
        const bool is_f64 = (val.kind == BKind::Scalar && val.vt == ValType::Float64);
        const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
        int32_t off = ic.valid ? ic.byte_offset : lay.offset;
#if !defined(Py_GIL_DISABLED)
        if (is_f64) {
            uint16_t slow_st = mp.new_label(), fb_set = mp.new_label(), st_done = mp.new_label();
            emit_attr_store_guard(py_o, guard_tp, exp_ver, is_slot, fb_set);
            uint16_t cur_f = mp.ld_i64(py_o, off, cur_line);
            br_z(cur_f, is_slot ? slow_st : fb_set);
            emit_guard_type(cur_f, &PyFloat_Type, slow_st, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(cur_f, slow_st);
            mp.st_f64(cur_f, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreSlotFloatInplace, ValType::Unknown);
            ++unit.fast_ops;
            mp.jmp(st_done, cur_line);
            mp.mark(slow_st, cur_line);
            uint16_t fbits = bitcast_f64_i64(val.vreg);
            (void)call_rt_nz(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                             {py_o, mp.imm_i64(off, cur_line), fbits}, true);
            mp.jmp(st_done, cur_line);
            mp.mark(fb_set, cur_line);
            (void)call_rt_nz(&v16_rt_pic_setattr_f64, "v16_rt_pic_setattr_f64",
                             {py_o, ld_store_pic(), bitcast_f64_i64(val.vreg)}, true);
            mp.mark(st_done, cur_line);
            return;
        }
#endif
#if defined(Py_GIL_DISABLED)
        const bool can_inl_obj = !is_f64 && is_slot;
#else
        const bool can_inl_obj = !is_f64;
#endif
        if (can_inl_obj) {
            uint16_t fb_i = mp.new_label(), done_i = mp.new_label();
            emit_attr_store_guard(py_o, guard_tp, exp_ver, is_slot, fb_i);
            uint16_t cur_v = mp.ld_i64(py_o, off, cur_line);
            br_z(cur_v, fb_i);
            uint16_t boxed_i = box_val(val);
            if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool)) {
                emit_inline_incref(boxed_i);
            }
            mp.st_i64(py_o, off, boxed_i, cur_line);
            emit_inline_decref(cur_v); ++unit.fast_ops;
            mp.jmp(done_i, cur_line);
            mp.mark(fb_i, cur_line);
            if (val.kind == BKind::Scalar && val.vt == ValType::Int64) {
                (void)call_rt_nz(&v16_rt_pic_setattr_i64, "v16_rt_pic_setattr_i64",
                                 {py_o, ld_store_pic(), val.vreg}, true);
            } else {
                uint16_t fb_v = (val.kind == BKind::PyObj) ? val.vreg : box_val(val);
                (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr",
                                 {py_o, ld_store_pic(), fb_v}, true);
            }
            mp.mark(done_i, cur_line);
            return;
        }
    }
    uint16_t pic_sv = ld_store_pic();
    ++unit.fast_ops;
    if (val.kind == BKind::Scalar && val.vt == ValType::Float64) {
        (void)call_rt_nz(&v16_rt_pic_setattr_f64, "v16_rt_pic_setattr_f64",
                         {py_o, pic_sv, bitcast_f64_i64(val.vreg)});
    } else if (val.kind == BKind::Scalar && val.vt == ValType::Int64) {
        (void)call_rt_nz(&v16_rt_pic_setattr_i64, "v16_rt_pic_setattr_i64",
                         {py_o, pic_sv, val.vreg});
    } else {
        (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr", {py_o, pic_sv, box_val(val)});
    }
}

} // namespace v16::detail
