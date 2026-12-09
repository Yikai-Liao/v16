// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

namespace v16::detail {

uint16_t MixedSsaCompiler::stage_qwords_to_vc(std::span<const uint16_t> words) {
    uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
    for (size_t i = 0; i < words.size(); ++i) mp.st_i64(stg, int32_t(i * 8), words[i], cur_line);
    return stg;
}

uint16_t MixedSsaCompiler::stage_vc_args(std::span<const BVal> args) {
    std::array<uint16_t, 16> ba{};
    for (size_t i = 0; i < args.size(); ++i) ba[i] = box_val(args[i]);
    return stage_qwords_to_vc({ba.data(), args.size()});
}

void MixedSsaCompiler::emit_cold_raise_void(void* fn_ptr, const char* sym, uint16_t err_lbl) {
    uint16_t ok_lbl = mp.new_label();
    mp.jmp(ok_lbl, cur_line);
    mp.mark(err_lbl, cur_line);
    emit_c_call(mp, MachOp::CallConstPtrI64, fn_ptr, sym, {}, cur_line, true);
    mp.jmp(lbl_callee_exc, cur_line);
    mp.mark(ok_lbl, cur_line);
}

uint16_t MixedSsaCompiler::box_val_impl(const BVal& v, bool nursery) {
    auto own_or_n = [&](uint16_t r) { return nursery ? keep_in_nursery(r) : r; };
    if (v.kind == BKind::PyObj) return nursery ? v.vreg : emit_inline_incref(v.vreg);
    if (v.kind == BKind::GuardedScalar) {
        if (v.aux_v2 != kInvalidVReg) return nursery ? v.aux_v2 : emit_inline_incref(v.aux_v2);
        uint16_t has_o = mp.new_label();
        br_nz(v.aux_v1, has_o);
        BVal sc = (v.vt == ValType::Float64) ? BVal::make_f64(v.vreg)
                                             : BVal::make_i64(v.vreg, false, 0, v.i64_bound);
        return join_vreg(false, box_val_impl(sc, nursery), has_o,
                         [&] { return nursery ? v.aux_v1 : emit_inline_incref(v.aux_v1); });
    }
    if (v.kind == BKind::Scalar) {
        if (v.vt == ValType::Bool) {
            emit_ssa_rec(SsaOp::BoxBool, ValType::PyObj);
            return select_i64(const_pyobj(Py_True, "Py_True"),
                              const_pyobj(Py_False, "Py_False"), v.vreg);
        }
        if (v.vt == ValType::Int64) {
            if (v.has_ci && v.ci >= rt::SMALL_INT_MIN && v.ci <= rt::SMALL_INT_MAX) {
                uint16_t c =
                    const_pyobj(rt::fast_small_int_table()[v.ci - rt::SMALL_INT_MIN], "si");
                return nursery ? c : emit_inline_incref(c);
            }
            emit_ssa_rec(SsaOp::BoxInt64, ValType::PyObj);
            uint16_t adj = mp.add_imm(v.vreg, int32_t(-rt::SMALL_INT_MIN), cur_line);
            uint16_t slow_bi = mp.new_label();
            mp.br_cmp(CondCode::Uge, adj, mp.imm_i64(rt::SMALL_INT_COUNT, cur_line), slow_bi,
                      cur_line);
            uint16_t tbl_p = ld_cp_ptr(rt::fast_small_int_table(), "small_int_tbl");
            uint16_t off = mp.bin_i64(MachOp::ShlI64, adj, mp.imm_i64(3, cur_line), cur_line);
            uint16_t hit = mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl_p, off, cur_line), 0, cur_line);
            return join_vreg(false, nursery ? hit : emit_inline_incref(hit), slow_bi, [&] {
                return own_or_n(call_rt_nz(&v16_rt_box_i64, "v16_rt_box_i64", {v.vreg}, true));
            });
        }
        if (v.vt == ValType::Float64) {
            emit_ssa_rec(SsaOp::BoxFloat64, ValType::PyObj);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
                reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {v.vreg},
                cur_line);
            br_z(r, lbl_callee_exc);
            return own_or_n(r);
        }
    }
    if (v.kind == BKind::VirtTuple) {
        std::array<uint16_t, 8> bx{};
        for (uint8_t i = 0; i < v.agg_n; ++i) bx[i] = box_val_impl(tuple_elem(v, i), true);
        if (v.agg_n == 2)
            return own_or_n(call_rt_nz(&v16_rt_tuple2, "v16_rt_tuple2", {bx[0], bx[1]}));
        uint16_t stg = stage_qwords_to_vc({bx.data(), v.agg_n});
        return own_or_n(call_rt_nz(&v16_rt_build_tuple, "v16_rt_build_tuple",
                                   {stg, mp.imm_i64(v.agg_n, cur_line)}));
    }
    if (v.kind == BKind::VirtSlice) {
        uint16_t none_o = const_pyobj(Py_None, "None");
        auto part = [&](int i) {
            return ((v.slice_mask >> i) & 1u) ? none_o
                : (v.agg_vt[size_t(i)] == ValType::PyObj) ? v.agg_v[size_t(i)]
                : box_val_impl(BVal::make_i64(v.agg_v[size_t(i)]), true);
        };
        return own_or_n(call_rt_nz(&v16_rt_build_slice, "v16_rt_build_slice",
            {part(0), part(1), (v.agg_n == 3) ? part(2) : mp.imm_i64(0, cur_line)}));
    }
    if (v.kind == BKind::ListSliceView)
        return own_or_n(call_rt_nz(&v16_rt_eval_slice_view, "v16_rt_eval_slice_view",
            {v.vreg, v.agg_v[0], v.agg_v[1], v.agg_v[2], mp.imm_i64(v.slice_mask, cur_line)}));
    if (v.kind == BKind::VirtStruct && v.sroa_id >= 0 && v.sroa_id < int(sroa_objs.size())) {
        auto& st = sroa_objs[size_t(v.sroa_id)];
        if (nursery) {
            st.escaped = retry_without_sroa = true;
            return const_pyobj(Py_None, "None");
        }
        const int nf = st.schema.num_fields;
        std::array<uint16_t, 8> fobjs{};
        for (int i = 0; i < nf; ++i)
            fobjs[size_t(i)] = st.init[size_t(i)] ? box_val_impl(st.fields[size_t(i)], true)
                                                  : const_pyobj(Py_None, "None");
        PyObject* nm_tup = PyTuple_New(nf);
        for (int i = 0; i < nf; ++i)
            PyTuple_SET_ITEM(nm_tup, i, Py_NewRef(st.schema.names[size_t(i)]));
        keep_py_ref(nm_tup); Py_DECREF(nm_tup);
        uint16_t nm_p = ld_cp_ptr(reinterpret_cast<PyTupleObject*>(nm_tup)->ob_item, "sroa_names");
        uint16_t stg = stage_qwords_to_vc({fobjs.data(), size_t(nf)});
        return call_rt_nz(&v16_rt_new_heap_instance, "v16_rt_new_heap_instance",
            {const_pyobj(reinterpret_cast<PyObject*>(st.cls), st.cls->tp_name), nm_p, stg,
             mp.imm_i64(nf, cur_line)});
    }
    return const_pyobj(Py_None, "None");
}

uint16_t MixedSsaCompiler::to_f64(const BVal& v) {
    auto cvt = [&](uint16_t iv) {
        uint16_t d = mp.new_vreg(true);
        emit_u1(MachOp::CvtI64ToF64, d, iv);
        return d;
    };
    if (v.kind == BKind::Scalar) {
        if (v.vt == ValType::Float64) return v.vreg;
        emit_ssa_rec(SsaOp::IntToFloat, ValType::Float64);
        return cvt(v.vreg);
    }
    if (!can_bail()) {
        emitted_forbidden_bail = retry_with_boxed_joins = true;
        return mp.imm_f64(0.0, cur_line);
    }
    if (v.kind == BKind::GuardedScalar) {
        uint16_t slow = mp.new_label();
        br_nz(v.aux_v1, slow);
        return join_vreg(true, (v.vt == ValType::Float64) ? v.vreg : cvt(v.vreg), slow, [&] {
            return emit_unbox_f64(mp, v.aux_v1, ok_slot, lbl_bail_type, cur_line, true);
        });
    }
    return emit_unbox_f64(mp, box_val(v), ok_slot, lbl_bail_type, cur_line, true);
}

uint16_t MixedSsaCompiler::to_f64_ic_safe(const BVal& v) {
    if (v.kind == BKind::Scalar || can_bail()) return to_f64(v);
    auto cold_to_f64 = [&](uint16_t py_o) {
        uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
        uint16_t ds = emit_c_call(mp, MachOp::CallConstPtrF64,
            reinterpret_cast<void*>(&v16_rt_py_to_f64), "v16_rt_py_to_f64", {py_o, ok_p},
            cur_line, true);
        br_z(mp.ld_i64(ok_p, 0, cur_line), lbl_callee_exc);
        return ds;
    };
    uint16_t slow = mp.new_label();
    if (v.kind == BKind::GuardedScalar) {
        br_nz(v.aux_v1, slow);
        uint16_t ff = (v.vt == ValType::Float64) ? v.vreg : mp.new_vreg(true);
        if (v.vt != ValType::Float64) emit_u1(MachOp::CvtI64ToF64, ff, v.vreg);
        return join_vreg(true, ff, slow, [&] { return cold_to_f64(v.aux_v1); });
    }
    uint16_t py = box_val(v);
    emit_guard_type(py, &PyFloat_Type, slow, "PyFloat_Type");
    return join_vreg(true, mp.ld_f64(py, abi::PYFLOAT_FVAL_OFF, cur_line), slow,
                     [&] { return cold_to_f64(py); });
}

uint16_t MixedSsaCompiler::to_i64(const BVal& v) {
    if (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) return v.vreg;
    if (!can_bail()) {
        emitted_forbidden_bail = retry_with_boxed_joins = true;
        return mp.imm_i64(0, cur_line);
    }
    if (v.is_guarded_i64()) {
        uint16_t slow = mp.new_label();
        br_nz(v.aux_v1, slow);
        return join_vreg(false, v.vreg, slow, [&] {
            return emit_unbox_i64(mp, v.aux_v1, ok_slot, lbl_bail_type, cur_line);
        });
    }
    return emit_unbox_i64(mp, box_val(v), ok_slot, lbl_bail_type, cur_line);
}

uint16_t MixedSsaCompiler::to_truthy_i64(const BVal& v) {
    auto nz = [&](ValType vt, uint16_t r) {
        return (vt == ValType::Int64) ? cmp_i64(CondCode::Ne, r, mp.imm_i64(0, cur_line))
                                      : cmp_f64(CondCode::Ne, r, mp.imm_f64(0.0, cur_line));
    };
    if (v.kind == BKind::Scalar) return (v.vt == ValType::Bool) ? v.vreg : nz(v.vt, v.vreg);
    if (v.kind == BKind::GuardedScalar) {
        uint16_t slow_g = mp.new_label();
        br_nz(v.aux_v1, slow_g);
        return join_vreg(false, nz(v.vt, v.vreg), slow_g, [&] {
            if (!no_observable_mutations) seen_side_effect = true;
            return call_rt_nonneg(&v16_rt_truthy, "v16_rt_truthy", {v.aux_v1}, true);
        });
    }
    if (v.kind == BKind::VirtTuple) return mp.imm_i64(v.agg_n > 0 ? 1 : 0, cur_line);
    if (v.kind == BKind::VirtStruct) return mp.imm_i64(1, cur_line);
    uint16_t py = (v.kind == BKind::PyObj) ? v.vreg : box_val(v), out_b = mp.new_vreg(false);
    uint16_t check_f = mp.new_label(), is_fn = mp.new_label();
    uint16_t slow_t = mp.new_label(), done_t = mp.new_label();
    mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_True, "Py_True"), check_f, cur_line);
    mov_imm(out_b, 1); mp.jmp(done_t, cur_line);
    mp.mark(check_f, cur_line);
    mp.br_cmp(CondCode::Eq, py, const_pyobj(Py_False, "Py_False"), is_fn, cur_line);
    mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_None, "None"), slow_t, cur_line);
    mp.mark(is_fn, cur_line);
    mov_imm(out_b, 0); mp.jmp(done_t, cur_line);
    mp.mark(slow_t, cur_line);
    if (!no_observable_mutations && !(v.proven_list_f64 && v.exact_tp == &PyList_Type))
        seen_side_effect = true;
    mov_i64(out_b, call_rt_nonneg(&v16_rt_truthy, "v16_rt_truthy", {py}, true));
    mp.mark(done_t, cur_line);
    return out_b;
}

BVal MixedSsaCompiler::load_const_val(PyObject* c) {
    if (PyBool_Check(c)) {
        int64_t bv = (c == Py_True) ? 1 : 0;
        return BVal::make_bool(mp.imm_i64(bv, cur_line), true, bv);
    }
    if (PyLong_CheckExact(c)) {
        int ov = 0;
        long long iv = PyLong_AsLongLongAndOverflow(c, &ov);
        if (!ov) return BVal::make_i64(mp.imm_i64(int64_t(iv), cur_line), true, int64_t(iv));
    }
    if (PyFloat_CheckExact(c)) {
        double dv = PyFloat_AS_DOUBLE(c);
        return BVal::make_f64(mp.imm_f64(dv, cur_line), true, dv);
    }
    return BVal::make_obj(const_pyobj(c, "const"), c, Py_TYPE(c));
}

MixedSsaCompiler::Checkpoint MixedSsaCompiler::save_ckpt() const {
    const auto* ins = unit.inspect_data.get();
    return {mp.insts.size(), mp.const_pool.size(), ins ? ins->ssa_insts.size() : 0u,
            ins ? ins->ssa_dump.size() : 0u, unit.intrinsics.size(),
            ins ? ins->missed_opts.size() : 0u, unit.owned_py_refs.size(), sroa_objs.size(),
            unit.attr_pics.size(), unit.meth_pics.size(), unit.watched_dicts.size(),
            unit.watched_dict_keys.size(), unit.watched_funcs.size(), mp.num_vregs, mp.num_labels,
            num_pyslots, seen_side_effect};
}

void MixedSsaCompiler::restore_ckpt(const Checkpoint& c) {
    (void)mp.insts.resize(c.insts_n);
    (void)mp.const_pool.resize(c.cp_n);
    mp.num_vregs = c.nv;
    (void)mp.vreg_is_float.resize(c.nv);
    mp.num_labels = c.nl;
    num_pyslots = c.nps;
    mp.truncate_slot_array(pyslot_arr, uint32_t(c.nps));
    seen_side_effect = c.se;
    (void)sroa_objs.resize(c.sroa_n);
    unit.attr_pics.resize(c.apic_n);
    unit.meth_pics.resize(c.mpic_n);
    unit.watched_dicts.resize(c.wd_n);
    unit.watched_dict_keys.resize(c.wdk_n);
    unit.watched_funcs.resize(c.wf_n);
    if (unit.inspect_data) {
        unit.inspect_data->ssa_insts.resize(c.ssa_n);
        unit.inspect_data->ssa_dump.resize(c.dump_n);
        unit.inspect_data->missed_opts.resize(c.miss_n);
    }
    unit.intrinsics.resize(c.intr_n);
    while (unit.owned_py_refs.size() > c.refs_n) {
        Py_XDECREF(unit.owned_py_refs.back());
        unit.owned_py_refs.pop_back();
    }
}

void MixedSsaCompiler::store_to_home(const LocalHome& h, const BVal& v) {
    auto clear_gslot = [&](int ps) {
        uint16_t old_o = load_pyslot(ps), skip = mp.new_label();
        br_z(old_o, skip);
        mp.st_i64(mp.slot_addr(pyslot_arr, uint32_t(ps), cur_line), 0, mp.imm_i64(0, cur_line),
                  cur_line);
        (void)keep_in_nursery(old_o);
        mp.mark(skip, cur_line);
    };
    if (h.kind == HomeKind::BorrowedObj) {
        if (uint16_t pv = box_val(v); pv != h.vreg) mov_i64(h.vreg, pv);
    } else if (h.kind == HomeKind::Int64) mov_i64(h.vreg, to_i64(v));
    else if (h.kind == HomeKind::Float64) mov_f64(h.vreg, to_f64(v));
    else if (h.kind == HomeKind::Bool) mov_i64(h.vreg, to_truthy_i64(v));
    else if (h.kind == HomeKind::GuardedInt64) {
        if (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) {
            mov_i64(h.vreg, v.vreg);
            clear_gslot(h.pyslot);
        } else if (v.is_guarded_i64()) {
            uint16_t has_o = mp.new_label(), done = mp.new_label();
            br_nz(v.aux_v1, has_o);
            mov_i64(h.vreg, v.vreg);
            clear_gslot(h.pyslot);
            mp.jmp(done, cur_line);
            mp.mark(has_o, cur_line);
            store_pyslot(h.pyslot, v.aux_v1);
            mp.mark(done, cur_line);
        } else {
            uint16_t py = box_val(v), slow = mp.new_label(), done = mp.new_label();
            mov_i64(h.vreg, emit_try_unbox_1digit_i64(py, slow));
            clear_gslot(h.pyslot);
            mp.jmp(done, cur_line);
            mp.mark(slow, cur_line);
            store_pyslot(h.pyslot, py);
            mp.mark(done, cur_line);
        }
    } else if (h.kind == HomeKind::GuardedFloat64) {
        if (v.kind == BKind::Scalar && v.vt == ValType::Float64) {
            mov_f64(h.vreg, v.vreg);
            clear_gslot(h.pyslot);
        } else if (v.is_guarded_f64()) {
            uint16_t has_o = mp.new_label(), done = mp.new_label();
            br_nz(v.aux_v1, has_o);
            mov_f64(h.vreg, v.vreg);
            clear_gslot(h.pyslot);
            mp.jmp(done, cur_line);
            mp.mark(has_o, cur_line);
            store_pyslot(h.pyslot, v.aux_v1);
            mp.mark(done, cur_line);
        } else {
            uint16_t py = box_val(v), slow = mp.new_label(), done = mp.new_label();
            emit_guard_type(py, &PyFloat_Type, slow, "PyFloat_Type");
            mov_f64(h.vreg, mp.ld_f64(py, abi::PYFLOAT_FVAL_OFF, cur_line));
            clear_gslot(h.pyslot);
            mp.jmp(done, cur_line);
            mp.mark(slow, cur_line);
            store_pyslot(h.pyslot, py);
            mp.mark(done, cur_line);
        }
    } else if (h.kind == HomeKind::PySlot) store_pyslot(h.pyslot, box_val(v));
}

BVal MixedSsaCompiler::load_from_home(const LocalHome& h) {
    if (h.kind == HomeKind::Int64) return BVal::make_i64(h.vreg, false, 0, h.i64_bound);
    if (h.kind == HomeKind::Float64) return BVal::make_f64(h.vreg);
    if (h.kind == HomeKind::Bool) return BVal::make_bool(h.vreg);
    if (h.kind == HomeKind::GuardedInt64)
        return BVal::make_guarded_i64(h.vreg, load_pyslot(h.pyslot), h.i64_bound);
    if (h.kind == HomeKind::GuardedFloat64)
        return BVal::make_maybe_f64(h.vreg, load_pyslot(h.pyslot));
    uint16_t v = (h.kind == HomeKind::BorrowedObj) ? h.vreg : load_pyslot(h.pyslot);
    PyObject* kc = (h.kind == HomeKind::BorrowedObj) ? h.known_const : nullptr;
    BVal b = BVal::make_obj(v, kc, h.exact_tp, h.elem_vt, h.sample_inst, true);
    b.proven_list_f64 = h.proven_list_f64;
    b.elem_tp = h.elem_tp;
    b.poly_id = h.poly_id;
    b.elem_poly_id = h.elem_poly_id;
    return b;
}

bool MixedSsaCompiler::init_frame_homes(FrameEnv& f, std::span<const LocalHome> root_homes, int d) {
    LocalMask any_join_live{};
    for (Py_ssize_t pc = 0; pc < f.code_len; ++pc) {
        if (f.cfg.is_join(pc)) any_join_live.or_with(f.cfg.live_in[size_t(pc)]);
    }

    auto init_join_home = [&](LocalHome& dst, LocalHome lh) {
        if (force_box_joins) {
            if (f.nlocals <= 32 && lh.kind == HomeKind::Int64) lh.kind = HomeKind::GuardedInt64;
            else if (f.nlocals <= 32 && lh.kind == HomeKind::Float64)
                lh.kind = HomeKind::GuardedFloat64;
            else lh = LocalHome{.kind = HomeKind::PySlot};
        }
        if (lh.kind == HomeKind::Int64 || lh.kind == HomeKind::Bool ||
            lh.kind == HomeKind::BorrowedObj) {
            dst = lh;
            dst.vreg = mp.new_vreg(false);
            mov_imm(dst.vreg, 0);
        } else if (lh.kind == HomeKind::Float64) {
            dst = lh;
            dst.vreg = mp.new_vreg(true);
            mov_f64(dst.vreg, mp.imm_f64(0.0, cur_line));
        } else if (lh.kind == HomeKind::GuardedInt64 || lh.kind == HomeKind::GuardedFloat64) {
            const bool is_f = (lh.kind == HomeKind::GuardedFloat64);
            dst = lh;
            dst.vreg = mp.new_vreg(is_f);
            dst.pyslot = alloc_pyslot();
            if (is_f) mov_f64(dst.vreg, mp.imm_f64(0.0, cur_line));
            else mov_imm(dst.vreg, 0);
        } else {
            dst = lh;
            dst.kind = HomeKind::PySlot;
            dst.pyslot = alloc_pyslot();
        }
    };
    auto build_attr_sc_map = [&](bool with_hoisted) {
        ArenaHashMap<std::string_view, ValType> m(arena);
        promoted_self_map.for_each([&](const std::string_view& k, const size_t& idx) {
            (void)m.insert(k, promoted_self_fields[idx].vt);
        });
        if (with_hoisted) {
            hoisted_self_attrs.for_each([&](const std::string_view& k, const BVal& v) {
                if (v.kind == BKind::Scalar) (void)m.insert(k, v.vt);
            });
        }
        return m;
    };

    auto infer_arr_evt = [](PyTypeObject* tp, PyObject* si, ValType cur) noexcept {
        if (cur != ValType::Unknown || !si || !rt::get_array_type() ||
            tp != rt::get_array_type() || Py_TYPE(si) != tp) return cur;
        const void* dp = *reinterpret_cast<const void* const*>(
            reinterpret_cast<const char*>(si) + abi::PYARRAY_DESCR_OFF);
        const auto ad = core::lookup_array_descr(dp);
        if (!ad.descr || ad.is_u64) return cur;
        return ad.is_float ? ValType::Float64 : ValType::Int64;
    };

    if (!f.homes.resize(static_cast<size_t>(f.nlocals))) return false;
    if (d == 0) {
        const size_t n_rh = std::min<size_t>(root_homes.size(), size_t(f.nlocals));
        for (size_t i = 0; i < n_rh; ++i) {
            f.homes[i] = root_homes[i];
            f.homes[i].elem_vt =
                infer_arr_evt(f.homes[i].exact_tp, f.homes[i].sample_inst, f.homes[i].elem_vt);
        }
        auto attr_sc_map = build_attr_sc_map(true);
        const ArenaVec<LocalHome> inf_h = infer_all_local_homes(
            arena, f.fn, f.co, f.homes.span().subspan(0, n_rh), &attr_sc_map, &hoisted_self_attrs);
        if (arena.oom() || inf_h.size() < size_t(f.nlocals)) return false;
        for (int k = int(n_rh); k < f.nlocals; ++k) {
            if (any_join_live.test(k)) init_join_home(f.homes[size_t(k)], inf_h[size_t(k)]);
        }
    } else {
        ArenaVec<LocalHome> inf_cached(arena);
        bool inf_computed = false;
        for (int k = 0; k < f.nlocals; ++k) {
            if (!any_join_live.test(k)) continue;
            if (k < int(f.init_args.size()) && f.init_args[size_t(k)].kind == BKind::VirtStruct) {
                continue;
            }
            if (k < int(f.init_args.size()) && !f.cfg.is_def(k)) {
                const BVal& ia = f.init_args[size_t(k)];
                LocalHome& hk = f.homes[size_t(k)];
                if (ia.kind == BKind::Scalar) {
                    hk.kind = scalar_home(ia.vt);
                    hk.vreg = mp.new_vreg(ia.vt == ValType::Float64);
                    hk.i64_bound = ia.i64_bound;
                    continue;
                }
                if (ia.kind == BKind::PyObj) {
                    init_borrowed_home(hk, ia);
                    hk.elem_vt = infer_arr_evt(hk.exact_tp, hk.sample_inst, hk.elem_vt);
                    continue;
                }
            }
            LocalHome lh{};
            if (!force_box_joins) {
                if (!inf_computed) {
                    ArenaVec<LocalHome> arg_h(arena);
                    if (!arg_h.resize(f.init_args.size())) return false;
                    for (size_t j = 0; j < f.init_args.size(); ++j) {
                        const auto& ia = f.init_args[j];
                        if (ia.kind == BKind::Scalar) {
                            arg_h[j].kind = scalar_home(ia.vt);
                        } else if (ia.kind == BKind::PyObj) {
                            arg_h[j].kind = HomeKind::BorrowedObj;
                            arg_h[j].exact_tp = ia.exact_tp;
                            arg_h[j].sample_inst = ia.sample_inst;
                            arg_h[j].elem_vt =
                                infer_arr_evt(ia.exact_tp, ia.sample_inst, ia.elem_vt);
                            arg_h[j].proven_list_f64 = ia.proven_list_f64;
                        }
                    }
                    auto attr_sc_map = build_attr_sc_map(false);
                    inf_cached = infer_all_local_homes(
                        arena, f.fn, f.co, arg_h.span(), &attr_sc_map, nullptr);
                    inf_computed = true;
                    if (arena.oom()) return false;
                }
                if (size_t(k) < inf_cached.size()) lh = inf_cached[size_t(k)];
            }
            init_join_home(f.homes[size_t(k)], lh);
        }
    }
    if (!f.cur_locals.resize(static_cast<size_t>(f.nlocals)) ||
        !f.local_valid.resize_zeroed(size_t(f.nlocals)) ||
        !f.pyslot_synced.resize_zeroed(size_t(f.nlocals)) || arena.oom()) {
        return false;
    }
    for (size_t i = 0; i < f.init_args.size() && i < size_t(f.nlocals); ++i) {
        f.cur_locals[i] = f.init_args[i];
        f.cur_locals[i].elem_vt = infer_arr_evt(
            f.cur_locals[i].exact_tp, f.cur_locals[i].sample_inst, f.cur_locals[i].elem_vt);
        f.local_valid[i] = 1;
        if (d > 0 && f.homes[i].kind != HomeKind::None)
            store_to_home(f.homes[i], f.cur_locals[i]);
        if (f.homes[i].kind == HomeKind::PySlot) f.pyslot_synced[i] = 1;
    }
    if (!f.pc_lbl.resize(f.pc_slots, kInvalidVReg) || !f.join_stack_idx.resize_zeroed(f.pc_slots))
        return false;
    for (Py_ssize_t pc = 0; pc < f.code_len; ++pc) {
        if (f.cfg.is_join(pc)) f.pc_lbl[size_t(pc)] = mp.new_label();
    }
    return true;
}

bool MixedSsaCompiler::sync_to_join(FrameEnv& f, Py_ssize_t tpc) {
    if (f.pending_anon_list1_n > 0) return false;
    if (tpc < 0 || tpc > f.code_len) return false;
    for (int k = 0; k < f.nlocals; ++k) {
        if (f.cfg.is_live(tpc, k) && f.local_valid[size_t(k)] &&
            f.homes[size_t(k)].kind != HomeKind::None) {
            if (f.homes[size_t(k)].kind == HomeKind::PySlot && f.pyslot_synced[size_t(k)]) continue;
            store_to_home(f.homes[size_t(k)], f.cur_locals[size_t(k)]);
            if (f.homes[size_t(k)].kind == HomeKind::PySlot) f.pyslot_synced[size_t(k)] = 1;
        }
    }
    JoinStackSlice& sl = f.join_stack_idx[size_t(tpc)];
    if (!sl.valid) {
        const uint32_t base_off = uint32_t(f.join_stack_pool.size());
        const size_t n = f.stk.size();
        if (n > 0xFFFFu) return false;
        for (size_t d = 0; d < n; ++d) {
            JoinStackSlot slot{};
            const BVal& sv = f.stk[d];
            if (sv.kind == BKind::RangeIter || sv.kind == BKind::ListIter ||
                sv.kind == BKind::GenIter ||
                sv.kind == BKind::IterPad || sv.kind == BKind::NullMarker || sv.kind == BKind::MethodTarget) {
                slot.passthrough = true;
                slot.tmpl = sv;
            } else if (!force_box_joins && sv.kind == BKind::Scalar) {
                slot.home.kind = (sv.vt == ValType::Float64) ? HomeKind::Float64 : (sv.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                slot.home.vreg = mp.new_vreg(sv.vt == ValType::Float64);
                store_to_home(slot.home, sv);
            } else {
                slot.home.kind = HomeKind::PySlot;
                slot.home.pyslot = alloc_pyslot();
                store_to_home(slot.home, sv);
            }
            if (!f.join_stack_pool.push_back(slot)) return false;
        }
        sl = {base_off, uint16_t(n), 1u};
        return true;
    }
    if (sl.count != f.stk.size()) return false;
    for (size_t d = 0; d < f.stk.size(); ++d) {
        const JoinStackSlot& js = f.join_stack_pool[sl.offset + d];
        if (js.passthrough) continue;
        if (js.home.kind != HomeKind::PySlot && f.stk[d].kind != BKind::Scalar) {
            retry_with_boxed_joins = true;
            return false;
        }
        if ((js.home.kind == HomeKind::Int64 && f.stk[d].kind == BKind::Scalar && f.stk[d].vt == ValType::Float64) ||
            (js.home.kind == HomeKind::Float64 && f.stk[d].kind == BKind::Scalar && f.stk[d].vt != ValType::Float64)) {
            retry_with_boxed_joins = true;
            return false;
        }
        store_to_home(js.home, f.stk[d]);
    }
    return true;
}

bool MixedSsaCompiler::enter_join_block(FrameEnv& f, Py_ssize_t pc) {
    if (!f.dead && !sync_to_join(f, pc)) return false;
    mp.mark(f.pc_lbl[size_t(pc)], cur_line);
    const JoinStackSlice& sl = f.join_stack_idx[size_t(pc)];
    if (!sl.valid) return false;
    f.stk.clear();
    for (size_t d = 0; d < sl.count; ++d) {
        const JoinStackSlot& js = f.join_stack_pool[sl.offset + d];
        if (!f.stk.push_back(js.passthrough ? js.tmpl : load_from_home(js.home))) return false;
    }
    for (int k = 0; k < f.nlocals; ++k) {
        if (f.cfg.is_live(pc, k)) {
            if (f.homes[size_t(k)].kind == HomeKind::None) return false;
            f.cur_locals[size_t(k)] = load_from_home(f.homes[size_t(k)]);
            f.local_valid[size_t(k)] = 1;
            f.pyslot_synced[size_t(k)] = (f.homes[size_t(k)].kind == HomeKind::PySlot) ? 1u : 0u;
        } else {
            f.local_valid[size_t(k)] = 0;
            f.pyslot_synced[size_t(k)] = 0;
        }
    }
    if (f.cfg.is_loop_header(pc)) {
        if (!no_observable_mutations && f.loop_hdr_has_side_effect[size_t(pc)]) seen_side_effect = true;
        f.hdr_se_at_entry[size_t(pc)] = seen_side_effect ? 1u : 0u;
    }
    f.dead = false;
    return true;
}

static bool is_immortal_or_root_arg(const MixedSsaCompiler::FrameEnv& f, const BVal& x) noexcept {
    if (x.known_const != nullptr) return true;
    for (size_t pi = 0; pi < f.init_args.size(); ++pi) {
        if (f.init_args[pi].kind == BKind::PyObj && f.init_args[pi].vreg == x.vreg &&
            !f.cfg.is_def(int(pi)))
            return true;
    }
    return false;
}

void MixedSsaCompiler::pin_borrowed_before_mutation(FrameEnv& f, size_t skip_top) {
    for (int k = 0; k < f.nlocals; ++k) {
        BVal& lv = f.cur_locals[size_t(k)];
        if (f.local_valid[size_t(k)] && lv.kind == BKind::PyObj && lv.borrowed && !f.pyslot_synced[size_t(k)] && !is_immortal_or_root_arg(f, lv)) {
            if (f.homes[size_t(k)].kind == HomeKind::PySlot) {
                store_pyslot(f.homes[size_t(k)].pyslot, lv.vreg);
                f.pyslot_synced[size_t(k)] = true;
            } else {
                lv.vreg = keep_in_nursery(emit_inline_incref(lv.vreg));
                lv.borrowed = false;
            }
        }
    }
    const size_t lim = (f.stk.size() > skip_top) ? (f.stk.size() - skip_top) : 0;
    for (size_t si = 0; si < lim; ++si) {
        BVal& sv = f.stk[si];
        if (sv.kind == BKind::PyObj && sv.borrowed && !is_immortal_or_root_arg(f, sv)) {
            sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
            sv.borrowed = false;
        }
    }
}

static bool local_has_scalar_consumer(const MixedSsaCompiler::FrameEnv& f, int slot) noexcept {
    uint64_t s = 0;
    auto push = [&](bool v) noexcept { s = (s << 1) | uint64_t(v); };
    auto pop = [&]() noexcept { bool v = (s & 1u) != 0; s >>= 1; return v; };
    auto drop = [&](int n) noexcept { s = (n >= 64) ? 0 : (n > 0 ? (s >> n) : s); };
    for (const auto& ins : f.dec_code) {
        if (f.cfg.is_join(ins.pc)) s = 0;
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
            b == LOAD_FAST_AND_CLEAR) push(a == slot);
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            push(((a >> 4) & 0xF) == slot); push((a & 0xF) == slot);
        } else if (b == STORE_FAST_LOAD_FAST) { (void)pop(); push((a & 0xF) == slot); }
        else if (b == COPY) push(a > 0 && a <= 64 && ((s >> (a - 1)) & 1u));
        else if (b == SWAP && a >= 2 && a <= 64) {
            uint64_t m = (s ^ (s >> (a - 1))) & 1u;
            s ^= m | (m << (a - 1));
        } else if (b == BINARY_OP || b == COMPARE_OP) {
            if (int(pop()) | int(pop())) return true;
            push(false);
        } else if (b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT || b == TO_BOOL) {
            if (pop()) return true;
            push(false);
        } else if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE) {
            if (pop()) return true;
        } else if (b == STORE_SUBSCR) {
            bool sub = pop(), ct = pop(), val = pop(); (void)ct;
            if (sub || val) return true;
        } else if (b == BUILD_SLICE) {
            bool any = false;
            for (int i = 0; i < a; ++i) any = pop() || any;
            if (any) return true;
            push(false);
        } else if (b == STORE_FAST || b == POP_TOP || b == END_FOR || b == STORE_GLOBAL ||
                   b == LIST_APPEND || b == SET_ADD || b == RETURN_VALUE ||
                   b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE) drop(1);
        else if (b == STORE_ATTR) {
            bool ob = pop(), vb = pop(); (void)ob;
            if (vb) return true;
        } else if (b == STORE_FAST_STORE_FAST || b == MAP_ADD || b == POP_ITER)
            drop(2);
        else if (b == CALL || b == CALL_KW) { drop(a + 2 + int(b == CALL_KW)); push(false); }
        else if (b == BUILD_TUPLE || b == BUILD_LIST || b == BUILD_SET) { drop(a); push(false); }
        else if (b == BUILD_MAP) { drop(a * 2); push(false); }
        else if (b == LOAD_ATTR) { drop(1); push(false); if (a & 1) push(false); }
        else if (b == LOAD_GLOBAL) { push(false); if (a & 1) push(false); }
        else if (b == LOAD_SMALL_INT || b == LOAD_CONST || b == LOAD_COMMON_CONSTANT ||
                 b == PUSH_NULL || b == LOAD_DEREF || b == FOR_ITER) push(false);
        else s = 0;
    }
    return false;
}

bool MixedSsaCompiler::eval_fast_local_op(FrameEnv& f, uint8_t b, int a) {
    auto write_local = [&](int slot, BVal v) {
        const HomeKind hk = f.homes[size_t(slot)].kind;
        if (v.kind == BKind::GuardedScalar && v.aux_v2 == kInvalidVReg &&
            (hk == HomeKind::None || hk == HomeKind::PySlot || hk == HomeKind::BorrowedObj) &&
            !local_has_scalar_consumer(f, slot)) {
            v = BVal::make_obj(box_val(v));
        }
        if (f.local_valid[size_t(slot)] && f.cur_locals[size_t(slot)].kind == BKind::PyObj &&
            hk == HomeKind::PySlot) {
            uint16_t prev_v = f.cur_locals[size_t(slot)].vreg;
            for (BVal& sv : f.stk) {
                if (sv.kind == BKind::PyObj && sv.borrowed && sv.vreg == prev_v &&
                    !is_immortal_or_root_arg(f, sv)) {
                    sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
                    sv.borrowed = false;
                }
            }
        }
        f.cur_locals[size_t(slot)] = v;
        f.local_valid[size_t(slot)] = true;
        f.pyslot_synced[size_t(slot)] = false;
        if (slot >= f.co->co_argcount && hk == HomeKind::Int64 &&
            f.local_def_count[size_t(slot)] == 1 && v.kind == BKind::Scalar &&
            (v.vt == ValType::Int64 || v.vt == ValType::Bool)) {
            f.homes[size_t(slot)].i64_bound =
                (v.vt == ValType::Bool) ? I64Bound::Fits29 : v.i64_bound;
        }
        if (slot >= f.co->co_argcount && f.local_def_count[size_t(slot)] == 1 &&
            hk == HomeKind::PySlot && !f.homes[size_t(slot)].exact_tp &&
            v.kind == BKind::PyObj && (v.exact_tp || v.poly_id != 0)) {
            f.homes[size_t(slot)].exact_tp = v.exact_tp;
            f.homes[size_t(slot)].elem_tp = v.elem_tp;
            f.homes[size_t(slot)].sample_inst = v.sample_inst;
            f.homes[size_t(slot)].elem_vt = v.elem_vt;
            f.homes[size_t(slot)].poly_id = v.poly_id;
            f.homes[size_t(slot)].elem_poly_id = v.elem_poly_id;
        }
        if (hk == HomeKind::PySlot && v.kind == BKind::PyObj) {
            store_pyslot(f.homes[size_t(slot)].pyslot, v.vreg);
            f.pyslot_synced[size_t(slot)] = true;
            BVal& cl = f.cur_locals[size_t(slot)];
            cl.borrowed = true;
            if (!cl.exact_tp) cl.exact_tp = f.homes[size_t(slot)].exact_tp;
            if (!cl.elem_tp) cl.elem_tp = f.homes[size_t(slot)].elem_tp;
            if (!cl.sample_inst) cl.sample_inst = f.homes[size_t(slot)].sample_inst;
            if (cl.elem_vt == ValType::Unknown) cl.elem_vt = f.homes[size_t(slot)].elem_vt;
            if (!cl.poly_id) cl.poly_id = f.homes[size_t(slot)].poly_id;
            if (!cl.elem_poly_id) cl.elem_poly_id = f.homes[size_t(slot)].elem_poly_id;
            if (!cl.proven_list_f64) cl.proven_list_f64 = f.homes[size_t(slot)].proven_list_f64;
        }
    };
    auto emit_raise_unbound_slot = [&](int slot) {
        PyObject* vname = (f.co->co_localsplusnames && slot >= 0 && slot < PyTuple_GET_SIZE(f.co->co_localsplusnames))
                              ? PyTuple_GET_ITEM(f.co->co_localsplusnames, slot) : f.co->co_name;
        (void)call_rt(
            &v16_rt_raise_unbound, "v16_rt_raise_unbound", {const_pyobj(vname, "varname")}, true);
        mp.jmp(lbl_callee_exc, cur_line);
    };
    auto read_local = [&](int slot, bool check_bound = false) -> bool {
        if (!f.local_valid[size_t(slot)]) {
            if (f.homes[size_t(slot)].kind != HomeKind::None) {
                f.cur_locals[size_t(slot)] = load_from_home(f.homes[size_t(slot)]);
                f.local_valid[size_t(slot)] = true;
            } else if (check_bound) {
                emit_raise_unbound_slot(slot);
                f.dead = true;
                return f.stk.push_back(BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
            } else {
                return false;
            }
        }
        BVal v = f.cur_locals[size_t(slot)];
        if (check_bound && v.kind == BKind::PyObj &&
            (f.homes[size_t(slot)].kind == HomeKind::PySlot || v.known_const == nullptr)) {
            uint16_t bound_lbl = mp.new_label();
            mp.emit({.op = MachOp::BranchNonZero, .lhs = v.vreg, .target_label = bound_lbl, .py_line = cur_line});
            emit_raise_unbound_slot(slot);
            mp.mark(bound_lbl, cur_line);
        }
        // Borrow directly from PySlot (zero incref, zero nursery!); write_local pins stack copies if overwritten.
        if (v.kind == BKind::PyObj && f.homes[size_t(slot)].kind == HomeKind::PySlot) {
            v.borrowed = true;
        }
        return f.stk.push_back(v);
    };
    switch (b) {
        case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
            if (!read_local(a, b == LOAD_FAST_CHECK)) return false;
            break;
        case LOAD_FAST_AND_CLEAR: {
            BVal sv = BVal::make_obj(mp.imm_i64(0, cur_line));
            if (f.local_valid[size_t(a)]) sv = f.cur_locals[size_t(a)];
            else if (f.homes[size_t(a)].kind == HomeKind::PySlot) sv = load_from_home(f.homes[size_t(a)]);
            if (sv.kind == BKind::PyObj && f.homes[size_t(a)].kind == HomeKind::PySlot)
                sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
            if (!f.stk.push_back(sv)) return false;
            f.local_valid[size_t(a)] = false;
            if (f.homes[size_t(a)].kind == HomeKind::PySlot)
                store_pyslot(f.homes[size_t(a)].pyslot, mp.imm_i64(0, cur_line));
            break;
        }
        case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            if (!read_local((a >> 4) & 0xF) || !read_local(a & 0xF)) return false;
            break;
        case STORE_FAST:
            if (f.stk.empty()) return false;
            write_local(a, f.pop1());
            break;
        case STORE_FAST_LOAD_FAST:
            if (f.stk.empty()) return false;
            write_local((a >> 4) & 0xF, f.pop1());
            if (!read_local(a & 0xF)) return false;
            break;
        case STORE_FAST_STORE_FAST:
            if (f.stk.size() < 2) return false;
            write_local((a >> 4) & 0xF, f.pop1());
            write_local(a & 0xF, f.pop1());
            break;
        default: return false;
    }
    return true;
}

} // namespace v16::detail
