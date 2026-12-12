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
    if (v.kind == BKind::MaybeF64) {
        uint16_t has_o = mp.new_label();
        br_nz(v.aux_v1, has_o); emit_ssa_rec(SsaOp::BoxFloat64, ValType::PyObj);
        uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
            reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {v.vreg}, cur_line);
        br_z(r, lbl_callee_exc);
        return join_vreg(false, own_or_n(r), has_o,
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
                uint16_t c = const_pyobj(rt::fast_small_int_table()[v.ci - rt::SMALL_INT_MIN],
                                         "small_int");
                return nursery ? c : emit_inline_incref(c);
            }
            emit_ssa_rec(SsaOp::BoxInt64, ValType::PyObj);
            uint16_t adj = mp.add_imm(v.vreg, int32_t(-rt::SMALL_INT_MIN), cur_line);
            uint16_t slow_bi = mp.new_label();
            mp.br_cmp_imm(CondCode::Lt, adj, 0, slow_bi, cur_line);
            mp.br_cmp_imm(CondCode::Gt, adj, int32_t(rt::SMALL_INT_COUNT - 1), slow_bi, cur_line);
            uint16_t tbl_p = ld_cp_ptr(rt::fast_small_int_table(), "small_int_tbl");
            uint16_t off = mp.bin_i64(MachOp::ShlI64, adj, mp.imm_i64(3, cur_line), cur_line);
            uint16_t hit_o = mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl_p, off, cur_line), 0,
                                       cur_line);
            uint16_t fast_o = nursery ? hit_o : emit_inline_incref(hit_o);
            return join_vreg(false, fast_o, slow_bi, [&] {
                return own_or_n(call_rt_nz(&v16_rt_box_i64, "v16_rt_box_i64", {v.vreg}, true));
            });
        }
        if (v.vt == ValType::Float64) {
            emit_ssa_rec(SsaOp::BoxFloat64, ValType::PyObj);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
                                     reinterpret_cast<void*>(&PyFloat_FromDouble),
                                     "PyFloat_FromDouble", {v.vreg}, cur_line);
            br_z(r, lbl_callee_exc);
            return own_or_n(r);
        }
    }
    if (v.kind == BKind::VirtTuple) {
        std::array<uint16_t, 8> boxed{};
        for (uint8_t i = 0; i < v.agg_n; ++i) boxed[i] = box_val_impl(tuple_elem(v, i), true);
        if (v.agg_n == 2) {
            return own_or_n(call_rt_nz(&v16_rt_tuple2, "v16_rt_tuple2", {boxed[0], boxed[1]}));
        }
        uint16_t stg = stage_qwords_to_vc({boxed.data(), v.agg_n});
        return own_or_n(call_rt_nz(&v16_rt_build_tuple, "v16_rt_build_tuple",
                                   {stg, mp.imm_i64(v.agg_n, cur_line)}));
    }
    if (v.kind == BKind::VirtSlice) {
        uint16_t none_o = const_pyobj(Py_None, "None");
        auto part = [&](int i) {
            if ((v.slice_mask >> i) & 1u) return none_o;
            return (v.agg_vt[size_t(i)] == ValType::PyObj)
                ? v.agg_v[size_t(i)] : box_val_impl(BVal::make_i64(v.agg_v[size_t(i)]), true);
        };
        return own_or_n(call_rt_nz(&v16_rt_build_slice, "v16_rt_build_slice",
            {part(0), part(1), (v.agg_n == 3) ? part(2) : mp.imm_i64(0, cur_line)}));
    }
    if (v.kind == BKind::ListSliceView) {
        return own_or_n(call_rt_nz(&v16_rt_eval_slice_view, "v16_rt_eval_slice_view",
            {v.vreg, v.agg_v[0], v.agg_v[1], v.agg_v[2], mp.imm_i64(v.slice_mask, cur_line)}));
    }
    if (v.kind == BKind::VirtStruct && v.sroa_id >= 0 && v.sroa_id < int(sroa_objs.size())) {
        auto& st = sroa_objs[size_t(v.sroa_id)];
        if (nursery) {
            st.escaped = retry_without_sroa = true;
            return const_pyobj(Py_None, "None");
        }
        const int nf = st.schema.num_fields;
        std::array<uint16_t, 8> fobjs{};
        for (int i = 0; i < nf; ++i) {
            fobjs[size_t(i)] = st.init[size_t(i)]
                ? box_val_impl(st.fields[size_t(i)], true) : const_pyobj(Py_None, "None");
        }
        PyObject* nm_tup = PyTuple_New(nf);
        for (int i = 0; i < nf; ++i) {
            PyTuple_SET_ITEM(nm_tup, i, Py_NewRef(st.schema.names[size_t(i)]));
        }
        keep_py_ref(nm_tup);
        Py_DECREF(nm_tup);
        uint16_t nm_ptr = ld_cp_ptr(reinterpret_cast<PyTupleObject*>(nm_tup)->ob_item,
                                    "sroa_names");
        uint16_t stg = stage_qwords_to_vc({fobjs.data(), size_t(nf)});
        uint16_t tp_v = const_pyobj(reinterpret_cast<PyObject*>(st.cls), st.cls->tp_name);
        return call_rt_nz(&v16_rt_new_heap_instance, "v16_rt_new_heap_instance",
                          {tp_v, nm_ptr, stg, mp.imm_i64(nf, cur_line)});
    }
    return const_pyobj(Py_None, "None");
}

uint16_t MixedSsaCompiler::to_f64(const BVal& v) {
    if (v.kind == BKind::Scalar) {
        if (v.vt == ValType::Float64) return v.vreg;
        uint16_t d = mp.new_vreg(true);
        mp.emit({.op = MachOp::CvtI64ToF64, .dst = d, .lhs = v.vreg, .py_line = cur_line});
        emit_ssa_rec(SsaOp::IntToFloat, ValType::Float64);
        return d;
    }
    if (!can_bail()) {
        emitted_forbidden_bail = retry_with_boxed_joins = true;
        return mp.imm_f64(0.0, cur_line);
    }
    return emit_unbox_f64(mp, box_val(v), ok_slot, lbl_bail_type, cur_line, true);
}

uint16_t MixedSsaCompiler::to_f64_ic_safe(const BVal& v) {
    if (v.kind == BKind::Scalar || can_bail()) return to_f64(v);
    auto cold_to_f64 = [&](uint16_t py_o) {
        uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
        uint16_t ds = emit_c_call(mp, MachOp::CallConstPtrF64,
            reinterpret_cast<void*>(&v16_rt_py_to_f64), "v16_rt_py_to_f64",
            {py_o, ok_p}, cur_line, true);
        br_z(mp.ld_i64(ok_p, 0, cur_line), lbl_callee_exc);
        return ds;
    };
    uint16_t slow = mp.new_label();
    if (v.kind == BKind::MaybeF64) {
        br_nz(v.aux_v1, slow);
        return join_vreg(true, v.vreg, slow, [&] { return cold_to_f64(v.aux_v1); });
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
    return emit_unbox_i64(mp, box_val(v), ok_slot, lbl_bail_type, cur_line);
}

uint16_t MixedSsaCompiler::to_truthy_i64(const BVal& v) {
    if (v.kind == BKind::Scalar) {
        if (v.vt == ValType::Bool) return v.vreg;
        return (v.vt == ValType::Int64) ? cmp_i64(CondCode::Ne, v.vreg, mp.imm_i64(0, cur_line))
                                        : cmp_f64(CondCode::Ne, v.vreg, mp.imm_f64(0.0, cur_line));
    }
    if (v.kind == BKind::VirtTuple) return mp.imm_i64(v.agg_n > 0 ? 1 : 0, cur_line);
    if (v.kind == BKind::VirtStruct) return mp.imm_i64(1, cur_line);
    uint16_t py = box_val(v), out_b = mp.new_vreg(false);
    uint16_t check_f = mp.new_label(), is_fn = mp.new_label();
    uint16_t slow_t = mp.new_label(), done_t = mp.new_label();
    mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_True, "Py_True"), check_f, cur_line);
    mov_imm(out_b, 1);
    mp.jmp(done_t, cur_line);
    mp.mark(check_f, cur_line);
    mp.br_cmp(CondCode::Eq, py, const_pyobj(Py_False, "Py_False"), is_fn, cur_line);
    mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_None, "None"), slow_t, cur_line);
    mp.mark(is_fn, cur_line);
    mov_imm(out_b, 0);
    mp.jmp(done_t, cur_line);
    mp.mark(slow_t, cur_line);
    if (!no_observable_mutations && !(v.proven_list_f64 && v.exact_tp == &PyList_Type)) {
        seen_side_effect = true;
    }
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
    if (h.kind == HomeKind::BorrowedObj) {
        if (uint16_t pv = box_val(v); pv != h.vreg) mov_i64(h.vreg, pv);
    } else if (h.kind == HomeKind::Int64) mov_i64(h.vreg, to_i64(v));
    else if (h.kind == HomeKind::Float64) mov_f64(h.vreg, to_f64(v));
    else if (h.kind == HomeKind::Bool) mov_i64(h.vreg, to_truthy_i64(v));
    else if (h.kind == HomeKind::PySlot) store_pyslot(h.pyslot, box_val(v));
}

BVal MixedSsaCompiler::load_from_home(const LocalHome& h) {
    if (h.kind == HomeKind::Int64) return BVal::make_i64(h.vreg, false, 0, h.i64_bound);
    if (h.kind == HomeKind::Float64) return BVal::make_f64(h.vreg);
    if (h.kind == HomeKind::Bool) return BVal::make_bool(h.vreg);
    uint16_t v = (h.kind == HomeKind::BorrowedObj) ? h.vreg : load_pyslot(h.pyslot);
    PyObject* kc = (h.kind == HomeKind::BorrowedObj) ? h.known_const : nullptr;
    BVal b = BVal::make_obj(v, kc, h.exact_tp, h.elem_vt, h.sample_inst, true);
    b.proven_list_f64 = h.proven_list_f64;
    return b;
}

bool MixedSsaCompiler::init_frame_homes(FrameEnv& f, std::span<const LocalHome> root_homes, int d) {
    uint64_t any_join_live = 0;
    for (Py_ssize_t pc = 0; pc < f.code_len; ++pc) {
        if (f.cfg.is_join(pc)) any_join_live |= f.cfg.live_at(pc);
    }

    auto init_join_home = [&](LocalHome& dst, LocalHome lh) {
        if (force_box_joins) lh = LocalHome{.kind = HomeKind::PySlot};
        if (lh.kind == HomeKind::Int64 || lh.kind == HomeKind::Bool ||
            lh.kind == HomeKind::BorrowedObj) {
            dst = lh;
            dst.vreg = mp.new_vreg(false);
            mov_imm(dst.vreg, 0);
        } else if (lh.kind == HomeKind::Float64) {
            dst = lh;
            dst.vreg = mp.new_vreg(true);
            mov_f64(dst.vreg, mp.imm_f64(0.0, cur_line));
        } else {
            dst = lh;
            dst.kind = HomeKind::PySlot;
            dst.pyslot = alloc_pyslot();
        }
    };
    auto build_attr_sc_map = [&](bool with_hoisted) {
        arena_hash_map<std::string_view, ValType> m(arena);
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

    if (!f.homes.resize(static_cast<size_t>(f.nlocals))) return false;
    if (d == 0) {
        for (size_t i = 0; i < root_homes.size() && i < size_t(f.nlocals); ++i) {
            f.homes[i] = root_homes[i];
        }
        auto attr_sc_map = build_attr_sc_map(true);
        const arena_vec<LocalHome> inf_h = infer_all_local_homes(
            arena, f.fn, f.co, root_homes, &attr_sc_map, &hoisted_self_attrs);
        if (arena.oom() || inf_h.size() < size_t(f.nlocals)) return false;
        for (int k = int(root_homes.size()); k < f.nlocals; ++k) {
            if ((any_join_live >> k) & 1ULL) init_join_home(f.homes[size_t(k)], inf_h[size_t(k)]);
        }
    } else {
        arena_vec<LocalHome> inf_cached(arena);
        bool inf_computed = false;
        for (int k = 0; k < f.nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            if (k < int(f.init_args.size()) && f.init_args[size_t(k)].kind == BKind::VirtStruct) {
                continue;
            }
            if (k < int(f.init_args.size()) && !((f.cfg.all_defs >> k) & 1ULL)) {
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
                    continue;
                }
            }
            LocalHome lh{};
            if (!force_box_joins) {
                if (!inf_computed) {
                    arena_vec<LocalHome> arg_h(arena);
                    if (!arg_h.resize(f.init_args.size())) return false;
                    for (size_t j = 0; j < f.init_args.size(); ++j) {
                        const auto& ia = f.init_args[j];
                        if (ia.kind == BKind::Scalar) {
                            arg_h[j].kind = scalar_home(ia.vt);
                        } else if (ia.kind == BKind::PyObj) {
                            arg_h[j].kind = HomeKind::BorrowedObj;
                            arg_h[j].exact_tp = ia.exact_tp;
                            arg_h[j].elem_vt = ia.elem_vt;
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
        f.local_valid[i] = 1;
        if (d > 0 && f.homes[i].kind != HomeKind::None)
            store_to_home(f.homes[i], f.init_args[i]);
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
    const uint64_t lmask = f.cfg.live_at(tpc);
    for (int k = 0; k < f.nlocals; ++k) {
        if (((lmask >> k) & 1ULL) && f.local_valid[size_t(k)] && f.homes[size_t(k)].kind != HomeKind::None) {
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
    const uint64_t lmask = f.cfg.live_at(pc);
    for (int k = 0; k < f.nlocals; ++k) {
        if ((lmask >> k) & 1ULL) {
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
        if (f.init_args[pi].kind == BKind::PyObj && f.init_args[pi].vreg == x.vreg && !((f.cfg.all_defs >> pi) & 1ULL))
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

bool MixedSsaCompiler::eval_fast_local_op(FrameEnv& f, uint8_t b, int a) {
    auto write_local = [&](int slot, const BVal& v) {
        if (f.local_valid[size_t(slot)] && f.cur_locals[size_t(slot)].kind == BKind::PyObj && f.homes[size_t(slot)].kind == HomeKind::PySlot) {
            uint16_t prev_v = f.cur_locals[size_t(slot)].vreg;
            for (BVal& sv : f.stk) {
                if (sv.kind == BKind::PyObj && sv.borrowed && sv.vreg == prev_v && !is_immortal_or_root_arg(f, sv)) {
                    sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
                    sv.borrowed = false;
                }
            }
        }
        f.cur_locals[size_t(slot)] = v;
        f.local_valid[size_t(slot)] = true;
        f.pyslot_synced[size_t(slot)] = false;
        if (slot >= f.co->co_argcount && f.homes[size_t(slot)].kind == HomeKind::Int64 &&
            f.local_def_count[size_t(slot)] == 1 && v.kind == BKind::Scalar &&
            (v.vt == ValType::Int64 || v.vt == ValType::Bool)) {
            f.homes[size_t(slot)].i64_bound = (v.vt == ValType::Bool) ? I64Bound::Fits29 : v.i64_bound;
        }
        if (slot >= f.co->co_argcount && f.local_def_count[size_t(slot)] == 1 &&
            f.homes[size_t(slot)].kind == HomeKind::PySlot && !f.homes[size_t(slot)].exact_tp &&
            v.kind == BKind::PyObj && v.exact_tp) {
            f.homes[size_t(slot)].exact_tp = v.exact_tp;
        }
        if (f.homes[size_t(slot)].kind == HomeKind::PySlot && v.kind == BKind::PyObj) {
            store_pyslot(f.homes[size_t(slot)].pyslot, v.vreg);
            f.pyslot_synced[size_t(slot)] = true;
            f.cur_locals[size_t(slot)].borrowed = true;
            if (!f.cur_locals[size_t(slot)].exact_tp) f.cur_locals[size_t(slot)].exact_tp = f.homes[size_t(slot)].exact_tp;
            if (!f.cur_locals[size_t(slot)].proven_list_f64) f.cur_locals[size_t(slot)].proven_list_f64 = f.homes[size_t(slot)].proven_list_f64;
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
