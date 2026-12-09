// SPDX-License-Identifier: MIT
#include "flat_ssa_compiler.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "analysis.hpp"
#include "mixed_compiler.hpp"
#include "py_runtime.hpp"
#include "ssa_values.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/mach_ir.hpp"
#include "tiled_loops.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/watcher_graph.hpp"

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
    if (v.kind == BKind::Scalar || v.kind == BKind::GuardedScalar) {
        auto box_scalar = [&]() -> uint16_t {
            if (v.vt == ValType::Bool) {
                emit_ssa_rec(SsaOp::BoxBool, ValType::PyObj);
                return select_i64(const_pyobj(Py_True, "Py_True"),
                                  const_pyobj(Py_False, "Py_False"), v.vreg);
            }
            if (v.vt == ValType::Int64) {
                if (v.has_ci && v.ci >= rt::SMALL_INT_MIN && v.ci <= rt::SMALL_INT_MAX) {
                    uint16_t c = const_pyobj(
                        rt::fast_small_int_table()[v.ci - rt::SMALL_INT_MIN], "small_int");
                    return nursery ? c : emit_inline_incref(c);
                }
                emit_ssa_rec(SsaOp::BoxInt64, ValType::PyObj);
                uint16_t adj = mp.add_imm(v.vreg, int32_t(-rt::SMALL_INT_MIN), cur_line);
                uint16_t slow_bi = mp.new_label();
                mp.br_cmp_imm(CondCode::Lt, adj, 0, slow_bi, cur_line);
                mp.br_cmp_imm(CondCode::Gt, adj, int32_t(rt::SMALL_INT_COUNT - 1), slow_bi,
                              cur_line);
                uint16_t tbl_p = ld_cp_ptr(rt::fast_small_int_table(), "small_int_tbl");
                uint16_t off = mp.bin_i64(MachOp::ShlI64, adj, mp.imm_i64(3, cur_line), cur_line);
                uint16_t hit_o = mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl_p, off, cur_line), 0,
                                           cur_line);
                uint16_t fast_o = nursery ? hit_o : emit_inline_incref(hit_o);
                return join_vreg(false, fast_o, slow_bi, [&] {
                    uint16_t b = call_rt_nz(&v16_rt_box_i64, "v16_rt_box_i64", {v.vreg}, true);
                    return own_or_n(b);
                });
            }
            emit_ssa_rec(SsaOp::BoxFloat64, ValType::PyObj);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
                                     reinterpret_cast<void*>(&PyFloat_FromDouble),
                                     "PyFloat_FromDouble", {v.vreg}, cur_line);
            br_z(r, lbl_callee_exc);
            return own_or_n(r);
        };
        if (v.kind == BKind::Scalar) return box_scalar();
        uint16_t has_o = mp.new_label();
        br_nz(v.aux_v1, has_o);
        return join_vreg(false, box_scalar(), has_o,
                         [&] { return nursery ? v.aux_v1 : emit_inline_incref(v.aux_v1); });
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
        return own_or_n(call_rt_nz(
            &v16_rt_build_slice, "v16_rt_build_slice",
            {part(0), part(1), (v.agg_n == 3) ? part(2) : mp.imm_i64(0, cur_line)}));
    }
    if (v.kind == BKind::ListSliceView) {
        return own_or_n(call_rt_nz(
            &v16_rt_eval_slice_view, "v16_rt_eval_slice_view",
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

uint16_t MixedSsaCompiler::to_f64(const BVal& v, int slot) {
    if (v.kind == BKind::Scalar) {
        if (v.vt == ValType::Float64) return v.vreg;
        uint16_t d = mp.new_vreg(true);
        mp.emit({.op = MachOp::CvtI64ToF64, .dst = d, .lhs = v.vreg, .py_line = cur_line});
        emit_ssa_rec(SsaOp::IntToFloat, ValType::Float64);
        return d;
    }
    if (!can_bail()) { note_unbox_bail_blocked(slot); return mp.imm_f64(0.0, cur_line); }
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
    if (v.kind == BKind::GuardedScalar) {
        br_nz(v.aux_v1, slow);
        uint16_t fv = v.vreg;
        if (v.vt != ValType::Float64) {
            fv = mp.new_vreg(true);
            emit_u1(MachOp::CvtI64ToF64, fv, v.vreg);
        }
        return join_vreg(true, fv, slow, [&] { return cold_to_f64(v.aux_v1); });
    }
    uint16_t py = box_val(v);
    emit_guard_type(py, &PyFloat_Type, slow, "PyFloat_Type");
    return join_vreg(true, mp.ld_f64(py, abi::PYFLOAT_FVAL_OFF, cur_line), slow,
                     [&] { return cold_to_f64(py); });
}

uint16_t MixedSsaCompiler::to_i64(const BVal& v, int slot) {
    if (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) return v.vreg;
    if (!can_bail()) { note_unbox_bail_blocked(slot); return mp.imm_i64(0, cur_line); }
    return emit_unbox_i64(mp, box_val(v), ok_slot, lbl_bail_type, cur_line);
}

uint16_t MixedSsaCompiler::to_truthy_i64(const BVal& v) {
    auto scalar_truthy = [&](ValType vt, uint16_t vr) {
        if (vt == ValType::Bool) return vr;
        return (vt == ValType::Int64) ? cmp_i64(CondCode::Ne, vr, mp.imm_i64(0, cur_line))
                                      : cmp_f64(CondCode::Ne, vr, mp.imm_f64(0.0, cur_line));
    };
    if (v.kind == BKind::Scalar) return scalar_truthy(v.vt, v.vreg);
    if (v.kind == BKind::GuardedScalar) {
        uint16_t has_o = mp.new_label();
        br_nz(v.aux_v1, has_o);
        return join_vreg(false, scalar_truthy(v.vt, v.vreg), has_o, [&] {
            if (!no_observable_mutations) seen_side_effect = true;
            return call_rt_nonneg(&v16_rt_truthy, "v16_rt_truthy", {v.aux_v1}, true);
        });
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

void MixedSsaCompiler::store_to_home(const LocalHome& h, const BVal& v, int slot) {
    if (h.kind == HomeKind::BorrowedObj) {
        if (uint16_t pv = box_val(v); pv != h.vreg) mov_i64(h.vreg, pv);
    } else if (h.kind == HomeKind::Int64) mov_i64(h.vreg, to_i64(v, slot));
    else if (h.kind == HomeKind::Float64) mov_f64(h.vreg, to_f64(v, slot));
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

bool MixedSsaCompiler::compile_frame(
    PyFunctionObject* fn, PyCodeObject* co, std::span<const BVal> init_args,
    std::span<const LocalHome> root_homes, const ArenaHashSet<std::string_view>& mut_attrs,
    int depth, BVal& out_inline_ret, const BytecodeCfg* precomputed_cfg) {
    if (depth > 0) {
        if (!WatcherGraph::instance().watch_before_read_func(fn)) return false;
        record_watched_func(fn);
    }
    const int nlocals = co->co_nlocalsplus;
    const Py_ssize_t code_len = Py_SIZE(co);
    if (nlocals > 64 || code_len < 0) return false;
    active_mut_attrs = &mut_attrs;

    BytecodeCfg local_cfg(arena);
    if (!precomputed_cfg) local_cfg = analyze_bytecode_cfg(arena, co);
    const BytecodeCfg& cfg = precomputed_cfg ? *precomputed_cfg : local_cfg;
    if (arena.oom()) return false;

    uint64_t any_join_live = 0;
    for (Py_ssize_t pc = 0; pc < code_len; ++pc) {
        if (cfg.is_join(pc)) any_join_live |= cfg.live_at(pc);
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

    ArenaVec<LocalHome> homes(arena);
    if (!homes.resize(static_cast<size_t>(nlocals))) return false;
    if (depth == 0) {
        for (size_t i = 0; i < root_homes.size() && i < size_t(nlocals); ++i) {
            homes[i] = root_homes[i];
        }
        auto attr_sc_map = build_attr_sc_map(true);
        const ArenaVec<LocalHome> inf_h = infer_all_local_homes(
            arena, fn, co, root_homes, &attr_sc_map, &hoisted_self_attrs,
            depth == 0 ? force_pyslot_mask : 0);
        if (arena.oom() || inf_h.size() < size_t(nlocals)) return false;
        for (int k = int(root_homes.size()); k < nlocals; ++k) {
            if ((any_join_live >> k) & 1ULL) init_join_home(homes[size_t(k)], inf_h[size_t(k)]);
        }
    } else {
        ArenaVec<LocalHome> inf_cached(arena);
        bool inf_computed = false;
        for (int k = 0; k < nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            if (k < int(init_args.size()) && init_args[size_t(k)].kind == BKind::VirtStruct) {
                continue;
            }
            if (k < int(init_args.size()) && !((cfg.all_defs >> k) & 1ULL)) {
                const BVal& ia = init_args[size_t(k)];
                LocalHome& hk = homes[size_t(k)];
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
                    ArenaVec<LocalHome> arg_h(arena);
                    if (!arg_h.resize(init_args.size())) return false;
                    for (size_t j = 0; j < init_args.size(); ++j) {
                        const auto& ia = init_args[j];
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
                        arena, fn, co, arg_h.span(), &attr_sc_map, nullptr);
                    inf_computed = true;
                    if (arena.oom()) return false;
                }
                if (size_t(k) < inf_cached.size()) lh = inf_cached[size_t(k)];
            }
            init_join_home(homes[size_t(k)], lh);
        }
    }

    ArenaVec<BVal> cur_locals(arena);
    ArenaVec<uint8_t> local_valid(arena);
    ArenaVec<uint8_t> pyslot_synced(arena);
    if (!cur_locals.resize(static_cast<size_t>(nlocals)) ||
        !local_valid.resize_zeroed(size_t(nlocals)) ||
        !pyslot_synced.resize_zeroed(size_t(nlocals)) ||
        arena.oom()) {
        return false;
    }
    for (size_t i = 0; i < init_args.size() && i < size_t(nlocals); ++i) {
        cur_locals[i] = init_args[i];
        local_valid[i] = 1;
        if (depth > 0 && homes[i].kind != HomeKind::None) store_to_home(homes[i], init_args[i]);
        if (homes[i].kind == HomeKind::PySlot) pyslot_synced[i] = 1;
    }

    struct JoinStackSlice {
        uint32_t offset = 0;
        uint16_t count = 0;
        uint8_t valid = 0;
    };
    const size_t pc_slots = size_t(code_len) + 1u;
    ArenaVec<uint16_t> pc_lbl(arena);
    ArenaVec<JoinStackSlice> join_stack_idx(arena);
    ArenaVec<JoinStackSlot> join_stack_pool(arena);
    if (!pc_lbl.resize(pc_slots, kInvalidVReg) ||
        !join_stack_idx.resize_zeroed(pc_slots)) {
        return false;
    }
    for (Py_ssize_t pc = 0; pc < code_len; ++pc) {
        if (cfg.is_join(pc)) pc_lbl[size_t(pc)] = mp.new_label();
    }

    ArenaVec<rt::DecodedBc> dec_code(arena);
    if (!dec_code.reserve(size_t(code_len))) return false;
    ArenaHashSet<PyObject*> mutated_globals(arena);
    ArenaVec<uint16_t> local_def_count(arena);
    if (!local_def_count.resize_zeroed(size_t(nlocals))) return false;
    auto bump_def = [&](int s) noexcept {
        if (s >= 0 && s < nlocals && local_def_count[size_t(s)] < 0xFFFFu) ++local_def_count[size_t(s)];
    };
    const bool dec_ok = rt::for_each_bytecode<true>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == STORE_GLOBAL && ins.arg >= 0 && ins.arg < PyTuple_GET_SIZE(co->co_names)) {
            if (!mutated_globals.insert(PyTuple_GET_ITEM(co->co_names, ins.arg))) return false;
        } else if (b == STORE_FAST || b == DELETE_FAST || b == LOAD_FAST_AND_CLEAR) {
            bump_def(ins.arg);
        } else if (b == STORE_FAST_LOAD_FAST) {
            bump_def((ins.arg >> 4) & 0xF);
        } else if (b == STORE_FAST_STORE_FAST) {
            bump_def((ins.arg >> 4) & 0xF);
            bump_def(ins.arg & 0xF);
        }
        return dec_code.push_back(ins);
    });
    if (!dec_ok || arena.oom()) return false;

    // Sound per-loop-header side-effect over-approximation: mark `seen_side_effect = true` at a loop
    // header unless every instruction inside the loop body is statically proven side-effect-free;
    // verified dynamically at every `JUMP_BACKWARD` backedge (auto-retries with header forced if `seen_side_effect` flips).
    ArenaVec<uint8_t> loop_hdr_has_side_effect(arena);
    ArenaVec<uint8_t> hdr_se_at_entry(arena);
    if (!loop_hdr_has_side_effect.resize_zeroed(pc_slots) || !hdr_se_at_entry.resize_zeroed(pc_slots)) return false;
    if (depth == 0 && forced_se_hdrs && forced_se_hdr_n) {
        for (size_t fi = 0; fi < *forced_se_hdr_n; ++fi) {
            const uint32_t fpc = (*forced_se_hdrs)[fi];
            if (size_t(fpc) < pc_slots) loop_hdr_has_side_effect[size_t(fpc)] = 1;
        }
    }
    for (size_t k = 0; k < dec_code.size(); ++k) {
        const uint8_t bk = dec_code[k].base_op;
        if (bk != JUMP_BACKWARD && bk != JUMP_BACKWARD_NO_INTERRUPT) continue;
        const Py_ssize_t hdr_pc = dec_code[k].npc - dec_code[k].arg;
        if (hdr_pc < 0 || hdr_pc >= code_len) continue;
        bool body_se = false;
        uint8_t call_pure_stk[64];
        size_t call_pure_sp = 0;
        for (size_t j = 0; j < k && !body_se; ++j) {
            if (dec_code[j].pc < hdr_pc) continue;
            const uint8_t bj = dec_code[j].base_op;
            const int aj = dec_code[j].arg;
            if (bj == STORE_ATTR || bj == DELETE_ATTR || bj == STORE_SUBSCR || bj == DELETE_SUBSCR ||
                bj == STORE_SLICE || bj == STORE_GLOBAL || bj == DELETE_GLOBAL ||
                bj == STORE_DEREF || bj == DELETE_DEREF || bj == LOAD_ATTR || bj == LOAD_SUPER_ATTR ||
                bj == LIST_APPEND || bj == SET_ADD || bj == MAP_ADD || bj == RAISE_VARARGS ||
                bj == CALL_KW || bj == CALL_FUNCTION_EX || bj == CALL_INTRINSIC_1 || bj == CALL_INTRINSIC_2) {
                body_se = true;
            } else if (bj == POP_JUMP_IF_FALSE || bj == POP_JUMP_IF_TRUE || bj == POP_JUMP_IF_NONE ||
                       bj == POP_JUMP_IF_NOT_NONE || bj == JUMP_FORWARD || bj == JUMP_BACKWARD ||
                       bj == JUMP_BACKWARD_NO_INTERRUPT || bj == FOR_ITER) {
                // Never match `LOAD_GLOBAL` to `CALL` across control-flow branches.
                call_pure_sp = 0;
            } else if (bj == LOAD_GLOBAL && (aj & 1)) {
                bool pure = false;
                if ((aj >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                    PyObject* nm = PyTuple_GET_ITEM(co->co_names, aj >> 1);
                    if (!mutated_globals.contains(nm)) (void)watch_pure_global(fn, nm, false, pure);
                }
                if (call_pure_sp < 64) call_pure_stk[call_pure_sp++] = pure ? 1u : 0u;
                else body_se = true;
            } else if (bj == PUSH_NULL) {
                if (call_pure_sp < 64) call_pure_stk[call_pure_sp++] = 0u;
                else body_se = true;
            } else if (bj == CALL) {
                bool pure = (call_pure_sp > 0) ? (call_pure_stk[--call_pure_sp] != 0) : false;
                if (!pure) body_se = true;
            }
        }
        if (body_se) loop_hdr_has_side_effect[size_t(hdr_pc)] = 1;
    }

    uint16_t inline_done_lbl = (depth > 0) ? mp.new_label() : kInvalidVReg;
    BVal single_inline_ret{};
    int inline_ret_count = 0;

    ArenaVec<BVal> stk(arena);
    if (!stk.reserve(size_t(co->co_stacksize + 16)) || arena.oom()) return false;
    struct PendingAnonList1 {
        size_t stk_idx = 0;
        BVal elem{};
    };
    std::array<PendingAnonList1, 4> pending_anon_list1{};
    size_t pending_anon_list1_n = 0;
    bool dead = false;

    auto sync_to_join = [&](Py_ssize_t tpc) -> bool {
        if (pending_anon_list1_n > 0) return false;
        if (tpc < 0 || tpc > code_len) return false;
        const uint64_t lmask = cfg.live_at(tpc);
        for (int k = 0; k < nlocals; ++k) {
            if (((lmask >> k) & 1ULL) && local_valid[size_t(k)] &&
                homes[size_t(k)].kind != HomeKind::None) {
                if (homes[size_t(k)].kind == HomeKind::PySlot && pyslot_synced[size_t(k)]) continue;
                store_to_home(homes[size_t(k)], cur_locals[size_t(k)], depth == 0 ? k : -1);
                if (homes[size_t(k)].kind == HomeKind::PySlot) pyslot_synced[size_t(k)] = 1;
            }
        }
        JoinStackSlice& sl = join_stack_idx[size_t(tpc)];
        if (!sl.valid) {
            const uint32_t base_off = uint32_t(join_stack_pool.size());
            const size_t n = stk.size();
            if (n > 0xFFFFu) return false;
            for (size_t d = 0; d < n; ++d) {
                JoinStackSlot slot{};
                const BVal& sv = stk[d];
                if (sv.kind == BKind::RangeIter || sv.kind == BKind::ListIter ||
                    sv.kind == BKind::GenIter ||
                    sv.kind == BKind::IterPad || sv.kind == BKind::NullMarker || sv.kind == BKind::MethodTarget) {
                    slot.passthrough = true;
                    slot.tmpl = sv;
                } else if (!force_box_joins && sv.kind == BKind::Scalar) {
                    slot.home.kind = scalar_home(sv.vt);
                    slot.home.vreg = mp.new_vreg(sv.vt == ValType::Float64);
                    store_to_home(slot.home, sv);
                } else {
                    slot.home.kind = HomeKind::PySlot;
                    slot.home.pyslot = alloc_pyslot();
                    store_to_home(slot.home, sv);
                }
                if (!join_stack_pool.push_back(slot)) return false;
            }
            sl = {base_off, uint16_t(n), 1u};
            return true;
        }
        if (sl.count != stk.size()) return false;
        for (size_t d = 0; d < stk.size(); ++d) {
            const JoinStackSlot& js = join_stack_pool[sl.offset + d];
            if (js.passthrough) continue;
            if (js.home.kind != HomeKind::PySlot &&
                (stk[d].kind != BKind::Scalar || scalar_home(stk[d].vt) != js.home.kind)) {
                retry_with_boxed_joins = true;
                return false;
            }
            store_to_home(js.home, stk[d]);
        }
        return true;
    };

    auto is_immortal_or_root_arg = [&](const BVal& x) -> bool {
        if (x.known_const != nullptr) return true;
        for (size_t pi = 0; pi < init_args.size(); ++pi) {
            if (init_args[pi].kind == BKind::PyObj && init_args[pi].vreg == x.vreg && !((cfg.all_defs >> pi) & 1ULL))
                return true;
        }
        return false;
    };
    auto pin_borrowed_before_mutation = [&](size_t skip_top = 0) {
        for (int k = 0; k < nlocals; ++k) {
            BVal& lv = cur_locals[size_t(k)];
            if (local_valid[size_t(k)] && lv.kind == BKind::PyObj && lv.borrowed && !pyslot_synced[size_t(k)] && !is_immortal_or_root_arg(lv)) {
                if (homes[size_t(k)].kind == HomeKind::PySlot) {
                    store_pyslot(homes[size_t(k)].pyslot, lv.vreg);
                    pyslot_synced[size_t(k)] = true;
                } else {
                    lv.vreg = keep_in_nursery(emit_inline_incref(lv.vreg));
                    lv.borrowed = false;
                }
            }
        }
        const size_t lim = (stk.size() > skip_top) ? (stk.size() - skip_top) : 0;
        for (size_t si = 0; si < lim; ++si) {
            BVal& sv = stk[si];
            if (sv.kind == BKind::PyObj && sv.borrowed && !is_immortal_or_root_arg(sv)) {
                sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
                sv.borrowed = false;
            }
        }
    };
    auto pop1 = [&]() -> BVal {
        if (stk.empty()) return BVal::make_null();
        BVal v = stk.back();
        stk.pop_back();
        return v;
    };
    auto set_tuple_elem = [&](BVal& vt, size_t idx, const BVal& el) {
        if (el.kind == BKind::Scalar) {
            vt.agg_v[idx] = el.vreg;
            vt.agg_vt[idx] = el.vt;
        } else {
            vt.agg_v[idx] = box_val(el);
            vt.agg_vt[idx] = ValType::PyObj;
            vt.agg_tp[idx] = el.exact_tp;
            vt.agg_evt[idx] = el.elem_vt;
        }
    };
    auto emit_build_from_stack = [&](int pop_cnt, auto* rt_fn, const char* sym,
                                     int64_t rt_arg, PyTypeObject* tp) -> bool {
        std::array<uint16_t, 8> items{};
        for (int i = pop_cnt - 1; i >= 0; --i) items[size_t(i)] = box_val(pop1());
        uint16_t stg = stage_qwords_to_vc({items.data(), size_t(pop_cnt)});
        uint16_t r = call_rt_nz(rt_fn, sym, {stg, mp.imm_i64(rt_arg, cur_line)});
        return stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, tp));
    };
    auto make_list_iter = [&](const BVal& seq, uint8_t enum_mask) -> BVal {
        if (!seq.proven_list_f64) {
            emit_guard_type(seq.vreg, &PyList_Type, lbl_bail_type, "PyList_Type");
        }
        int ls = alloc_pyslot();
        store_pyslot(ls, seq.vreg);
        uint16_t idx_v = mp.new_vreg(false);
        mov_imm(idx_v, 0);
        BVal lit;
        lit.kind = BKind::ListIter; lit.vreg = idx_v; lit.pyslot = ls;
        lit.elem_vt = seq.elem_vt; lit.proven_list_f64 = seq.proven_list_f64;
        lit.slice_mask = enum_mask;
        return lit;
    };
    auto write_local = [&](int slot, const BVal& v) {
        if (local_valid[size_t(slot)] && cur_locals[size_t(slot)].kind == BKind::PyObj && homes[size_t(slot)].kind == HomeKind::PySlot) {
            uint16_t prev_v = cur_locals[size_t(slot)].vreg;
            for (BVal& sv : stk) {
                if (sv.kind == BKind::PyObj && sv.borrowed && sv.vreg == prev_v && !is_immortal_or_root_arg(sv)) {
                    sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
                    sv.borrowed = false;
                }
            }
        }
        cur_locals[size_t(slot)] = v;
        local_valid[size_t(slot)] = true;
        pyslot_synced[size_t(slot)] = false;
        if (slot >= co->co_argcount && homes[size_t(slot)].kind == HomeKind::Int64 &&
            local_def_count[size_t(slot)] == 1 && v.kind == BKind::Scalar &&
            (v.vt == ValType::Int64 || v.vt == ValType::Bool)) {
            homes[size_t(slot)].i64_bound = (v.vt == ValType::Bool) ? I64Bound::Fits29 : v.i64_bound;
        }
        if (slot >= co->co_argcount && local_def_count[size_t(slot)] == 1 &&
            homes[size_t(slot)].kind == HomeKind::PySlot && !homes[size_t(slot)].exact_tp &&
            v.kind == BKind::PyObj && v.exact_tp) {
            homes[size_t(slot)].exact_tp = v.exact_tp;
        }
        if (homes[size_t(slot)].kind == HomeKind::PySlot && v.kind == BKind::PyObj) {
            store_pyslot(homes[size_t(slot)].pyslot, v.vreg);
            pyslot_synced[size_t(slot)] = true;
            cur_locals[size_t(slot)].borrowed = true;
            if (!cur_locals[size_t(slot)].exact_tp) cur_locals[size_t(slot)].exact_tp = homes[size_t(slot)].exact_tp;
            if (!cur_locals[size_t(slot)].proven_list_f64) cur_locals[size_t(slot)].proven_list_f64 = homes[size_t(slot)].proven_list_f64;
        }
    };
    auto emit_raise_unbound_slot = [&](int slot) {
        PyObject* vname = (co->co_localsplusnames && slot >= 0 && slot < PyTuple_GET_SIZE(co->co_localsplusnames))
                              ? PyTuple_GET_ITEM(co->co_localsplusnames, slot)
                              : co->co_name;
        (void)call_rt(
            &v16_rt_raise_unbound, "v16_rt_raise_unbound", {const_pyobj(vname, "varname")}, true);
        mp.jmp(lbl_callee_exc, cur_line);
    };
    auto read_local = [&](int slot, bool check_bound = false) -> bool {
        if (!local_valid[size_t(slot)]) {
            if (homes[size_t(slot)].kind != HomeKind::None) {
                cur_locals[size_t(slot)] = load_from_home(homes[size_t(slot)]);
                local_valid[size_t(slot)] = true;
            } else if (check_bound) {
                emit_raise_unbound_slot(slot);
                dead = true;
                return stk.push_back(BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
            } else {
                return false;
            }
        }
        BVal v = cur_locals[size_t(slot)];
        if (check_bound && v.kind == BKind::PyObj &&
            (homes[size_t(slot)].kind == HomeKind::PySlot || v.known_const == nullptr)) {
            uint16_t bound_lbl = mp.new_label();
            mp.emit({.op = MachOp::BranchNonZero, .lhs = v.vreg, .target_label = bound_lbl, .py_line = cur_line});
            emit_raise_unbound_slot(slot);
            mp.mark(bound_lbl, cur_line);
        }
        // Borrow directly from PySlot (zero incref, zero nursery!); write_local pins stack copies if overwritten.
        if (v.kind == BKind::PyObj && homes[size_t(slot)].kind == HomeKind::PySlot) {
            v.borrowed = true;
        }
        return stk.push_back(v);
    };

    for (size_t ins_idx = 0; ins_idx < dec_code.size(); ++ins_idx) {
        if (arena.oom()) return false;
        const auto& ins = dec_code[ins_idx];
        const Py_ssize_t pc = ins.pc, npc = ins.npc;
        const uint8_t raw_op = ins.raw_op, b = ins.base_op;
        const int a = ins.arg;
        cur_line = ins.py_line;

        if (cfg.is_join(pc)) {
            if (!dead && !sync_to_join(pc)) return false;
            mp.mark(pc_lbl[size_t(pc)], cur_line);
            const JoinStackSlice& sl = join_stack_idx[size_t(pc)];
            if (!sl.valid) return false;
            stk.clear();
            for (size_t d = 0; d < sl.count; ++d) {
                const JoinStackSlot& js = join_stack_pool[sl.offset + d];
                if (!stk.push_back(js.passthrough ? js.tmpl : load_from_home(js.home))) return false;
            }
            const uint64_t lmask = cfg.live_at(pc);
            for (int k = 0; k < nlocals; ++k) {
                if ((lmask >> k) & 1ULL) {
                    if (homes[size_t(k)].kind == HomeKind::None) return false;
                    cur_locals[size_t(k)] = load_from_home(homes[size_t(k)]);
                    local_valid[size_t(k)] = 1;
                    pyslot_synced[size_t(k)] = (homes[size_t(k)].kind == HomeKind::PySlot) ? 1u : 0u;
                } else {
                    local_valid[size_t(k)] = 0;
                    pyslot_synced[size_t(k)] = 0;
                }
            }
            if (cfg.is_loop_header(pc)) {
                if (!no_observable_mutations && loop_hdr_has_side_effect[size_t(pc)]) seen_side_effect = true;
                hdr_se_at_entry[size_t(pc)] = seen_side_effect ? 1u : 0u;
            }
            dead = false;
        }
        if (dead) continue;

        switch (b) {
            case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: break;
            case POP_TOP: if (stk.empty()) return false; stk.pop_back(); break;
            case END_FOR: if (stk.empty()) return false; stk.pop_back(); break;
            case POP_ITER: {
                if (stk.size() < 2) return false;
                stk.pop_back();
                BVal it = pop1();
                if ((it.kind == BKind::GenIter || it.kind == BKind::ListIter) && it.pyslot >= 0)
                    store_pyslot(it.pyslot, mp.imm_i64(0, cur_line));
                break;
            }
            case COPY:
                if (a <= 0 || int(stk.size()) < a) return false;
                if (!stk.push_back(stk[stk.size() - size_t(a)])) return false;
                break;
            case SWAP:
                if (a < 2 || int(stk.size()) < a) return false;
                std::swap(stk.back(), stk[stk.size() - size_t(a)]);
                break;
            case PUSH_NULL:
                if (!stk.push_back(BVal::make_null())) return false;
                break;
            case LOAD_SMALL_INT:
                if (!stk.push_back(BVal::make_i64(mp.imm_i64(a, cur_line), true, a))) return false;
                break;
            case LOAD_CONST:
                if (!stk.push_back(load_const_val(PyTuple_GET_ITEM(co->co_consts, a)))) return false;
                break;
            case LOAD_COMMON_CONSTANT: {
                PyObject* cc = rt::get_common_const(a);
                if (!cc) return false;
                if (!stk.push_back(load_const_val(cc))) return false;
                break;
            }
            case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                if (!read_local(a, b == LOAD_FAST_CHECK)) return false;
                break;
            case LOAD_FAST_AND_CLEAR: {
                BVal sv = BVal::make_obj(mp.imm_i64(0, cur_line));
                if (local_valid[size_t(a)]) sv = cur_locals[size_t(a)];
                else if (homes[size_t(a)].kind == HomeKind::PySlot) sv = load_from_home(homes[size_t(a)]);
                if (sv.kind == BKind::PyObj && homes[size_t(a)].kind == HomeKind::PySlot)
                    sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg));
                if (!stk.push_back(sv)) return false;
                local_valid[size_t(a)] = false;
                if (homes[size_t(a)].kind == HomeKind::PySlot)
                    store_pyslot(homes[size_t(a)].pyslot, mp.imm_i64(0, cur_line));
                break;
            }
            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                if (!read_local((a >> 4) & 0xF) || !read_local(a & 0xF)) return false;
                break;
            case STORE_FAST:
                if (stk.empty()) return false;
                write_local(a, pop1());
                break;
            case STORE_FAST_LOAD_FAST:
                if (stk.empty()) return false;
                write_local((a >> 4) & 0xF, pop1());
                if (!read_local(a & 0xF)) return false;
                break;
            case STORE_FAST_STORE_FAST:
                if (stk.size() < 2) return false;
                write_local((a >> 4) & 0xF, pop1());
                write_local(a & 0xF, pop1());
                break;
            case LOAD_DEREF: {
                const int cidx = a - (co->co_nlocalsplus - co->co_nfreevars);
                if (depth > 0 || cidx < 0 || cidx >= co->co_nfreevars) return false;
                uint16_t r = call_rt_nz(
                    &v16_rt_load_deref, "v16_rt_load_deref", {v_ctx, mp.imm_i64(cidx, cur_line)});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                break;
            }
            case LOAD_GLOBAL: {
                PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                PyObject* hit = nullptr;
                bool folded = false;
                if (!mutated_globals.contains(nm) && fn->func_globals && PyDict_CheckExact(fn->func_globals)) {
                    PyObject* g_hit = nullptr;
                    if (WatcherGraph::instance().watched_dict_lookup(fn->func_globals, nm, g_hit)) {
                        if (g_hit) {
                            // Never constant-fold a module global currently initialized to `None` (lazy singleton caches).
                            if (g_hit != Py_None) {
                                unit.watched_dict_keys.push_back({fn->func_globals, nm, g_hit});
                                hit = g_hit;
                                folded = true;
                            } else {
                                Py_DECREF(g_hit);
                            }
                        } else if (fn->func_builtins && PyDict_CheckExact(fn->func_builtins)) {
                            PyObject* b_hit = nullptr;
                            if (WatcherGraph::instance().watched_dict_lookup(fn->func_builtins, nm, b_hit) && b_hit) {
                                unit.watched_dict_keys.push_back({fn->func_globals, nm, nullptr});
                                unit.watched_dict_keys.push_back({fn->func_builtins, nm, b_hit});
                                hit = b_hit;
                                folded = true;
                            } else {
                                Py_XDECREF(b_hit);
                            }
                        }
                    }
                }
                if (folded && hit) {
                    const BVal cv = load_const_val(hit);
                    Py_DECREF(hit);
                    if (!stk.push_back(cv)) return false;
                } else {
                    Py_XDECREF(hit);
                    uint16_t gv = const_pyobj(fn->func_globals, "globals");
                    uint16_t bv = fn->func_builtins ? const_pyobj(fn->func_builtins, "builtins") : mp.imm_i64(0, cur_line);
                    uint16_t nv = const_pyobj(nm, "gname");
                    uint16_t r = call_rt_nz(
                        &v16_rt_load_global, "v16_rt_load_global", {gv, bv, nv});
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                }
                if ((a & 1) && !stk.push_back(BVal::make_null())) return false;
                break;
            }
            case STORE_GLOBAL: {
                if (stk.empty()) return false;
                seen_side_effect = true;
                uint16_t vo = box_val(pop1());
                uint16_t gv = const_pyobj(fn->func_globals, "globals");
                uint16_t nv = const_pyobj(PyTuple_GET_ITEM(co->co_names, a), "gname");
                (void)call_rt_nz(&v16_rt_store_global, "v16_rt_store_global", {gv, nv, vo});
                break;
            }
            case LOAD_ATTR: {
                if (stk.empty()) return false;
                BVal obj = pop1();
                if (!eval_load_attr_bc(obj, PyTuple_GET_ITEM(co->co_names, a >> 1),
                                       (a & 1) != 0, raw_op, ins.cache_ptr, depth, stk)) {
                    return false;
                }
                break;
            }
            case STORE_ATTR: {
                if (stk.size() < 2) return false;
                pin_borrowed_before_mutation();
                BVal obj = pop1(), val = pop1();
                eval_store_attr(obj, PyTuple_GET_ITEM(co->co_names, a), val, raw_op, ins.cache_ptr);
                break;
            }
            case LOAD_SUPER_ATTR: {
                if (stk.size() < 3) return false;
                BVal self_v = pop1(), cls_v = pop1(), sup_v = pop1();
                PyObject* anm = PyTuple_GET_ITEM(co->co_names, a >> 2);
                uint16_t r = call_rt_nz(&v16_rt_super_attr, "v16_rt_super_attr",
                    {box_val(sup_v), box_val(cls_v), box_val(self_v), const_pyobj(anm, "sattr")});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                if ((a & 1) && !stk.push_back(BVal::make_null())) return false;
                break;
            }
            case BINARY_SLICE: {
                if (stk.size() < 3) return false;
                BVal stop = pop1(), start = pop1(), cont = pop1();
                const bool is_lst = (cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type);
                uint16_t r = (is_lst && start.known_const == Py_None &&
                              stop.known_const == Py_None)
                    ? call_rt_nz(&v16_rt_list_slice_full, "v16_rt_list_slice_full", {cont.vreg})
                    : call_rt_nz(&v16_rt_binary_slice, "v16_rt_binary_slice",
                                 {box_val(cont), box_val(start), box_val(stop)});
                BVal res = BVal::make_obj(keep_in_nursery(r), nullptr,
                                          is_lst ? &PyList_Type : nullptr,
                                          is_lst ? cont.elem_vt : ValType::Unknown);
                if (!stk.push_back(res)) return false;
                break;
            }
            case STORE_SLICE: {
                if (stk.size() < 4) return false;
                pin_borrowed_before_mutation();
                if (!no_observable_mutations) seen_side_effect = true;
                BVal stop = pop1(), start = pop1(), cont = pop1(), val = pop1();
                const bool s_none = (start.known_const == Py_None);
                const bool e_none = (stop.known_const == Py_None);
                const bool s_i64 = (start.kind == BKind::Scalar && (start.vt == ValType::Int64 || start.vt == ValType::Bool));
                const bool e_i64 = (stop.kind == BKind::Scalar && (stop.vt == ValType::Int64 || stop.vt == ValType::Bool));
                if (val.kind == BKind::ListSliceView && cont.kind == BKind::PyObj && (s_none || s_i64) && (e_none || e_i64)) {
                    uint8_t d_mask = (s_none ? 1u : 0u) | (e_none ? 2u : 0u);
                    uint16_t ds_v = s_i64 ? start.vreg : mp.imm_i64(0, cur_line);
                    uint16_t de_v = e_i64 ? stop.vreg : mp.imm_i64(0, cur_line);
                    (void)call_rt_nz(
                        &v16_rt_list_assign_slice_view, "v16_rt_list_assign_slice_view",
                        {cont.vreg, ds_v, de_v, mp.imm_i64(d_mask, cur_line), val.vreg, 
                         val.agg_v[0], val.agg_v[1], val.agg_v[2], mp.imm_i64(val.slice_mask, 
                         cur_line)});
                    break;
                }
                (void)call_rt_nz(&v16_rt_store_slice, "v16_rt_store_slice",
                    {box_val(cont), box_val(start), box_val(stop), box_val(val)});
                break;
            }
            case BUILD_SLICE: {
                if ((a != 2 && a != 3) || int(stk.size()) < a) return false;
                BVal step_b = (a == 3) ? pop1() : BVal::make_obj(const_pyobj(Py_None, "None"), Py_None);
                BVal stop_b = pop1(), start_b = pop1();
                auto can_virt = [](const BVal& x) {
                    return x.known_const == Py_None || (x.kind == BKind::Scalar && (x.vt == ValType::Int64 || x.vt == ValType::Bool));
                };
                if (can_virt(start_b) && can_virt(stop_b) && can_virt(step_b)) {
                    BVal vs; vs.kind = BKind::VirtSlice; vs.agg_n = uint8_t(a);
                    const BVal parts[3] = {start_b, stop_b, step_b};
                    for (int i = 0; i < 3; ++i) {
                        if (parts[i].known_const == Py_None) {
                            vs.slice_mask |= uint8_t(1u << i);
                            vs.agg_v[size_t(i)] = mp.imm_i64((i == 2) ? 1 : 0, cur_line);
                            vs.agg_vt[size_t(i)] = ValType::Int64;
                        } else {
                            vs.agg_v[size_t(i)] = parts[i].vreg;
                            vs.agg_vt[size_t(i)] = ValType::Int64;
                        }
                    }
                    if (!stk.push_back(vs)) return false;
                    break;
                }
                uint16_t step_o = (a == 3) ? box_val(step_b) : mp.imm_i64(0, cur_line);
                uint16_t sl = call_rt_nz(&v16_rt_build_slice, "v16_rt_build_slice",
                    {box_val(start_b), box_val(stop_b), step_o});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(sl)))) return false;
                break;
            }
            case BUILD_SET:
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                if (!emit_build_from_stack(a, &v16_rt_build_set, "v16_rt_build_set",
                                           a, &PySet_Type)) return false;
                break;
            case SET_ADD: {
                if (a < 1 || int(stk.size()) < a + 1) return false;
                seen_side_effect = true;
                BVal item = pop1();
                const BVal& st = stk[stk.size() - size_t(a)];
                (void)call_rt_nz(&v16_rt_set_add, "v16_rt_set_add", {box_val(st), box_val(item)});
                break;
            }
            case MAP_ADD: {
                if (a < 1 || int(stk.size()) < a + 2) return false;
                seen_side_effect = true;
                BVal val = pop1(), key = pop1();
                const BVal& mp_d = stk[stk.size() - size_t(a)];
                (void)call_rt_nz(
                    &v16_rt_map_add, "v16_rt_map_add", {box_val(mp_d), box_val(key), box_val(val)});
                break;
            }
            case STORE_SUBSCR: {
                if (stk.size() < 3) return false;
                pin_borrowed_before_mutation();
                BVal sub = pop1(), cont = pop1(), val = pop1();
                if (!eval_store_subscr(cont, sub, val, raw_op, depth)) return false;
                break;
            }
            case UNARY_NEGATIVE:
            case UNARY_INVERT:
                if (stk.empty() || !stk.push_back(eval_unary_num(pop1(), b == UNARY_INVERT)))
                    return false;
                break;
            case UNARY_NOT: {
                if (stk.empty()) return false;
                uint16_t t = to_truthy_i64(pop1());
                uint16_t r = mp.bin_i64(MachOp::XorI64, t, mp.imm_i64(1, cur_line), cur_line);
                if (!stk.push_back(BVal::make_bool(r))) return false;
                break;
            }
            case TO_BOOL: {
                if (stk.empty()) return false;
                if (!stk.push_back(BVal::make_bool(to_truthy_i64(pop1())))) return false;
                break;
            }
            case BINARY_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                if (a == 5 && pending_anon_list1_n > 0 && l.kind == BKind::IterPad &&
                    pending_anon_list1[pending_anon_list1_n - 1].stk_idx == stk.size()) {
                    const BVal elem = pending_anon_list1[--pending_anon_list1_n].elem;
                    uint16_t slow_ar = mp.new_label(), done_ar = mp.new_label(), out_ar = mp.new_vreg(false);
                    uint16_t item0 = box_val(elem);
                    if ((r.kind == BKind::Scalar && r.vt != ValType::Float64) ||
                        (r.kind == BKind::GuardedScalar && r.vt == ValType::Int64) ||
                        r.kind == BKind::PyObj) {
                        uint16_t cnt_v = emit_guard_i64_operand(r, slow_ar);
                        uint16_t rl = call_rt_nz(
                            &v16_rt_list_repeat_one, "v16_rt_list_repeat_one", {item0, cnt_v});
                        mov_i64(out_ar, keep_in_nursery(rl));
                        ++unit.fast_ops;
                        mp.jmp(done_ar, cur_line);
                    }
                    mp.mark(slow_ar, cur_line);
                    if (!no_observable_mutations) seen_side_effect = true;
                    // Materialize real canonical 1-element list for non-int RHS (e.g. custom `__rmul__`)!
                    uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                    mp.st_i64(stg, 0, item0, cur_line);
                    uint16_t real_l = call_rt_nz(&v16_rt_build_list, "v16_rt_build_list",
                        {stg, mp.imm_i64(1, cur_line)}, true);
                    uint16_t sr = call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                        {mp.imm_i64(a, cur_line), keep_in_nursery(real_l), box_val(r)}, true);
                    mp.emit({.op = MachOp::MovReg, .dst = out_ar, .lhs = keep_in_nursery(sr), .py_line = cur_line});
                    mp.mark(done_ar, cur_line);
                    if (!stk.push_back(BVal::make_obj(out_ar))) return false;
                    break;
                }
                if (has_proven_all_f64_lists && a >= 13 && a < 26 && l.kind != BKind::Scalar) {
                    retry_without_proven_list_f64 = true;
                    return false;
                }
                if (!stk.push_back(eval_binary_op(a, l, r, raw_op, depth))) return false;
                break;
            }
            case COMPARE_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                if (!stk.push_back(eval_compare_op(a, l, r, raw_op))) return false;
                break;
            }
            case IS_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                auto is_non_none = [](const BVal& v) noexcept -> bool {
                    return v.kind == BKind::Scalar || v.kind == BKind::VirtTuple || v.kind == BKind::VirtStruct ||
                           v.kind == BKind::VirtSlice || v.kind == BKind::ListSliceView;
                };
                if ((l.known_const == Py_None && is_non_none(r)) || (r.known_const == Py_None && is_non_none(l))) {
                    const int64_t bv = a ? 1 : 0;
                    if (!stk.push_back(BVal::make_bool(mp.imm_i64(bv, cur_line), true, bv))) return false;
                    break;
                }
                if ((l.known_const == Py_None && r.kind == BKind::GuardedScalar) ||
                    (r.known_const == Py_None && l.kind == BKind::GuardedScalar)) {
                    uint16_t gv = (l.kind == BKind::GuardedScalar) ? l.aux_v1 : r.aux_v1;
                    uint16_t d = cmp_i64(a ? CondCode::Ne : CondCode::Eq, gv,
                                         const_pyobj(Py_None, "None"));
                    if (!stk.push_back(BVal::make_bool(d))) return false;
                    break;
                }
                const bool l_bool = (l.kind == BKind::Scalar && l.vt == ValType::Bool);
                const bool r_bool = (r.kind == BKind::Scalar && r.vt == ValType::Bool);
                if ((l.kind == BKind::PyObj || l_bool) && (r.kind == BKind::PyObj || r_bool)) {
                    uint16_t lv = (l_bool && r_bool) ? l.vreg : box_val(l);
                    uint16_t rv = (l_bool && r_bool) ? r.vreg : box_val(r);
                    uint16_t d = cmp_i64(a ? CondCode::Ne : CondCode::Eq, lv, rv);
                    if (!stk.push_back(BVal::make_bool(d))) return false;
                    break;
                }
                // Unboxed Int64/Float64 or virtual aggregates cannot preserve Python object identity via re-boxing:
                // refuse compilation cleanly so Stock CPython executes `is` / `is not` with exact identity semantics!
                return false;
            }
            case CONTAINS_OP: {
                if (stk.size() < 2) return false;
                BVal seq = pop1(), item = pop1();
                uint16_t r = call_rt_nonneg(&v16_rt_contains, "v16_rt_contains",
                    {box_val(seq), box_val(item), mp.imm_i64(a ? 1 : 0, cur_line)});
                if (!stk.push_back(BVal::make_bool(r))) return false;
                break;
            }
            case BUILD_TUPLE: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                if (a == 0) {
                    PyObject* et = PyTuple_New(0);
                    const bool ok_p = stk.push_back(
                        BVal::make_obj(const_pyobj(et, "empty_tuple"), et, &PyTuple_Type));
                    Py_DECREF(et);
                    if (!ok_p) return false;
                    break;
                }
                BVal vt;
                vt.kind = BKind::VirtTuple;
                vt.agg_n = uint8_t(a);
                for (int i = a - 1; i >= 0; --i) set_tuple_elem(vt, size_t(i), pop1());
                if (!stk.push_back(vt)) return false;
                break;
            }
            case BUILD_LIST: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                // Sound anonymous-stack fusion for `[x] * n` when immediately consumed by BINARY_OP 5 (*):
                // skips allocating a throwaway 1-element list (still materializes canonical `PyListObject*`
                // on the slow path for any non-int `n` with custom `__rmul__`, and never virtualizes stored lists!).
                if (a == 1 && ins_idx + 2 < dec_code.size() &&
                    !cfg.is_join(npc) && !cfg.is_join(dec_code[ins_idx + 1].npc)) {
                    const auto& n1 = dec_code[ins_idx + 1];
                    const auto& n2 = dec_code[ins_idx + 2];
                    if (n2.base_op == BINARY_OP && n2.arg == 5 &&
                        (n1.base_op == LOAD_SMALL_INT || n1.base_op == LOAD_CONST ||
                         n1.base_op == LOAD_FAST || n1.base_op == LOAD_FAST_BORROW)) {
                        BVal cnt_v{};
                        bool have_cnt = false;
                        if (n1.base_op == LOAD_SMALL_INT) {
                            cnt_v = BVal::make_i64(mp.imm_i64(n1.arg, cur_line), true, n1.arg);
                            have_cnt = true;
                        } else if (n1.base_op == LOAD_CONST && n1.arg >= 0 && n1.arg < PyTuple_GET_SIZE(co->co_consts)) {
                            PyObject* co_c = PyTuple_GET_ITEM(co->co_consts, n1.arg);
                            if (PyLong_CheckExact(co_c) && !PyBool_Check(co_c)) {
                                cnt_v = load_const_val(co_c);
                                have_cnt = (cnt_v.kind == BKind::Scalar && cnt_v.vt == ValType::Int64);
                            }
                        } else if (n1.base_op == LOAD_FAST || n1.base_op == LOAD_FAST_BORROW) {
                            if (local_valid[size_t(n1.arg)]) {
                                cnt_v = cur_locals[size_t(n1.arg)];
                                have_cnt = (cnt_v.kind == BKind::Scalar && (cnt_v.vt == ValType::Int64 || cnt_v.vt == ValType::Bool));
                            } else if (homes[size_t(n1.arg)].kind == HomeKind::Int64 || homes[size_t(n1.arg)].kind == HomeKind::Bool) {
                                cnt_v = load_from_home(homes[size_t(n1.arg)]);
                                have_cnt = true;
                            }
                        }
                        if (have_cnt && cnt_v.kind == BKind::Scalar &&
                            (cnt_v.vt == ValType::Int64 || cnt_v.vt == ValType::Bool)) {
                            uint16_t item0 = box_val(pop1());
                            uint16_t rl = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_list_repeat_one),
                                                      "v16_rt_list_repeat_one", {item0, cnt_v.vreg}, n2.py_line);
                            mp.emit({.op = MachOp::BranchZero, .lhs = rl, .target_label = lbl_callee_exc, .py_line = n2.py_line});
                            ++unit.fast_ops;
                            if (!stk.push_back(BVal::make_obj(keep_in_nursery(rl), nullptr, &PyList_Type))) return false;
                            ins_idx += 2;
                            break;
                        }
                    }
                }
                // Straight-line basic-block fusion for `[const_or_scalar] * (expr)` (e.g., `[None] * (random.next() % 10 + 1)`):
                // proven never aliased, stored, copied, or passed before `BINARY_OP 5 (*)`, with canonical fallback on non-int RHS!
                if (a == 1 && pending_anon_list1_n < pending_anon_list1.size() &&
                    (stk.back().known_const != nullptr || stk.back().kind == BKind::Scalar)) {
                    int rel = 0;
                    bool fused_mul = false;
                    const size_t scan_lim = std::min(dec_code.size(), ins_idx + 17);
                    for (size_t j = ins_idx + 1; j < scan_lim; ++j) {
                        const auto& dj = dec_code[j];
                        if (cfg.is_join(dj.pc)) break;
                        if (rel == 1 && dj.base_op == BINARY_OP && dj.arg == 5) {
                            fused_mul = true;
                            break;
                        }
                        int pops = -1, pushes = 0;
                        switch (dj.base_op) {
                            case LOAD_SMALL_INT: case LOAD_CONST: case LOAD_COMMON_CONSTANT:
                            case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                            case PUSH_NULL:
                                pops = 0; pushes = 1; break;
                            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                                pops = 0; pushes = 2; break;
                            case LOAD_GLOBAL:
                                pops = 0; pushes = (dj.arg & 1) ? 2 : 1; break;
                            case LOAD_ATTR:
                                pops = 1; pushes = (dj.arg & 1) ? 2 : 1; break;
                            case CALL:
                                pops = dj.arg + 2; pushes = 1; break;
                            case BINARY_OP:
                                pops = 2; pushes = 1; break;
                            case UNARY_NEGATIVE: case UNARY_INVERT: case UNARY_NOT: case TO_BOOL:
                                pops = 1; pushes = 1; break;
                            default:
                                break;
                        }
                        if (pops < 0 || pops > rel) break;
                        rel = rel - pops + pushes;
                    }
                    if (fused_mul) {
                        const BVal elem = pop1();
                        pending_anon_list1[pending_anon_list1_n++] = {stk.size(), elem};
                        if (!stk.push_back(BVal::make_pad())) return false;
                        break;
                    }
                }
                if (!emit_build_from_stack(a, &v16_rt_build_list, "v16_rt_build_list",
                                           a, &PyList_Type)) return false;
                break;
            }
            case BUILD_MAP:
                if (a < 0 || a > 4 || int(stk.size()) < a * 2) return false;
                if (!emit_build_from_stack(a * 2, &v16_rt_build_map, "v16_rt_build_map",
                                           a, &PyDict_Type)) return false;
                break;
            case LIST_APPEND: {
                if (a < 1 || int(stk.size()) < a + 1) return false;
                if (!no_observable_mutations) seen_side_effect = true;
                BVal item = pop1();
                const BVal& lst = stk[stk.size() - size_t(a)];
                (void)call_rt_nz(
                    &v16_rt_list_append, "v16_rt_list_append", {box_val(lst), box_val(item)});
                break;
            }
            case UNPACK_SEQUENCE: {
                if (stk.empty() || a < 0 || a > 8) return false;
                BVal seq = pop1();
                if (seq.kind == BKind::VirtTuple && seq.agg_n == a) {
                    for (int i = a - 1; i >= 0; --i) {
                        if (!stk.push_back(tuple_elem(seq, size_t(i)))) return false;
                    }
                    break;
                }
                uint16_t so = box_val(seq);
                std::array<uint16_t, 8> raw{};
                auto emit_unpack_rt = [&](bool cold) {
                    seen_side_effect = true;
                    uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                    (void)call_rt_nz(&v16_rt_unpack_seq, "v16_rt_unpack_seq",
                                     {so, stg, mp.imm_i64(a, cur_line)}, cold);
                    return stg;
                };
                if (a >= 1 && a <= 4 &&
                    (raw_op == UNPACK_SEQUENCE_TWO_TUPLE || raw_op == UNPACK_SEQUENCE_TUPLE ||
                     raw_op == UNPACK_SEQUENCE_LIST)) {
                    const bool is_tup = (raw_op != UNPACK_SEQUENCE_LIST);
                    PyTypeObject* exp_tp = is_tup ? &PyTuple_Type : &PyList_Type;
                    const bool bail_on_slow = can_bail();
                    uint16_t slow_u = bail_on_slow ? lbl_bail_type : mp.new_label();
                    uint16_t done_u = bail_on_slow ? 0 : mp.new_label();
                    for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.new_vreg(false);
                    emit_guard_type(so, exp_tp, slow_u, is_tup ? "PyTuple_Type" : "PyList_Type");
                    mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(so, abi::PYVAR_SIZE_OFF, cur_line),
                                  a, slow_u, cur_line);
                    uint16_t items_base = is_tup ? so : mp.ld_i64(so, abi::PYLIST_ITEM_OFF,
                                                                  cur_line);
                    int32_t base_off = is_tup ? abi::PYTUPLE_ITEM_OFF : 0;
                    for (int i = 0; i < a; ++i) {
                        mov_i64(raw[size_t(i)], mp.ld_i64(items_base, base_off + i * 8, cur_line));
                    }
                    ++unit.fast_ops;
                    if (!bail_on_slow) {
                        mp.jmp(done_u, cur_line);
                        mp.mark(slow_u, cur_line);
                        uint16_t stg = emit_unpack_rt(true);
                        for (int i = 0; i < a; ++i) {
                            mov_i64(raw[size_t(i)],
                                    keep_in_nursery(mp.ld_i64(stg, i * 8, cur_line)));
                        }
                        mp.mark(done_u, cur_line);
                    }
                    for (int i = a - 1; i >= 0; --i) {
                        BVal bo = make_borrowed_obj(raw[size_t(i)]);
                        BVal ev = (can_bail() && seq.elem_vt == ValType::Float64)
                            ? BVal::make_f64(to_f64_ic_safe(bo))
                            : ((can_bail() && seq.elem_vt == ValType::Int64)
                                   ? BVal::make_i64(to_i64(bo)) : bo);
                        if (!stk.push_back(ev)) return false;
                    }
                } else {
                    uint16_t stg = emit_unpack_rt(false);
                    for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.ld_i64(stg, i * 8, cur_line);
                    for (int i = a - 1; i >= 0; --i) {
                        if (!stk.push_back(BVal::make_obj(keep_in_nursery(raw[size_t(i)])))) {
                            return false;
                        }
                    }
                }
                break;
            }
            case GET_ITER: {
                if (stk.empty()) return false;
                BVal seq = pop1();
                if (seq.kind == BKind::RangeIter || seq.kind == BKind::ListIter) {
                    if (!stk.push_back(seq) || !stk.push_back(BVal::make_pad())) return false;
                    break;
                }
                if (seq.kind == BKind::PyObj && seq.exact_tp == &PyList_Type &&
                    (can_bail() || seq.proven_list_f64)) {
                    if (!stk.push_back(make_list_iter(seq, 0)) ||
                        !stk.push_back(BVal::make_pad())) return false;
                    break;
                }
                if (!no_observable_mutations) seen_side_effect = true;
                uint16_t it_o = call_rt_nz(&v16_rt_get_iter, "v16_rt_get_iter", {box_val(seq)});
                int is = alloc_pyslot(); store_pyslot(is, it_o);
                emit_inline_decref(it_o);
                BVal git; git.kind = BKind::GenIter; git.pyslot = is;
                if (!stk.push_back(git) || !stk.push_back(BVal::make_pad())) return false;
                break;
            }
            case FOR_ITER: {
                if (stk.size() < 2) return false;
                const BVal it = stk[stk.size() - 2];
                const Py_ssize_t tpc = npc + a;
                if (!stk.push_back(BVal::make_pad())) return false;
                if (!sync_to_join(tpc)) return false;
                stk.pop_back();
                if (it.kind == BKind::RangeIter) {
                    mp.br_cmp(it.pos_step ? CondCode::Ge : CondCode::Le, it.vreg, it.aux_v1, pc_lbl[size_t(tpc)], cur_line);
                    uint16_t cur_val = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = cur_val, .lhs = it.vreg, .py_line = cur_line});
                    if (it.has_ci && (it.ci == 1 || it.ci == -1)) {
                        mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = mp.bin_i64(MachOp::AddI64, it.vreg, it.aux_v2, cur_line), .py_line = cur_line});
                    } else {
                        // Guard |step| >= 2 against signed 64-bit wraparound (clamps next it.vreg = stop on overflow!)
                        uint16_t step_ovf = mp.new_label(), step_ok = mp.new_label();
                        uint16_t nxt = mp.new_vreg(false);
                        mp.emit({.op = MachOp::AddI64Ovf, .dst = nxt, .lhs = it.vreg, .rhs = it.aux_v2, .target_label = step_ovf, .py_line = cur_line});
                        mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = nxt, .py_line = cur_line});
                        mp.jmp(step_ok, cur_line);
                        mp.mark(step_ovf, cur_line);
                        mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = it.aux_v1, .py_line = cur_line});
                        mp.mark(step_ok, cur_line);
                    }
                    ++unit.fast_ops;
                    if (!stk.push_back(BVal::make_i64(cur_val, false, 0, it.i64_bound))) return false;
                } else if (it.kind == BKind::ListIter) {
                    uint16_t lo = load_pyslot(it.pyslot);
                    uint16_t sz = mp.ld_i64(lo, abi::PYVAR_SIZE_OFF, cur_line);
                    mp.br_cmp(CondCode::Ge, it.vreg, sz, pc_lbl[size_t(tpc)], cur_line);
                    uint16_t cur_idx = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = cur_idx, .lhs = it.vreg, .py_line = cur_line});
                    uint16_t raw = mp.ld_i64(emit_list_slot_ptr(lo, cur_idx), 0, cur_line);
                    mov_i64(it.vreg, mp.add_imm(cur_idx, 1, cur_line));
                    BVal ev = (it.proven_list_f64 && it.elem_vt == ValType::Float64)
                        ? BVal::make_f64(mp.ld_f64(raw, abi::PYFLOAT_FVAL_OFF, cur_line))
                        : (can_bail() && it.elem_vt == ValType::Float64)
                            ? BVal::make_f64(
                                  emit_unbox_f64(mp, raw, ok_slot, lbl_bail_type, cur_line, false))
                            : (can_bail() && it.elem_vt == ValType::Int64)
                                ? BVal::make_i64(
                                      emit_unbox_i64(mp, raw, ok_slot, lbl_bail_type, cur_line))
                                : make_borrowed_obj(raw);
                    ++unit.fast_ops;
                    if (it.slice_mask == 1) {
                        BVal vt;
                        vt.kind = BKind::VirtTuple;
                        vt.agg_n = 2;
                        vt.agg_v[0] = cur_idx;
                        vt.agg_vt[0] = ValType::Int64;
                        set_tuple_elem(vt, 1, ev);
                        if (!stk.push_back(vt)) return false;
                    } else if (!stk.push_back(ev)) return false;
                } else if (it.kind == BKind::GenIter) {
                    if (!no_observable_mutations) seen_side_effect = true;
                    uint16_t nx = call_rt_nz(
                        &v16_rt_iter_next, "v16_rt_iter_next", {load_pyslot(it.pyslot)});
                    mp.br_cmp_imm(CondCode::Eq, nx, 1, pc_lbl[size_t(tpc)], cur_line);
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(nx)))) return false;
                } else return false;
                break;
            }
            case CALL: case CALL_KW: {
                PyObject* kwn = nullptr;
                if (b == CALL_KW) {
                    if (stk.empty()) return false;
                    BVal kwv = pop1();
                    if (!kwv.known_const || !PyTuple_Check(kwv.known_const)) return false;
                    kwn = kwv.known_const;
                }
                if (int(stk.size()) < a + 2) return false;
                ArenaVec<BVal> pargs(arena);
                if (!pargs.resize(static_cast<size_t>(a))) return false;
                for (int i = a - 1; i >= 0; --i) pargs[size_t(i)] = pop1();
                BVal self_v = pop1(), fn_v = pop1();
                const uint8_t next_b = (ins_idx + 1 < dec_code.size()) ? dec_code[ins_idx + 1].base_op : 0;
                const int64_t step_c = (a == 3 && pargs[2].has_ci) ? pargs[2].ci : 1;
                const auto is_rng_arg = [&](const BVal& v) noexcept {
                    return (v.kind == BKind::Scalar &&
                            (v.vt == ValType::Int64 || v.vt == ValType::Bool)) ||
                           (step_c > 0 && v.exact_tp == &PyLong_Type &&
                            (v.kind == BKind::PyObj ||
                             (v.kind == BKind::GuardedScalar && v.vt == ValType::Int64)));
                };
                const bool range_args_safe = can_bail() ||
                    ((a == 1 && is_rng_arg(pargs[0])) ||
                     ((a == 2 || a == 3) && is_rng_arg(pargs[0]) && is_rng_arg(pargs[1])));
                if (!kwn && self_v.kind == BKind::NullMarker &&
                    fn_v.known_const == reinterpret_cast<PyObject*>(&PyRange_Type) &&
                    next_b == GET_ITER && !cfg.is_join(npc) && range_args_safe &&
                    (a == 1 || a == 2 || (a == 3 && pargs[2].has_ci && pargs[2].ci != 0))) {
                    auto unbox_rng = [&](const BVal& v, bool is_stop, uint16_t stop_v) {
                        if (v.kind == BKind::Scalar || can_bail()) return to_i64(v);
                        uint16_t slow_r = mp.new_label();
                        uint16_t py_r = (v.kind == BKind::GuardedScalar) ? v.aux_v1 : v.vreg;
                        return join_vreg(false, emit_guard_i64_operand(v, slow_r), slow_r, [&] {
                            uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
                            uint16_t sv = call_rt(&v16_rt_unbox_i64_slow, "v16_rt_unbox_i64_slow",
                                                  {py_r, ok_p}, true);
                            uint16_t sgn = mp.bin_i64(
                                MachOp::AndI64, mp.ld_i64(py_r, abi::PYLONG_LV_TAG_OFF, cur_line),
                                mp.imm_i64(3, cur_line), cur_line);
                            uint16_t cl = select_i64(
                                mp.imm_i64(INT64_MIN, cur_line),
                                is_stop ? mp.imm_i64(INT64_MAX, cur_line) : stop_v,
                                cmp_i64(CondCode::Eq, sgn, mp.imm_i64(2, cur_line)));
                            return select_i64(sv, cl, mp.ld_i64(ok_p, 0, cur_line));
                        });
                    };
                    uint16_t stop_i = unbox_rng(pargs[a == 1 ? 0 : 1], true, 0);
                    uint16_t start_i = (a == 1) ? mp.imm_i64(0, cur_line)
                                                : unbox_rng(pargs[0], false, stop_i);
                    uint16_t cur_v = mp.new_vreg(false);
                    mov_i64(cur_v, start_i);
                    auto arg_bd = [](const BVal& v) noexcept {
                        return (v.kind != BKind::Scalar) ? I64Bound::Unknown
                             : (v.vt == ValType::Bool)   ? I64Bound::Fits29 : v.i64_bound;
                    };
                    if (!stk.push_back(BVal{
                            .kind = BKind::RangeIter, .vreg = cur_v, .has_ci = true,
                            .i64_bound = widen_i64_bound(
                                (a == 1) ? I64Bound::Fits29 : arg_bd(pargs[0]),
                                arg_bd(pargs[a == 1 ? 0 : 1])),
                            .ci = step_c, .aux_v1 = stop_i,
                            .aux_v2 = mp.imm_i64(step_c, cur_line), .pos_step = (step_c > 0)})) {
                        return false;
                    }
                    break;
                }
                if (!kwn && a == 1 && self_v.kind == BKind::NullMarker &&
                    fn_v.known_const == reinterpret_cast<PyObject*>(&PyEnum_Type) &&
                    next_b == GET_ITER && !cfg.is_join(npc) && can_bail() &&
                    pargs[0].kind == BKind::PyObj && pargs[0].exact_tp == &PyList_Type) {
                    BVal arg0 = pargs[0]; arg0.proven_list_f64 = false;
                    if (!stk.push_back(make_list_iter(arg0, 1))) return false;
                    break;
                }
                pin_borrowed_before_mutation();
                const bool discard_res = (next_b == POP_TOP && !cfg.is_join(npc));
                BVal cv = eval_call(fn_v, self_v, pargs.span(), kwn, mut_attrs, depth, discard_res);
                if (cv.kind == BKind::NullMarker) return false;
                if (!stk.push_back(cv)) return false;
                break;
            }
            case CALL_INTRINSIC_1: {
                if (stk.empty()) return false;
                if (a == 5) break; // INTRINSIC_UNARY_POSITIVE (+x)
                if (a == 6) {      // INTRINSIC_LIST_TO_TUPLE
                    BVal l = pop1();
                    uint16_t t = call_rt_nz(&PySequence_Tuple, "PySequence_Tuple", {box_val(l)});
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(t), nullptr, &PyTuple_Type))) return false;
                    break;
                }
                return false;
            }
            case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: {
                if (stk.empty()) return false;
                BVal cv = pop1();
                const Py_ssize_t tpc = npc + a;
                uint16_t cond_v = to_truthy_i64(cv);
                if (!sync_to_join(tpc)) return false;
                mp.emit({.op = (b == POP_JUMP_IF_TRUE) ? MachOp::BranchNonZero : MachOp::BranchZero,
                         .lhs = cond_v, .target_label = pc_lbl[size_t(tpc)], .py_line = cur_line});
                break;
            }
            case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE: {
                if (stk.empty()) return false;
                BVal cv = pop1();
                const Py_ssize_t tpc = npc + a;
                if (cv.kind == BKind::Scalar || cv.kind == BKind::VirtTuple || cv.kind == BKind::VirtStruct) {
                    if (b == POP_JUMP_IF_NOT_NONE) {
                        if (!sync_to_join(tpc)) return false;
                        mp.jmp(pc_lbl[size_t(tpc)], cur_line);
                        dead = true;
                    }
                    break;
                }
                uint16_t py = (cv.kind == BKind::GuardedScalar) ? cv.aux_v1 : box_val(cv);
                uint16_t none_v = const_pyobj(Py_None, "None");
                if (!sync_to_join(tpc)) return false;
                mp.br_cmp((b == POP_JUMP_IF_NONE) ? CondCode::Eq : CondCode::Ne, py, none_v,
                          pc_lbl[size_t(tpc)], cur_line);
                break;
            }
            case JUMP_FORWARD: {
                const Py_ssize_t tpc = npc + a;
                if (!sync_to_join(tpc)) return false;
                mp.jmp(pc_lbl[size_t(tpc)], cur_line);
                dead = true;
                break;
            }
            case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT: {
                const Py_ssize_t tpc = npc - a;
                if (seen_side_effect && tpc >= 0 && size_t(tpc) < pc_slots && !hdr_se_at_entry[size_t(tpc)]) {
                    if (depth == 0 && forced_se_hdrs && forced_se_hdr_n && *forced_se_hdr_n < forced_se_hdrs->size()) {
                        (*forced_se_hdrs)[(*forced_se_hdr_n)++] = uint32_t(tpc);
                        retry_with_se_loop_hdr = true;
                    }
                    return false;
                }
                if (!sync_to_join(tpc)) return false;
                mp.jmp(pc_lbl[size_t(tpc)], cur_line);
                dead = true;
                break;
            }
            case RAISE_VARARGS: {
                if (a > 1 || int(stk.size()) < a) return false;
                uint16_t exc = (a == 1) ? box_val(pop1()) : mp.imm_i64(0, cur_line);
                (void)call_rt(&v16_rt_raise_exc, "v16_rt_raise_exc", {exc}, true);
                mp.jmp(lbl_callee_exc, cur_line);
                dead = true;
                break;
            }
            case RETURN_VALUE: {
                if (stk.empty()) return false;
                BVal rv = pop1();
                if (depth == 0) {
                    uint16_t ro = box_owned_ret(rv);
                    emit_ssa_rec(SsaOp::RetPyObj, ValType::PyObj);
                    mp.emit({.op = MachOp::MovReg, .dst = v_ret_obj, .lhs = ro, .py_line = cur_line});
                    mp.jmp(lbl_func_ret, cur_line);
                } else {
                    if (rv.kind == BKind::GuardedScalar) rv = BVal::make_obj(box_val(rv));
                    ++inline_ret_count;
                    if (inline_ret_count == 1) {
                        if (rv.kind == BKind::Scalar) {
                            uint16_t mv = mp.new_vreg(rv.vt == ValType::Float64);
                            mp.emit({.op = (rv.vt == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = mv, .lhs = rv.vreg, .py_line = cur_line});
                            single_inline_ret = (rv.vt == ValType::Float64) ? BVal::make_f64(mv) : (rv.vt == ValType::Bool ? BVal::make_bool(mv) : BVal::make_i64(mv));
                        } else if (rv.kind == BKind::PyObj) {
                            uint16_t mv = mp.new_vreg(false);
                            mp.emit({.op = MachOp::MovReg, .dst = mv, .lhs = rv.vreg, .py_line = cur_line});
                            single_inline_ret = BVal::make_obj(mv, nullptr, rv.exact_tp, rv.elem_vt, nullptr, rv.borrowed);
                        } else {
                            single_inline_ret = rv;
                        }
                    } else if (single_inline_ret.kind == BKind::Scalar && rv.kind == BKind::Scalar && single_inline_ret.vt == rv.vt) {
                        mp.emit({.op = (rv.vt == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg,
                                 .dst = single_inline_ret.vreg, .lhs = rv.vreg, .py_line = cur_line});
                    } else if (single_inline_ret.kind == BKind::PyObj && (rv.kind == BKind::PyObj || rv.kind == BKind::Scalar)) {
                        uint16_t ro = box_val(rv);
                        mp.emit({.op = MachOp::MovReg, .dst = single_inline_ret.vreg, .lhs = ro, .py_line = cur_line});
                        if (single_inline_ret.exact_tp != rv.exact_tp) single_inline_ret.exact_tp = nullptr;
                        single_inline_ret.borrowed = true;
                    } else {
                        return false;
                    }
                    mp.jmp(inline_done_lbl, cur_line);
                }
                dead = true;
                break;
            }
            default:
                if (inspect_mode && unit.inspect_data) {
                    unit.inspect_data->missed_opts.push_back({cur_line, uint32_t(pc * 2), "mixed_ssa", "UNSUPPORTED_OPCODE", std::to_string(b)});
                }
                return false;
        }
    }

    if (arena.oom() || retry_without_sroa || (depth == 0 && emitted_forbidden_bail)) return false;
    if (depth > 0) {
        mp.mark(inline_done_lbl, cur_line);
        if (inline_ret_count == 0) return false;
        out_inline_ret = single_inline_ret;
    }
    return true;
}

MixedSsaState* init_mixed_compiler(
    void* buf, CompileArena& ar, PyFunctionObject* fn, PyCodeObject* co,
    CompiledPyUnit& u, bool box_joins, bool en_sroa, bool inspect) {
    return ::new (buf) MixedSsaCompiler(ar, fn, co, u, box_joins, en_sroa, inspect);
}

void destroy_mixed_compiler(MixedSsaState* st) noexcept {
    if (st) static_cast<MixedSsaCompiler*>(st)->~MixedSsaCompiler();
}

bool compile_root_frame(
    MixedSsaState& st, PyFunctionObject* fn, PyCodeObject* co,
    std::span<const BVal> init_args, uint64_t root_join_live,
    uint64_t must_pyslot_mask, const ArenaHashSet<std::string_view>& mut_attrs,
    const BytecodeCfg& root_cfg) {
    auto& comp = static_cast<MixedSsaCompiler&>(st);
    ArenaVec<LocalHome> root_homes(comp.arena);
    if (!root_homes.resize(init_args.size())) return false;
    for (size_t i = 0; i < init_args.size(); ++i) {
        if (!((root_join_live >> i) & 1ULL)) continue;
        const BVal& ia = init_args[i];
        const bool force_ps = ((must_pyslot_mask >> i) & 1ULL) != 0;
        LocalHome& rh = root_homes[i];
        if (!force_ps && ia.kind == BKind::Scalar) {
            rh.kind = MixedSsaCompiler::scalar_home(ia.vt);
            rh.vreg = comp.mp.new_vreg(ia.vt == ValType::Float64);
            if (!((root_cfg.all_defs >> i) & 1ULL)) rh.i64_bound = ia.i64_bound;
            comp.store_to_home(rh, ia);
        } else if (!force_ps && !((root_cfg.all_defs >> i) & 1ULL)) {
            MixedSsaCompiler::init_borrowed_home(rh, ia);
            rh.proven_list_f64 = ia.proven_list_f64;
        } else {
            rh.kind = HomeKind::PySlot; rh.pyslot = comp.alloc_pyslot();
            rh.exact_tp = ia.exact_tp; rh.sample_inst = ia.sample_inst;
            rh.elem_vt = ia.elem_vt;
            comp.store_to_home(rh, ia);
        }
    }
    if (comp.self_rec_has_side_effects) comp.seen_side_effect = true;
    BVal unused_ret;
    return comp.compile_frame(fn, co, init_args, root_homes.span(),
                              mut_attrs, 0, unused_ret, &root_cfg);
}

} // namespace v16::detail
