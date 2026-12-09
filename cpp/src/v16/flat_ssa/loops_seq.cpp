// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include "tiled_loops.hpp"

namespace v16::detail {

BVal MixedSsaCompiler::make_list_iter(const BVal& seq, uint8_t enum_mask) {
    if (!seq.proven_list_f64)emit_guard_type(seq.vreg, &PyList_Type, lbl_bail_type, "PyList_Type");
    int ls = alloc_pyslot();
    store_pyslot(ls, seq.vreg);
    uint16_t idx_v = mp.new_vreg(false);
    mov_imm(idx_v, 0);
    BVal lit;
    lit.kind = BKind::ListIter; lit.vreg = idx_v; lit.pyslot = ls;
    lit.elem_vt = seq.elem_vt; lit.proven_list_f64 = seq.proven_list_f64;
    lit.slice_mask = enum_mask;
    return lit;
}

bool MixedSsaCompiler::eval_anon_list_repeat(FrameEnv& f, const BVal& r, int a) {
    const BVal elem = f.pending_anon_list1[--f.pending_anon_list1_n].elem;
    uint16_t slow_ar = mp.new_label(), done_ar = mp.new_label(), out_ar = mp.new_vreg(false);
    uint16_t item0 = box_val(elem);
    uint16_t cnt_v = kInvalidVReg;
    if (r.kind == BKind::Scalar && (r.vt == ValType::Int64 || r.vt == ValType::Bool)) {
        cnt_v = r.vreg;
    } else if (r.kind == BKind::PyObj) {
        cnt_v = emit_try_unbox_1digit_i64(r.vreg, slow_ar);
    } else {
        mp.jmp(slow_ar, cur_line);
    }
    if (cnt_v != kInvalidVReg) {
        uint16_t rl = call_rt_nz(&v16_rt_list_repeat_one, "v16_rt_list_repeat_one", {item0, cnt_v});
        mp.emit({.op = MachOp::MovReg, .dst = out_ar, .lhs = keep_in_nursery(rl), .py_line = cur_line});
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
    return f.stk.push_back(BVal::make_obj(out_ar));
}

int MixedSsaCompiler::try_eval_iter_call(FrameEnv& f, size_t ins_idx, const BVal& fn_v,
                                         const BVal& self_v, std::span<const BVal> pargs) {
    const Py_ssize_t npc = f.dec_code[ins_idx].npc;
    const int a = int(pargs.size());
    const uint8_t next_b = (ins_idx + 1 < f.dec_code.size()) ? f.dec_code[ins_idx + 1].base_op : 0;
    const int64_t step_c = (a == 3 && pargs[2].has_ci) ? pargs[2].ci : 1;
    const auto is_rng_arg = [&](const BVal& v) noexcept {
        return (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) ||
               (step_c > 0 && v.kind == BKind::PyObj && v.exact_tp == &PyLong_Type);
    };
    const bool range_args_safe = can_bail() || ((a == 1 && is_rng_arg(pargs[0])) ||
         ((a == 2 || a == 3) && is_rng_arg(pargs[0]) && is_rng_arg(pargs[1])));
    if (self_v.kind == BKind::NullMarker &&
        fn_v.known_const == reinterpret_cast<PyObject*>(&PyRange_Type) &&
        next_b == GET_ITER && !f.cfg.is_join(npc) && range_args_safe &&
        (a == 1 || a == 2 || (a == 3 && pargs[2].has_ci && pargs[2].ci != 0))) {
        auto unbox_rng = [&](const BVal& v, bool is_stop, uint16_t stop_v) {
            if (v.kind == BKind::Scalar || can_bail()) return to_i64(v);
            uint16_t slow_r = mp.new_label();
            return join_vreg(false, emit_try_unbox_1digit_i64(v.vreg, slow_r), slow_r, [&] {
                uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
                uint16_t sv = call_rt(&v16_rt_unbox_i64_slow, "v16_rt_unbox_i64_slow",
                                      {v.vreg, ok_p}, true);
                uint16_t sgn = mp.bin_i64(
                    MachOp::AndI64, mp.ld_i64(v.vreg, abi::PYLONG_LV_TAG_OFF, cur_line),
                    mp.imm_i64(3, cur_line), cur_line);
                uint16_t cl = select_i64(mp.imm_i64(INT64_MIN, cur_line),
                    is_stop ? mp.imm_i64(INT64_MAX, cur_line) : stop_v,
                    cmp_i64(CondCode::Eq, sgn, mp.imm_i64(2, cur_line)));
                return select_i64(sv, cl, mp.ld_i64(ok_p, 0, cur_line));
            });
        };
        uint16_t stop_i = unbox_rng(pargs[a == 1 ? 0 : 1], true, 0);
        uint16_t start_i = (a == 1) ? mp.imm_i64(0, cur_line) : unbox_rng(pargs[0], false, stop_i);
        uint16_t cur_v = mp.new_vreg(false);
        mov_i64(cur_v, start_i);
        auto arg_bd = [](const BVal& v) noexcept {
            return (v.kind != BKind::Scalar) ? I64Bound::Unknown
                 : (v.vt == ValType::Bool)   ? I64Bound::Fits29 : v.i64_bound;
        };
        if (!f.stk.push_back(BVal{
                .kind = BKind::RangeIter, .vreg = cur_v, .has_ci = true,
                .i64_bound = widen_i64_bound((a == 1) ? I64Bound::Fits29 : arg_bd(pargs[0]),
                    arg_bd(pargs[a == 1 ? 0 : 1])), .ci = step_c, .aux_v1 = stop_i,
                .aux_v2 = mp.imm_i64(step_c, cur_line), .pos_step = (step_c > 0)})) {
            return -1;
        }
        return 1;
    }
    if (a == 1 && self_v.kind == BKind::NullMarker &&
        fn_v.known_const == reinterpret_cast<PyObject*>(&PyEnum_Type) &&
        next_b == GET_ITER && !f.cfg.is_join(npc) && can_bail() &&
        pargs[0].kind == BKind::PyObj && pargs[0].exact_tp == &PyList_Type) {
        BVal arg0 = pargs[0]; arg0.proven_list_f64 = false;
        if (!f.stk.push_back(make_list_iter(arg0, 1))) return -1;
        return 1;
    }
    return 0;
}

bool MixedSsaCompiler::eval_seq_op(FrameEnv& f, size_t& ins_idx) {
    const auto& ins = f.dec_code[ins_idx];
    const Py_ssize_t npc = ins.npc;
    const uint8_t raw_op = ins.raw_op, b = ins.base_op;
    const int a = ins.arg;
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
        for (int i = pop_cnt - 1; i >= 0; --i) items[size_t(i)] = box_val(f.pop1());
        uint16_t stg = stage_qwords_to_vc({items.data(), size_t(pop_cnt)});
        uint16_t r = call_rt_nz(rt_fn, sym, {stg, mp.imm_i64(rt_arg, cur_line)});
        return f.stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, tp));
    };
    switch (b) {
        case POP_ITER: {
            if (f.stk.size() < 2) return false;
            f.stk.pop_back();
            BVal it = f.pop1();
            if ((it.kind == BKind::GenIter || it.kind == BKind::ListIter) && it.pyslot >= 0)
                store_pyslot(it.pyslot, mp.imm_i64(0, cur_line));
            break;
        }
        case BINARY_SLICE: {
            if (f.stk.size() < 3) return false;
            BVal stop = f.pop1(), start = f.pop1(), cont = f.pop1();
            const bool is_lst = (cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type);
            uint16_t r = (is_lst && start.known_const == Py_None && stop.known_const == Py_None)
                ? call_rt_nz(&v16_rt_list_slice_full, "v16_rt_list_slice_full", {cont.vreg})
                : call_rt_nz(&v16_rt_binary_slice, "v16_rt_binary_slice",
                             {box_val(cont), box_val(start), box_val(stop)});
            BVal res = BVal::make_obj(keep_in_nursery(r), nullptr, is_lst ? &PyList_Type : nullptr,
                                      is_lst ? cont.elem_vt : ValType::Unknown);
            if (!f.stk.push_back(res)) return false;
            break;
        }
        case STORE_SLICE: {
            if (f.stk.size() < 4) return false;
            pin_borrowed_before_mutation(f);
            if (!no_observable_mutations) seen_side_effect = true;
            BVal stop = f.pop1(), start = f.pop1(), cont = f.pop1(), val = f.pop1();
            const bool s_none = (start.known_const == Py_None);
            const bool e_none = (stop.known_const == Py_None);
            const bool s_i64 = (start.kind == BKind::Scalar && (start.vt == ValType::Int64 || start.vt == ValType::Bool));
            const bool e_i64 = (stop.kind == BKind::Scalar && (stop.vt == ValType::Int64 || stop.vt == ValType::Bool));
            if (val.kind == BKind::ListSliceView && cont.kind == BKind::PyObj && (s_none || s_i64) && (e_none || e_i64)) {
                uint8_t d_mask = (s_none ? 1u : 0u) | (e_none ? 2u : 0u);
                uint16_t ds_v = s_i64 ? start.vreg : mp.imm_i64(0, cur_line);
                uint16_t de_v = e_i64 ? stop.vreg : mp.imm_i64(0, cur_line);
                (void)call_rt_nz(&v16_rt_list_assign_slice_view, "v16_rt_list_assign_slice_view",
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
            if ((a != 2 && a != 3) || int(f.stk.size()) < a) return false;
            BVal step_b = (a == 3) ? f.pop1() : BVal::make_obj(const_pyobj(Py_None, "None"), Py_None);
            BVal stop_b = f.pop1(), start_b = f.pop1();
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
                if (!f.stk.push_back(vs)) return false;
                break;
            }
            uint16_t step_o = (a == 3) ? box_val(step_b) : mp.imm_i64(0, cur_line);
            uint16_t sl = call_rt_nz(&v16_rt_build_slice, "v16_rt_build_slice",
                {box_val(start_b), box_val(stop_b), step_o});
            if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(sl)))) return false;
            break;
        }
        case BUILD_SET:
            if (a < 0 || a > 8 || int(f.stk.size()) < a) return false;
            if (!emit_build_from_stack(a, &v16_rt_build_set, "v16_rt_build_set",
                                       a, &PySet_Type)) return false;
            break;
        case SET_ADD: {
            if (a < 1 || int(f.stk.size()) < a + 1) return false;
            seen_side_effect = true;
            BVal item = f.pop1();
            const BVal& st = f.stk[f.stk.size() - size_t(a)];
            (void)call_rt_nz(&v16_rt_set_add, "v16_rt_set_add", {box_val(st), box_val(item)});
            break;
        }
        case MAP_ADD: {
            if (a < 1 || int(f.stk.size()) < a + 2) return false;
            seen_side_effect = true;
            BVal val = f.pop1(), key = f.pop1();
            const BVal& mp_d = f.stk[f.stk.size() - size_t(a)];
            (void)call_rt_nz(
                &v16_rt_map_add, "v16_rt_map_add", {box_val(mp_d), box_val(key), box_val(val)});
            break;
        }
        case BUILD_TUPLE: {
            if (a < 0 || a > 8 || int(f.stk.size()) < a) return false;
            if (a == 0) {
                PyObject* et = PyTuple_New(0);
                const bool ok_p = f.stk.push_back(
                    BVal::make_obj(const_pyobj(et, "empty_tuple"), et, &PyTuple_Type));
                Py_DECREF(et);
                if (!ok_p) return false;
                break;
            }
            BVal vt;
            vt.kind = BKind::VirtTuple;
            vt.agg_n = uint8_t(a);
            for (int i = a - 1; i >= 0; --i) set_tuple_elem(vt, size_t(i), f.pop1());
            if (!f.stk.push_back(vt)) return false;
            break;
        }
        case BUILD_LIST: {
            if (a < 0 || a > 8 || int(f.stk.size()) < a) return false;
            // Sound anonymous-stack fusion for `[x] * n` when immediately consumed by BINARY_OP 5 (*):
            // skips allocating a throwaway 1-element list (still materializes canonical `PyListObject*`
            // on the slow path for any non-int `n` with custom `__rmul__`, and never virtualizes stored lists!).
            if (a == 1 && ins_idx + 2 < f.dec_code.size() &&
                !f.cfg.is_join(npc) && !f.cfg.is_join(f.dec_code[ins_idx + 1].npc)) {
                const auto& n1 = f.dec_code[ins_idx + 1];
                const auto& n2 = f.dec_code[ins_idx + 2];
                if (n2.base_op == BINARY_OP && n2.arg == 5 &&
                    (n1.base_op == LOAD_SMALL_INT || n1.base_op == LOAD_CONST ||
                     n1.base_op == LOAD_FAST || n1.base_op == LOAD_FAST_BORROW)) {
                    BVal cnt_v{};
                    bool have_cnt = false;
                    if (n1.base_op == LOAD_SMALL_INT) {
                        cnt_v = BVal::make_i64(mp.imm_i64(n1.arg, cur_line), true, n1.arg);
                        have_cnt = true;
                    } else if (n1.base_op == LOAD_CONST && n1.arg >= 0 && n1.arg < PyTuple_GET_SIZE(f.co->co_consts)) {
                        PyObject* co_c = PyTuple_GET_ITEM(f.co->co_consts, n1.arg);
                        if (PyLong_CheckExact(co_c) && !PyBool_Check(co_c)) {
                            cnt_v = load_const_val(co_c);
                            have_cnt = (cnt_v.kind == BKind::Scalar && cnt_v.vt == ValType::Int64);
                        }
                    } else if (n1.base_op == LOAD_FAST || n1.base_op == LOAD_FAST_BORROW) {
                        if (f.local_valid[size_t(n1.arg)]) {
                            cnt_v = f.cur_locals[size_t(n1.arg)];
                            have_cnt = (cnt_v.kind == BKind::Scalar && (cnt_v.vt == ValType::Int64 || cnt_v.vt == ValType::Bool));
                        } else if (f.homes[size_t(n1.arg)].kind == HomeKind::Int64 || f.homes[size_t(n1.arg)].kind == HomeKind::Bool) {
                            cnt_v = load_from_home(f.homes[size_t(n1.arg)]);
                            have_cnt = true;
                        }
                    }
                    if (have_cnt && cnt_v.kind == BKind::Scalar &&
                        (cnt_v.vt == ValType::Int64 || cnt_v.vt == ValType::Bool)) {
                        uint16_t item0 = box_val(f.pop1());
                        uint16_t rl = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_list_repeat_one),
                                                  "v16_rt_list_repeat_one", {item0, cnt_v.vreg}, n2.py_line);
                        mp.emit({.op = MachOp::BranchZero, .lhs = rl, .target_label = lbl_callee_exc, .py_line = n2.py_line});
                        ++unit.fast_ops;
                        if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(rl), nullptr, &PyList_Type))) return false;
                        ins_idx += 2;
                        break;
                    }
                }
            }
            // Straight-line basic-block fusion for `[const_or_scalar] * (expr)` (e.g., `[None] * (random.next() % 10 + 1)`):
            // proven never aliased, stored, copied, or passed before `BINARY_OP 5 (*)`, with canonical fallback on non-int RHS!
            if (a == 1 && f.pending_anon_list1_n < f.pending_anon_list1.size() &&
                (f.stk.back().known_const != nullptr || f.stk.back().kind == BKind::Scalar)) {
                int rel = 0;
                bool fused_mul = false;
                const size_t scan_lim = std::min(f.dec_code.size(), ins_idx + 17);
                for (size_t j = ins_idx + 1; j < scan_lim; ++j) {
                    const auto& dj = f.dec_code[j];
                    if (f.cfg.is_join(dj.pc)) break;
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
                    const BVal elem = f.pop1();
                    f.pending_anon_list1[f.pending_anon_list1_n++] = {f.stk.size(), elem};
                    if (!f.stk.push_back(BVal::make_pad())) return false;
                    break;
                }
            }
            if (!emit_build_from_stack(a, &v16_rt_build_list, "v16_rt_build_list",
                                       a, &PyList_Type)) return false;
            break;
        }
        case BUILD_MAP:
            if (a < 0 || a > 4 || int(f.stk.size()) < a * 2) return false;
            if (!emit_build_from_stack(a * 2, &v16_rt_build_map, "v16_rt_build_map",
                                       a, &PyDict_Type)) return false;
            break;
        case LIST_APPEND: {
            if (a < 1 || int(f.stk.size()) < a + 1) return false;
            if (!no_observable_mutations) seen_side_effect = true;
            BVal item = f.pop1();
            const BVal& lst = f.stk[f.stk.size() - size_t(a)];
            (void)call_rt_nz(
                &v16_rt_list_append, "v16_rt_list_append", {box_val(lst), box_val(item)});
            break;
        }
        case UNPACK_SEQUENCE: {
            if (f.stk.empty() || a < 0 || a > 8) return false;
            BVal seq = f.pop1();
            if (seq.kind == BKind::VirtTuple && seq.agg_n == a) {
                for (int i = a - 1; i >= 0; --i) {
                    if (!f.stk.push_back(tuple_elem(seq, size_t(i)))) return false;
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
                uint16_t items_base = is_tup ? so : mp.ld_i64(so, abi::PYLIST_ITEM_OFF, cur_line);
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
                        mov_i64(raw[size_t(i)], keep_in_nursery(mp.ld_i64(stg, i * 8, cur_line)));
                    }
                    mp.mark(done_u, cur_line);
                }
                for (int i = a - 1; i >= 0; --i) {
                    BVal bo = make_borrowed_obj(raw[size_t(i)]);
                    BVal ev = (can_bail() && seq.elem_vt == ValType::Float64)
                        ? BVal::make_f64(to_f64_ic_safe(bo))
                        : ((can_bail() && seq.elem_vt == ValType::Int64)
                               ? BVal::make_i64(to_i64(bo)) : bo);
                    if (!f.stk.push_back(ev)) return false;
                }
            } else {
                uint16_t stg = emit_unpack_rt(false);
                for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.ld_i64(stg, i * 8, cur_line);
                for (int i = a - 1; i >= 0; --i) {
                    if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(raw[size_t(i)])))) {
                        return false;
                    }
                }
            }
            break;
        }
        case GET_ITER: {
            if (f.stk.empty()) return false;
            BVal seq = f.pop1();
            if (seq.kind == BKind::RangeIter || seq.kind == BKind::ListIter) {
                if (!f.stk.push_back(seq) || !f.stk.push_back(BVal::make_pad())) return false;
                break;
            }
            if (seq.kind == BKind::PyObj && seq.exact_tp == &PyList_Type &&
                (can_bail() || seq.proven_list_f64)) {
                if (!f.stk.push_back(make_list_iter(seq, 0)) ||
                    !f.stk.push_back(BVal::make_pad())) return false;
                break;
            }
            if (!no_observable_mutations) seen_side_effect = true;
            uint16_t it_o = call_rt_nz(&v16_rt_get_iter, "v16_rt_get_iter", {box_val(seq)});
            int is = alloc_pyslot(); store_pyslot(is, it_o);
            emit_inline_decref(it_o);
            BVal git; git.kind = BKind::GenIter; git.pyslot = is;
            if (!f.stk.push_back(git) || !f.stk.push_back(BVal::make_pad())) return false;
            break;
        }
        case FOR_ITER: {
            if (f.stk.size() < 2) return false;
            const BVal it = f.stk[f.stk.size() - 2];
            const Py_ssize_t tpc = npc + a;
            if (!f.stk.push_back(BVal::make_pad())) return false;
            if (!sync_to_join(f, tpc)) return false;
            f.stk.pop_back();
            if (it.kind == BKind::RangeIter) {
                mp.br_cmp(it.pos_step ? CondCode::Ge : CondCode::Le, it.vreg, it.aux_v1, f.pc_lbl[size_t(tpc)], cur_line);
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
                if (!f.stk.push_back(BVal::make_i64(cur_val, false, 0, it.i64_bound))) return false;
            } else if (it.kind == BKind::ListIter) {
                uint16_t lo = load_pyslot(it.pyslot);
                uint16_t sz = mp.ld_i64(lo, abi::PYVAR_SIZE_OFF, cur_line);
                mp.br_cmp(CondCode::Ge, it.vreg, sz, f.pc_lbl[size_t(tpc)], cur_line);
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
                    if (!f.stk.push_back(vt)) return false;
                } else if (!f.stk.push_back(ev)) return false;
            } else if (it.kind == BKind::GenIter) {
                if (!no_observable_mutations) seen_side_effect = true;
                uint16_t nx = call_rt_nz(
                    &v16_rt_iter_next, "v16_rt_iter_next", {load_pyslot(it.pyslot)});
                mp.br_cmp_imm(CondCode::Eq, nx, 1, f.pc_lbl[size_t(tpc)], cur_line);
                if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(nx)))) return false;
            } else return false;
            break;
        }
        default: return false;
    }
    return true;
}

} // namespace v16::detail
