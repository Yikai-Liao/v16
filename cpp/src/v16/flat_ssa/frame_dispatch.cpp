// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <new>
#include <string>
#include <utility>

namespace v16::detail {

namespace {

extern "C" {
int64_t v16_b1_delitem(PyObject* o, PyObject* k) noexcept {
    return (PyDict_CheckExact(o) ? PyDict_DelItem(o, k) : PyObject_DelItem(o, k)) == 0 ? 1 : 0;
}
int64_t v16_b1_delattr(PyObject* o, PyObject* nm) noexcept {
    return PyObject_SetAttr(o, nm, nullptr) == 0 ? 1 : 0;
}
PyObject* v16_b1_make_func(PyObject* c, PyObject* g) noexcept {
    return (c && PyCode_Check(c)) ? PyFunction_New(c, g) : (PyErr_BadInternalCall(), nullptr);
}
int64_t v16_b1_contains(PyObject* seq, PyObject* item, int64_t inv) noexcept {
    const int r = PyDict_CheckExact(seq) ? PyDict_Contains(seq, item)
                                         : PySequence_Contains(seq, item);
    return (r < 0) ? -1 : (inv ? (r == 0) : (r != 0));
}
} // extern "C"

} // namespace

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
    if (nlocals > (depth > 0 ? 64 : MAX_JIT_LOCALS) || code_len < 0) return false;
    active_mut_attrs = &mut_attrs;

    BytecodeCfg local_cfg(arena);
    if (!precomputed_cfg) local_cfg = analyze_bytecode_cfg(arena, co);
    const BytecodeCfg& cfg = precomputed_cfg ? *precomputed_cfg : local_cfg;
    if (arena.oom()) return false;
    FrameEnv f(arena, fn, co, init_args, cfg);
    if (!init_frame_homes(f, root_homes, depth)) return false;
    if (!f.dec_code.reserve(size_t(f.code_len))) return false;
    ArenaHashSet<PyObject*> mutated_globals(arena);
    if (!f.local_def_count.resize_zeroed(size_t(f.nlocals))) return false;
    auto bump_def = [&](int s) noexcept {
        if (s >= 0 && s < f.nlocals && f.local_def_count[size_t(s)] < 0xFFFFu) ++f.local_def_count[size_t(s)];
    };
    bool has_int_arith = false, has_mod_and = false;
    const bool dec_ok = rt::for_each_bytecode<true>(f.co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == STORE_GLOBAL && ins.arg >= 0 && ins.arg < PyTuple_GET_SIZE(f.co->co_names)) {
            if (!mutated_globals.insert(PyTuple_GET_ITEM(f.co->co_names, ins.arg))) return false;
        } else if (b == STORE_FAST || b == DELETE_FAST || b == LOAD_FAST_AND_CLEAR) {
            bump_def(ins.arg);
        } else if (b == STORE_FAST_LOAD_FAST) {
            bump_def((ins.arg >> 4) & 0xF);
        } else if (b == STORE_FAST_STORE_FAST) {
            bump_def((ins.arg >> 4) & 0xF);
            bump_def(ins.arg & 0xF);
        } else if (b == BINARY_OP) {
            const int bp = (ins.arg >= 13 && ins.arg <= 25) ? (ins.arg - 13) : ins.arg;
            if (bp == 1) has_mod_and |= has_int_arith;
            else if (bp == 0 || bp == 5 || bp == 7 || bp == 10 || bp == 12) has_int_arith = true;
        }
        return f.dec_code.push_back(ins);
    });
    if (!dec_ok || arena.oom()) return false;

    // Sound per-loop-header side-effect over-approximation: mark `seen_side_effect = true` at a loop
    // header unless every instruction inside the loop body is statically proven side-effect-free;
    if (!f.loop_hdr_has_side_effect.resize_zeroed(f.pc_slots) || !f.hdr_se_at_entry.resize_zeroed(f.pc_slots)) return false;
    if (depth == 0 && forced_se_hdrs && forced_se_hdr_n) {
        for (size_t fi = 0; fi < *forced_se_hdr_n; ++fi) {
            const uint32_t fpc = (*forced_se_hdrs)[fi];
            if (size_t(fpc) < f.pc_slots) f.loop_hdr_has_side_effect[size_t(fpc)] = 1;
        }
    }
    for (size_t k = 0; k < f.dec_code.size(); ++k) {
        const uint8_t bk = f.dec_code[k].base_op;
        if (bk != JUMP_BACKWARD && bk != JUMP_BACKWARD_NO_INTERRUPT) continue;
        const Py_ssize_t hdr_pc = f.dec_code[k].npc - f.dec_code[k].arg;
        if (hdr_pc < 0 || hdr_pc >= f.code_len) continue;
        bool body_se = false;
        uint8_t call_pure_stk[64];
        size_t call_pure_sp = 0;
        for (size_t j = 0; j < k && !body_se; ++j) {
            if (f.dec_code[j].pc < hdr_pc) continue;
            const uint8_t bj = f.dec_code[j].base_op;
            const int aj = f.dec_code[j].arg;
            if (bj == STORE_ATTR || bj == DELETE_ATTR || bj == STORE_SUBSCR || bj == DELETE_SUBSCR ||
                bj == STORE_SLICE || bj == STORE_GLOBAL || bj == DELETE_GLOBAL ||
                bj == STORE_DEREF || bj == DELETE_DEREF || bj == LOAD_ATTR || bj == LOAD_SUPER_ATTR ||
                bj == LIST_APPEND || bj == SET_ADD || bj == MAP_ADD || bj == RAISE_VARARGS ||
                bj == MAKE_FUNCTION || bj == CALL_KW || bj == CALL_FUNCTION_EX ||
                bj == CALL_INTRINSIC_1 || bj == CALL_INTRINSIC_2) {
                body_se = true;
            } else if (bj == POP_JUMP_IF_FALSE || bj == POP_JUMP_IF_TRUE || bj == POP_JUMP_IF_NONE ||
                       bj == POP_JUMP_IF_NOT_NONE || bj == JUMP_FORWARD || bj == JUMP_BACKWARD ||
                       bj == JUMP_BACKWARD_NO_INTERRUPT || bj == FOR_ITER) {
                // Never match `LOAD_GLOBAL` to `CALL` across control-flow branches.
                call_pure_sp = 0;
            } else if (bj == LOAD_GLOBAL && (aj & 1)) {
                bool pure = false;
                if ((aj >> 1) < PyTuple_GET_SIZE(f.co->co_names)) {
                    PyObject* nm = PyTuple_GET_ITEM(f.co->co_names, aj >> 1);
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
        if (body_se) f.loop_hdr_has_side_effect[size_t(hdr_pc)] = 1;
    }
    ArenaVec<uint8_t> wrap_mod64(arena);
    if (!wrap_mod64.resize_zeroed(f.dec_code.size())) return false;
    if (has_mod_and) {
        ArenaVec<int32_t> mod_pl(arena), mod_pr(arena);
        if (!mod_pl.resize(f.dec_code.size(), -1) || !mod_pr.resize(f.dec_code.size(), -1))
            return false;
        struct MEnt { int32_t prod = -1; bool mask_ok = false; };
        std::array<MEnt, 32> ms{};
        size_t msp = 0;
        auto mpush = [&](int32_t p, bool mk = false) {
            if (msp < ms.size()) ms[msp++] = {p, mk}; else msp = 0;
        };
        for (size_t mi = 0; mi < f.dec_code.size(); ++mi) {
            const auto& mi_ins = f.dec_code[mi];
            if (f.cfg.is_join(mi_ins.pc)) msp = 0;
            const uint8_t mb = mi_ins.base_op;
            const int ma = mi_ins.arg;
            if (mb == RESUME || mb == NOP || mb == NOT_TAKEN || mb == COPY_FREE_VARS) continue;
            if (mb == LOAD_SMALL_INT) mpush(-1, ma >= 0);
            else if (mb == LOAD_CONST) {
                PyObject* mc = PyTuple_GET_ITEM(f.co->co_consts, ma);
                int ov = 0;
                bool ok = PyLong_CheckExact(mc) && !PyBool_Check(mc) &&
                          PyLong_AsLongLongAndOverflow(mc, &ov) >= 0 && !ov;
                mpush(-1, ok);
            } else if (mb == LOAD_FAST || mb == LOAD_FAST_BORROW || mb == LOAD_FAST_CHECK ||
                       mb == LOAD_COMMON_CONSTANT || mb == PUSH_NULL || mb == FOR_ITER) mpush(-1);
            else if (mb == LOAD_FAST_LOAD_FAST || mb == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                mpush(-1); mpush(-1);
            } else if (mb == STORE_FAST_LOAD_FAST) {
                if (msp > 0) --msp;
                mpush(-1);
            } else if (mb == LOAD_GLOBAL) {
                mpush(-1); if (ma & 1) mpush(-1);
            } else if (mb == LOAD_ATTR && msp >= 1) {
                --msp; mpush(-1); if (ma & 1) mpush(-1);
            } else if (mb == CALL && msp >= size_t(ma + 2)) {
                msp -= size_t(ma + 2); mpush(-1);
            } else if (mb == COPY && ma > 0 && msp >= size_t(ma)) {
                ms[msp - size_t(ma)].prod = -1; mpush(-1);
            } else if (mb == SWAP && ma >= 2 && msp >= size_t(ma)) {
                std::swap(ms[msp - 1], ms[msp - size_t(ma)]);
            } else if (mb == BINARY_OP && msp >= 2) {
                MEnt mr = ms[--msp], ml = ms[--msp];
                const int bp = (ma >= 13 && ma <= 25) ? (ma - 13) : ma;
                if (bp == 1 && (mr.mask_ok || ml.mask_ok)) {
                    std::array<int32_t, 32> wl{};
                    size_t wn = 0;
                    if (ml.prod >= 0) wl[wn++] = ml.prod;
                    if (mr.prod >= 0) wl[wn++] = mr.prod;
                    while (wn > 0) {
                        int32_t cur = wl[--wn];
                        if (wrap_mod64[size_t(cur)]) continue;
                        wrap_mod64[size_t(cur)] = 1;
                        if (mod_pl[size_t(cur)] >= 0 && wn < wl.size())
                            wl[wn++] = mod_pl[size_t(cur)];
                        if (mod_pr[size_t(cur)] >= 0 && wn < wl.size())
                            wl[wn++] = mod_pr[size_t(cur)];
                    }
                    mpush(-1);
                } else if (bp == 0 || bp == 1 || bp == 5 || bp == 7 || bp == 10 || bp == 12) {
                    mod_pl[mi] = ml.prod; mod_pr[mi] = mr.prod; mpush(int32_t(mi));
                } else mpush(-1);
            } else msp = 0;
        }
    }
    uint16_t inline_done_lbl = (depth > 0) ? mp.new_label() : kInvalidVReg;
    BVal single_inline_ret{};
    int inline_ret_count = 0;
    if (!f.stk.reserve(size_t(co->co_stacksize + 16)) || arena.oom()) return false;
    for (size_t ins_idx = 0; ins_idx < f.dec_code.size(); ++ins_idx) {
        if (arena.oom()) return false;
        const auto& ins = f.dec_code[ins_idx];
        const Py_ssize_t pc = ins.pc, npc = ins.npc;
        const uint8_t raw_op = ins.raw_op, b = ins.base_op;
        const int a = ins.arg;
        cur_line = ins.py_line;
        if (f.cfg.is_join(pc) && !enter_join_block(f, pc)) return false;
        if (f.dead || b == RESUME || b == NOP || b == NOT_TAKEN || b == COPY_FREE_VARS) continue;
        if (b == POP_TOP || b == END_FOR) {
            if (f.stk.empty()) return false;
            f.stk.pop_back();
        } else if (b == COPY) {
            if (a <= 0 || int(f.stk.size()) < a ||
                !f.stk.push_back(f.stk[f.stk.size() - size_t(a)])) return false;
        } else if (b == SWAP) {
            if (a < 2 || int(f.stk.size()) < a) return false;
            std::swap(f.stk.back(), f.stk[f.stk.size() - size_t(a)]);
        } else if (b == PUSH_NULL) {
            if (!f.stk.push_back(BVal::make_null())) return false;
        } else if (b == LOAD_SMALL_INT) {
            if (!f.stk.push_back(BVal::make_i64(mp.imm_i64(a, cur_line), true, a))) return false;
        } else if (b == LOAD_CONST) {
            if (!f.stk.push_back(load_const_val(PyTuple_GET_ITEM(f.co->co_consts, a))))
                return false;
        } else if (b == LOAD_COMMON_CONSTANT) {
            PyObject* cc = rt::get_common_const(a);
            if (!cc || !f.stk.push_back(load_const_val(cc))) return false;
        } else if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
                   b == LOAD_FAST_AND_CLEAR || b == LOAD_FAST_LOAD_FAST ||
                   b == LOAD_FAST_BORROW_LOAD_FAST_BORROW || b == STORE_FAST ||
                   b == STORE_FAST_LOAD_FAST || b == STORE_FAST_STORE_FAST) {
            if (!eval_fast_local_op(f, b, a)) return false;
        } else if (b == DELETE_FAST) {
            if (a < 0 || a >= f.nlocals) return false;
            const size_t sa = size_t(a);
            auto raise_unb = [&]() {
                PyObject* vn = (f.co->co_localsplusnames &&
                                a < PyTuple_GET_SIZE(f.co->co_localsplusnames))
                    ? PyTuple_GET_ITEM(f.co->co_localsplusnames, a) : f.co->co_name;
                (void)call_rt(&v16_rt_raise_unbound, "v16_rt_raise_unbound",
                              {const_pyobj(vn, "varname")}, true);
                mp.jmp(lbl_callee_exc, cur_line);
            };
            if (!f.local_valid[sa] && f.homes[sa].kind == HomeKind::None) {
                raise_unb(); f.dead = true; continue;
            }
            BVal cv = f.local_valid[sa] ? f.cur_locals[sa] : load_from_home(f.homes[sa]);
            const bool is_ps = (f.homes[sa].kind == HomeKind::PySlot);
            if (cv.kind == BKind::PyObj && (is_ps || !cv.known_const)) {
                uint16_t ok_l = mp.new_label();
                br_nz(cv.vreg, ok_l); raise_unb(); mp.mark(ok_l, cur_line);
            }
            if (f.local_valid[sa] && cv.kind == BKind::PyObj)
                for (BVal& sv : f.stk)
                    if (sv.kind == BKind::PyObj && sv.borrowed && sv.vreg == cv.vreg)
                        sv.vreg = keep_in_nursery(emit_inline_incref(sv.vreg)), sv.borrowed = false;
            uint16_t z = mp.imm_i64(0, cur_line);
            if (is_ps) store_pyslot(f.homes[sa].pyslot, z);
            f.cur_locals[sa] = BVal::make_obj(z);
            f.local_valid[sa] = f.pyslot_synced[sa] = is_ps ? 1u : 0u;
        } else if (b == LOAD_DEREF) {
            const int cidx = a - (f.co->co_nlocalsplus - f.co->co_nfreevars);
            if (depth > 0 || cidx < 0 || cidx >= f.co->co_nfreevars ||
                !f.stk.push_back(BVal::make_obj(keep_in_nursery(call_rt_nz(
                    &v16_rt_load_deref, "v16_rt_load_deref",
                    {v_ctx, mp.imm_i64(cidx, cur_line)}))))) return false;
        } else if (b == LOAD_GLOBAL) {
            PyObject *nm = PyTuple_GET_ITEM(f.co->co_names, a >> 1), *hit = nullptr;
            auto& wg = WatcherGraph::instance();
            if (!mutated_globals.contains(nm) && f.fn->func_globals &&
                PyDict_CheckExact(f.fn->func_globals) &&
                wg.watched_dict_lookup(fn->func_globals, nm, hit)) {
                if (hit == Py_None) Py_DECREF(hit), hit = nullptr;
                else if (hit) unit.watched_dict_keys.push_back({f.fn->func_globals, nm, hit});
                else if (f.fn->func_builtins && PyDict_CheckExact(f.fn->func_builtins) &&
                         wg.watched_dict_lookup(f.fn->func_builtins, nm, hit) && hit) {
                    unit.watched_dict_keys.push_back({f.fn->func_globals, nm, nullptr});
                    unit.watched_dict_keys.push_back({f.fn->func_builtins, nm, hit});
                } else Py_XDECREF(std::exchange(hit, nullptr));
            }
            BVal gv_b = hit ? (BVal{load_const_val(hit)}) : BVal::make_obj(keep_in_nursery(
                call_rt_nz(&v16_rt_load_global, "v16_rt_load_global",
                           {const_pyobj(f.fn->func_globals, "globals"),
                            f.fn->func_builtins ? const_pyobj(f.fn->func_builtins, "builtins")
                                                : mp.imm_i64(0, cur_line),
                            const_pyobj(nm, "gname")})));
            Py_XDECREF(hit);
            if (!f.stk.push_back(gv_b) || ((a & 1) && !f.stk.push_back(BVal::make_null())))
                return false;
        } else if (b == STORE_GLOBAL) {
            if (f.stk.empty()) return false;
            seen_side_effect = true;
            (void)call_rt_nz(&v16_rt_store_global, "v16_rt_store_global",
                             {const_pyobj(f.fn->func_globals, "globals"),
                              const_pyobj(PyTuple_GET_ITEM(f.co->co_names, a), "gname"),
                              box_val(f.pop1())});
        } else if (b == LOAD_ATTR) {
            if (f.stk.empty() ||
                !eval_load_attr_bc(f.pop1(), PyTuple_GET_ITEM(f.co->co_names, a >> 1),
                                   (a & 1) != 0, raw_op, ins.cache_ptr, depth, f.stk)) return false;
        } else if (b == STORE_ATTR) {
            if (f.stk.size() < 2) return false;
            pin_borrowed_before_mutation(f);
            BVal obj = f.pop1(), val = f.pop1();
            eval_store_attr(obj, PyTuple_GET_ITEM(co->co_names, a), val, raw_op, ins.cache_ptr);
        } else if (b == DELETE_ATTR) {
            if (f.stk.empty()) return false;
            pin_borrowed_before_mutation(f);
            seen_side_effect = true; ++unit.generic_fallback_ops;
            (void)call_rt_nz(&v16_b1_delattr, "v16_b1_delattr",
                             {box_val(f.pop1()),
                              const_pyobj(PyTuple_GET_ITEM(f.co->co_names, a), "dattr")});
        } else if (b == LOAD_SUPER_ATTR) {
            if (f.stk.size() < 3) return false;
            BVal self_v = f.pop1(), cls_v = f.pop1(), sup_v = f.pop1();
            uint16_t r = call_rt_nz(&v16_rt_super_attr, "v16_rt_super_attr",
                {box_val(sup_v), box_val(cls_v), box_val(self_v),
                 const_pyobj(PyTuple_GET_ITEM(f.co->co_names, a >> 2), "sattr")});
            if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r))) ||
                ((a & 1) && !f.stk.push_back(BVal::make_null()))) return false;
        } else if (b == POP_ITER || b == BINARY_SLICE || b == STORE_SLICE || b == BUILD_SLICE ||
                   b == BUILD_SET || b == SET_ADD || b == MAP_ADD || b == BUILD_TUPLE ||
                   b == BUILD_LIST || b == BUILD_MAP || b == LIST_APPEND ||
                   b == UNPACK_SEQUENCE || b == GET_ITER || b == FOR_ITER) {
            if (!eval_seq_op(f, ins_idx)) return false;
        } else if (b == STORE_SUBSCR) {
            if (f.stk.size() < 3) return false;
            pin_borrowed_before_mutation(f);
            BVal sub = f.pop1(), cont = f.pop1(), val = f.pop1();
            if (!eval_store_subscr(cont, sub, val, raw_op, depth)) return false;
        } else if (b == DELETE_SUBSCR) {
            if (f.stk.size() < 2) return false;
            pin_borrowed_before_mutation(f);
            seen_side_effect = true;
            BVal sub = f.pop1(), cont = f.pop1();
            if (cont.exact_tp == &PyDict_Type) ++unit.fast_ops;
            else ++unit.generic_fallback_ops;
            (void)call_rt_nz(&v16_b1_delitem, "v16_b1_delitem", {box_val(cont), box_val(sub)});
        } else if (b == MAKE_FUNCTION) {
            if (f.stk.empty() || !f.fn->func_globals) return false;
            seen_side_effect = true;
            uint16_t r = call_rt_nz(&v16_b1_make_func, "v16_b1_make_func",
                {box_val(f.pop1()), const_pyobj(f.fn->func_globals, "globals")});
            if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, &PyFunction_Type)))
                return false;
        } else if (b == UNARY_NEGATIVE) {
            if (f.stk.empty() || !f.stk.push_back(eval_unary_negative(f.pop1()))) return false;
        } else if (b == UNARY_NOT || b == TO_BOOL) {
            if (f.stk.empty()) return false;
            uint16_t t = to_truthy_i64(f.pop1());
            if (b == UNARY_NOT)
                t = mp.bin_i64(MachOp::XorI64, t, mp.imm_i64(1, cur_line), cur_line);
            if (!f.stk.push_back(BVal::make_bool(t))) return false;
        } else if (b == UNARY_INVERT) {
            if (f.stk.empty()) return false;
            BVal x = f.pop1();
            BVal iv = (x.kind == BKind::Scalar && (x.vt == ValType::Int64 || x.vt == ValType::Bool))
                ? BVal::make_i64(mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line),
                                            cur_line))
                : ([&] {
                      if (!no_observable_mutations) seen_side_effect = true;
                      return BVal::make_obj(keep_in_nursery(
                          call_rt_nz(&PyNumber_Invert, "PyNumber_Invert", {box_val(x)})));
                  }());
            if (!f.stk.push_back(iv)) return false;
        } else if (b == BINARY_OP) {
            if (f.stk.size() < 2) return false;
            BVal r = f.pop1(), l = f.pop1();
            if (a == 5 && f.pending_anon_list1_n > 0 && l.kind == BKind::IterPad &&
                f.pending_anon_list1[f.pending_anon_list1_n - 1].stk_idx == f.stk.size()) {
                if (!eval_anon_list_repeat(f, r, a)) return false;
            } else if (has_proven_all_f64_lists && a >= 13 && a < 26 && l.kind != BKind::Scalar) {
                return retry_without_proven_list_f64 = true, false;
            } else if (!f.stk.push_back(eval_binary_op(a, l, r, raw_op, depth,
                                                       wrap_mod64[ins_idx] != 0))) return false;
        } else if (b == COMPARE_OP) {
            if (f.stk.size() < 2) return false;
            BVal r = f.pop1(), l = f.pop1();
            if (!f.stk.push_back(eval_compare_op(a, l, r, raw_op))) return false;
        } else if (b == IS_OP) {
            if (f.stk.size() < 2) return false;
            BVal r = f.pop1(), l = f.pop1();
            auto non_none = [](const BVal& v) noexcept {
                return v.kind == BKind::Scalar || v.kind == BKind::VirtTuple ||
                       v.kind == BKind::VirtStruct || v.kind == BKind::VirtSlice ||
                       v.kind == BKind::ListSliceView;
            };
            const bool lb = (l.kind == BKind::Scalar && l.vt == ValType::Bool);
            const bool rb = (r.kind == BKind::Scalar && r.vt == ValType::Bool);
            if ((l.known_const == Py_None && non_none(r)) ||
                (r.known_const == Py_None && non_none(l))) {
                if (!f.stk.push_back(BVal::make_bool(mp.imm_i64(a ? 1 : 0, cur_line),
                                                     true, a ? 1 : 0))) return false;
            } else if ((r.known_const == Py_None && l.kind == BKind::GuardedScalar) ||
                       (l.known_const == Py_None && r.kind == BKind::GuardedScalar)) {
                const BVal& gs = (r.known_const == Py_None) ? l : r;
                uint16_t ov = (gs.aux_v2 != kInvalidVReg) ? gs.aux_v2 : gs.aux_v1;
                if (!f.stk.push_back(BVal::make_bool(cmp_i64(
                        a ? CondCode::Ne : CondCode::Eq, ov, const_pyobj(Py_None, "None")))))
                    return false;
            } else if ((l.kind == BKind::PyObj || lb) && (r.kind == BKind::PyObj || rb)) {
                uint16_t lv = (lb && rb) ? l.vreg : box_val(l);
                uint16_t rv = (lb && rb) ? r.vreg : box_val(r);
                if (!f.stk.push_back(BVal::make_bool(
                        cmp_i64(a ? CondCode::Ne : CondCode::Eq, lv, rv)))) return false;
            } else {
                return false;
            }
        } else if (b == CONTAINS_OP) {
            if (f.stk.size() < 2) return false;
            BVal seq = f.pop1(), item = f.pop1();
            if (seq.exact_tp == &PyDict_Type) ++unit.fast_ops;
            if (!f.stk.push_back(BVal::make_bool(call_rt_nonneg(&v16_b1_contains, "v16_b1_contains",
                    {box_val(seq), box_val(item), mp.imm_i64(a ? 1 : 0, cur_line)})))) return false;
        } else if (b == CALL || b == CALL_KW) {
            PyObject* kwn = nullptr;
            if (b == CALL_KW) {
                if (f.stk.empty()) return false;
                kwn = f.pop1().known_const;
                if (!kwn || !PyTuple_Check(kwn)) return false;
            }
            ArenaVec<BVal> pargs(arena);
            if (int(f.stk.size()) < a + 2 || !pargs.resize(static_cast<size_t>(a))) return false;
            for (int i = a - 1; i >= 0; --i) pargs[size_t(i)] = f.pop1();
            BVal self_v = f.pop1(), fn_v = f.pop1();
            if (int ir = kwn ? 0 : try_eval_iter_call(f, ins_idx, fn_v, self_v, pargs.span())) {
                if (ir < 0) return false;
                continue;
            }
            pin_borrowed_before_mutation(f);
            const bool disc = (ins_idx + 1 < f.dec_code.size() &&
                               f.dec_code[ins_idx + 1].base_op == POP_TOP && !f.cfg.is_join(npc));
            BVal cv = eval_call(fn_v, self_v, pargs.span(), kwn, mut_attrs, depth, disc);
            if (cv.kind == BKind::NullMarker || !f.stk.push_back(cv)) return false;
        } else if (b == CALL_INTRINSIC_1) {
            if (f.stk.empty() || (a != 5 && a != 6)) return false;
            if (a == 6 && !f.stk.push_back(BVal::make_obj(keep_in_nursery(call_rt_nz(
                    &PySequence_Tuple, "PySequence_Tuple", {box_val(f.pop1())})),
                    nullptr, &PyTuple_Type))) return false;
        } else if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE) {
            if (f.stk.empty()) return false;
            uint16_t cond_v = to_truthy_i64(f.pop1());
            if (!sync_to_join(f, npc + a)) return false;
            mp.emit({.op = (b == POP_JUMP_IF_TRUE) ? MachOp::BranchNonZero : MachOp::BranchZero,
                     .lhs = cond_v, .target_label = f.pc_lbl[size_t(npc + a)],
                     .py_line = cur_line});
        } else if (b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE) {
            if (f.stk.empty()) return false;
            BVal cv = f.pop1();
            const Py_ssize_t tpc = npc + a;
            if (cv.kind == BKind::Scalar || cv.kind == BKind::VirtTuple ||
                cv.kind == BKind::VirtStruct) {
                if (b == POP_JUMP_IF_NOT_NONE) {
                    if (!sync_to_join(f, tpc)) return false;
                    mp.jmp(f.pc_lbl[size_t(tpc)], cur_line); f.dead = true;
                }
            } else {
                uint16_t py = (cv.kind == BKind::GuardedScalar)
                    ? ((cv.aux_v2 != kInvalidVReg) ? cv.aux_v2 : cv.aux_v1) : box_val(cv);
                uint16_t nv = const_pyobj(Py_None, "None");
                if (!sync_to_join(f, tpc)) return false;
                mp.br_cmp((b == POP_JUMP_IF_NONE) ? CondCode::Eq : CondCode::Ne, py, nv,
                          f.pc_lbl[size_t(tpc)], cur_line);
            }
        } else if (b == JUMP_FORWARD) {
            if (!sync_to_join(f, npc + a)) return false;
            mp.jmp(f.pc_lbl[size_t(npc + a)], cur_line); f.dead = true;
        } else if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            const Py_ssize_t tpc = npc - a;
            if (seen_side_effect && tpc >= 0 && size_t(tpc) < f.pc_slots &&
                !f.hdr_se_at_entry[size_t(tpc)]) {
                if (depth == 0 && forced_se_hdrs && forced_se_hdr_n &&
                    *forced_se_hdr_n < forced_se_hdrs->size()) {
                    (*forced_se_hdrs)[(*forced_se_hdr_n)++] = uint32_t(tpc);
                    retry_with_se_loop_hdr = true;
                }
                return false;
            }
            if (!sync_to_join(f, tpc)) return false;
            mp.jmp(f.pc_lbl[size_t(tpc)], cur_line); f.dead = true;
        } else if (b == RAISE_VARARGS) {
            if (a > 1 || int(f.stk.size()) < a) return false;
            (void)call_rt(&v16_rt_raise_exc, "v16_rt_raise_exc",
                          {(a == 1) ? box_val(f.pop1()) : mp.imm_i64(0, cur_line)}, true);
            mp.jmp(lbl_callee_exc, cur_line); f.dead = true;
        } else if (b == RETURN_VALUE) {
            if (f.stk.empty()) return false;
            BVal rv = f.pop1();
            if (depth == 0) {
                emit_ssa_rec(SsaOp::RetPyObj, ValType::PyObj);
                mov_i64(v_ret_obj, box_owned_ret(rv));
                mp.jmp(lbl_func_ret, cur_line);
            } else {
                const bool is_f = (rv.vt == ValType::Float64);
                if (++inline_ret_count == 1) {
                    if (rv.kind == BKind::GuardedScalar && rv.aux_v2 == kInvalidVReg) {
                        uint16_t mv = mp.new_vreg(is_f), ov = mp.new_vreg(false);
                        if (is_f) mov_f64(mv, rv.vreg); else mov_i64(mv, rv.vreg);
                        mov_i64(ov, rv.aux_v1);
                        single_inline_ret = is_f ? BVal::make_maybe_f64(mv, ov)
                                                 : BVal::make_guarded_i64(mv, ov, rv.i64_bound);
                    } else if (rv.kind == BKind::Scalar || rv.kind == BKind::PyObj) {
                        uint16_t mv = mp.new_vreg(rv.kind == BKind::Scalar && is_f);
                        if (rv.kind == BKind::Scalar && is_f) mov_f64(mv, rv.vreg);
                        else mov_i64(mv, rv.vreg);
                        single_inline_ret = (rv.kind == BKind::PyObj)
                            ? BVal::make_obj(mv, nullptr, rv.exact_tp, rv.elem_vt, nullptr,
                                             rv.borrowed)
                            : (is_f ? BVal::make_f64(mv)
                                    : (rv.vt == ValType::Bool ? BVal::make_bool(mv)
                                                              : BVal::make_i64(mv)));
                    } else single_inline_ret = rv;
                } else if (single_inline_ret.kind == BKind::Scalar &&
                           rv.kind == BKind::Scalar && single_inline_ret.vt == rv.vt) {
                    if (is_f) mov_f64(single_inline_ret.vreg, rv.vreg);
                    else mov_i64(single_inline_ret.vreg, rv.vreg);
                } else if (single_inline_ret.kind == BKind::GuardedScalar &&
                           (rv.kind == BKind::GuardedScalar || rv.kind == BKind::Scalar) &&
                           single_inline_ret.vt == rv.vt) {
                    if (is_f) mov_f64(single_inline_ret.vreg, rv.vreg);
                    else mov_i64(single_inline_ret.vreg, rv.vreg);
                    mov_i64(single_inline_ret.aux_v1,
                            (rv.kind == BKind::GuardedScalar) ? rv.aux_v1
                                                              : mp.imm_i64(0, cur_line));
                } else if (single_inline_ret.kind == BKind::PyObj &&
                           (rv.kind == BKind::PyObj || rv.kind == BKind::Scalar ||
                            rv.kind == BKind::GuardedScalar)) {
                    mov_i64(single_inline_ret.vreg, box_val(rv));
                    if (single_inline_ret.exact_tp != rv.exact_tp)
                        single_inline_ret.exact_tp = nullptr;
                    single_inline_ret.borrowed = true;
                } else return false;
                mp.jmp(inline_done_lbl, cur_line);
            }
            f.dead = true;
        } else {
            if (inspect_mode && unit.inspect_data)
                unit.inspect_data->missed_opts.push_back(
                    {cur_line, uint32_t(pc * 2), "mixed_ssa", "UNSUPPORTED_OPCODE",
                     std::to_string(b)});
            return false;
        }
    }

    if (arena.oom() || retry_without_sroa || (depth == 0 && emitted_forbidden_bail)) return false;
    if (depth > 0) {
        mp.mark(inline_done_lbl, cur_line);
        if (inline_ret_count == 0) return false;
        const bool shadowable_bool =
            single_inline_ret.kind == BKind::Scalar && single_inline_ret.vt == ValType::Bool &&
            !init_args.empty() && init_args[0].kind == BKind::PyObj && init_args[0].exact_tp &&
            ((init_args[0].exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) ||
             init_args[0].exact_tp->tp_dictoffset != 0);
        out_inline_ret = shadowable_bool
            ? make_borrowed_obj(box_val(single_inline_ret), &PyBool_Type) : single_inline_ret;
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

bool compile_root_frame(MixedSsaState& st, PyFunctionObject* fn, PyCodeObject* co,
    std::span<const BVal> init_args, const LocalMask& root_join_live,
    const LocalMask& must_pyslot_mask, const ArenaHashSet<std::string_view>& mut_attrs,
    const BytecodeCfg& root_cfg, int root_self_slot) {
    auto& comp = static_cast<MixedSsaCompiler&>(st);
    const int nloc = co->co_nlocalsplus;
    const bool preinit = (nloc > 64 || root_self_slot > 0);
    ArenaVec<LocalHome> root_homes(comp.arena);
    if (!root_homes.resize(preinit ? size_t(nloc) : init_args.size())) return false;
    for (size_t i = 0; i < init_args.size(); ++i) {
        const bool fp = must_pyslot_mask.test(int(i));
        if (!fp && !root_join_live.test(int(i))) continue;
        const BVal& ia = init_args[i];
        LocalHome& rh = root_homes[i];
        if (!fp && ia.kind == BKind::Scalar) {
            const bool is_f = (ia.vt == ValType::Float64);
            const bool g = comp.force_box_joins && nloc <= 32 && root_cfg.is_def(int(i)) &&
                           (ia.vt == ValType::Int64 || is_f);
            rh.kind = g ? (is_f ? HomeKind::GuardedFloat64 : HomeKind::GuardedInt64)
                        : MixedSsaCompiler::scalar_home(ia.vt);
            rh.vreg = comp.mp.new_vreg(is_f);
            if (g) rh.pyslot = comp.alloc_pyslot();
            if (!root_cfg.is_def(int(i))) rh.i64_bound = ia.i64_bound;
            comp.store_to_home(rh, ia);
        } else if (!fp && !root_cfg.is_def(int(i))) {
            MixedSsaCompiler::init_borrowed_home(rh, ia);
            rh.proven_list_f64 = ia.proven_list_f64;
        } else {
            rh = LocalHome{.kind = HomeKind::PySlot, .pyslot = comp.alloc_pyslot(),
                           .exact_tp = ia.exact_tp, .elem_tp = ia.elem_tp,
                           .sample_inst = ia.sample_inst, .elem_vt = ia.elem_vt,
                           .poly_id = ia.poly_id, .elem_poly_id = ia.elem_poly_id};
            comp.store_to_home(rh, ia);
        }
    }
    if (preinit) {
        LocalMask any_join{};
        for (Py_ssize_t pc = 0, n = Py_SIZE(co); pc < n; ++pc)
            if (root_cfg.is_join(pc)) any_join.or_with(root_cfg.live_in[size_t(pc)]);
        ArenaHashMap<std::string_view, ValType> sc_map(comp.arena);
        comp.promoted_self_map.for_each([&](const std::string_view& k, const size_t& i) {
            (void)sc_map.insert(k, comp.promoted_self_fields[i].vt);
        });
        comp.hoisted_self_attrs.for_each([&](const std::string_view& k, const BVal& v) {
            if (v.kind == BKind::Scalar) (void)sc_map.insert(k, v.vt);
        });
        const ArenaVec<LocalHome> inf_h = infer_all_local_homes(
            comp.arena, fn, co, std::span<const LocalHome>(root_homes.data(), init_args.size()),
            &sc_map, &comp.hoisted_self_attrs, root_self_slot);
        if (comp.arena.oom() || inf_h.size() < size_t(nloc)) return false;
        for (int k = int(init_args.size()); k < nloc; ++k) {
            const bool fp = must_pyslot_mask.test(k);
            if (!any_join.test(k) && !fp) continue;
            LocalHome& d = root_homes[size_t(k)];
            d = inf_h[size_t(k)];
            if (comp.force_box_joins) {
                if (nloc <= 32 && d.kind == HomeKind::Int64) d.kind = HomeKind::GuardedInt64;
                else if (nloc <= 32 && d.kind == HomeKind::Float64)
                    d.kind = HomeKind::GuardedFloat64;
                else d = LocalHome{.kind = HomeKind::PySlot};
            }
            if (!fp && (d.kind == HomeKind::Int64 || d.kind == HomeKind::Bool ||
                        d.kind == HomeKind::BorrowedObj)) {
                d.vreg = comp.mp.new_vreg(false); comp.mov_imm(d.vreg, 0);
            } else if (!fp && d.kind == HomeKind::Float64) {
                d.vreg = comp.mp.new_vreg(true);
                comp.mov_f64(d.vreg, comp.mp.imm_f64(0.0, comp.cur_line));
            } else if (!fp &&
                       (d.kind == HomeKind::GuardedInt64 || d.kind == HomeKind::GuardedFloat64)) {
                const bool is_f = (d.kind == HomeKind::GuardedFloat64);
                d.vreg = comp.mp.new_vreg(is_f);
                d.pyslot = comp.alloc_pyslot();
                if (is_f) comp.mov_f64(d.vreg, comp.mp.imm_f64(0.0, comp.cur_line));
                else comp.mov_imm(d.vreg, 0);
            } else { d.kind = HomeKind::PySlot; d.pyslot = comp.alloc_pyslot(); }
        }
    }
    if (comp.self_rec_has_side_effects) comp.seen_side_effect = true;
    BVal unused_ret;
    return comp.compile_frame(fn, co, init_args, root_homes.span(),
                              mut_attrs, 0, unused_ret, &root_cfg);
}

} // namespace v16::detail
