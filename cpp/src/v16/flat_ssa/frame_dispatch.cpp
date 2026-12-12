// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <new>
#include <string>

namespace v16::detail {

bool MixedSsaCompiler::compile_frame(
    PyFunctionObject* fn, PyCodeObject* co, std::span<const BVal> init_args,
    std::span<const LocalHome> root_homes, const arena_hash_set<std::string_view>& mut_attrs,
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
    FrameEnv f(arena, fn, co, init_args, cfg);
    if (!init_frame_homes(f, root_homes, depth)) return false;
    if (!f.dec_code.reserve(size_t(f.code_len))) return false;
    arena_hash_set<PyObject*> mutated_globals(arena);
    if (!f.local_def_count.resize_zeroed(size_t(f.nlocals))) return false;
    auto bump_def = [&](int s) noexcept {
        if (s >= 0 && s < f.nlocals && f.local_def_count[size_t(s)] < 0xFFFFu) ++f.local_def_count[size_t(s)];
    };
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
                bj == CALL_KW || bj == CALL_FUNCTION_EX || bj == CALL_INTRINSIC_1 || bj == CALL_INTRINSIC_2) {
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
        if (f.dead) continue;
        switch (b) {
            case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: break;
            case POP_TOP: if (f.stk.empty()) return false; f.stk.pop_back(); break;
            case END_FOR: if (f.stk.empty()) return false; f.stk.pop_back(); break;
            case COPY:
                if (a <= 0 || int(f.stk.size()) < a) return false;
                if (!f.stk.push_back(f.stk[f.stk.size() - size_t(a)])) return false;
                break;
            case SWAP:
                if (a < 2 || int(f.stk.size()) < a) return false;
                std::swap(f.stk.back(), f.stk[f.stk.size() - size_t(a)]);
                break;
            case PUSH_NULL:
                if (!f.stk.push_back(BVal::make_null())) return false;
                break;
            case LOAD_SMALL_INT:
                if (!f.stk.push_back(BVal::make_i64(mp.imm_i64(a, cur_line), true, a)))
                    return false;
                break;
            case LOAD_CONST:
                if (!f.stk.push_back(load_const_val(PyTuple_GET_ITEM(f.co->co_consts, a)))) return false;
                break;
            case LOAD_COMMON_CONSTANT: {
                PyObject* cc = rt::get_common_const(a);
                if (!cc) return false;
                if (!f.stk.push_back(load_const_val(cc))) return false;
                break;
            }
            case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK: case LOAD_FAST_AND_CLEAR:
            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            case STORE_FAST: case STORE_FAST_LOAD_FAST: case STORE_FAST_STORE_FAST:
                if (!eval_fast_local_op(f, b, a)) return false;
                break;
            case LOAD_DEREF: {
                const int cidx = a - (f.co->co_nlocalsplus - f.co->co_nfreevars);
                if (depth > 0 || cidx < 0 || cidx >= f.co->co_nfreevars) return false;
                uint16_t r = call_rt_nz(
                    &v16_rt_load_deref, "v16_rt_load_deref", {v_ctx, mp.imm_i64(cidx, cur_line)});
                if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                break;
            }
            case LOAD_GLOBAL: {
                PyObject* nm = PyTuple_GET_ITEM(f.co->co_names, a >> 1);
                PyObject* hit = nullptr;
                bool folded = false;
                if (!mutated_globals.contains(nm) && f.fn->func_globals && PyDict_CheckExact(f.fn->func_globals)) {
                    PyObject* g_hit = nullptr;
                    if (WatcherGraph::instance().watched_dict_lookup(fn->func_globals, nm, g_hit)) {
                        if (g_hit) {
                            // Never constant-fold a module global currently initialized to `None` (lazy singleton caches).
                            if (g_hit != Py_None) {
                                unit.watched_dict_keys.push_back({f.fn->func_globals, nm, g_hit});
                                hit = g_hit;
                                folded = true;
                            } else {
                                Py_DECREF(g_hit);
                            }
                        } else if (f.fn->func_builtins && PyDict_CheckExact(f.fn->func_builtins)) {
                            PyObject* b_hit = nullptr;
                            if (WatcherGraph::instance().watched_dict_lookup(f.fn->func_builtins, nm, b_hit) && b_hit) {
                                unit.watched_dict_keys.push_back({f.fn->func_globals, nm, nullptr});
                                unit.watched_dict_keys.push_back({f.fn->func_builtins, nm, b_hit});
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
                    if (!f.stk.push_back(cv)) return false;
                } else {
                    Py_XDECREF(hit);
                    uint16_t gv = const_pyobj(f.fn->func_globals, "globals");
                    uint16_t bv = f.fn->func_builtins ? const_pyobj(f.fn->func_builtins, "builtins") : mp.imm_i64(0, cur_line);
                    uint16_t nv = const_pyobj(nm, "gname");
                    uint16_t r = call_rt_nz(
                        &v16_rt_load_global, "v16_rt_load_global", {gv, bv, nv});
                    if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                }
                if ((a & 1) && !f.stk.push_back(BVal::make_null())) return false;
                break;
            }
            case STORE_GLOBAL: {
                if (f.stk.empty()) return false;
                seen_side_effect = true;
                uint16_t vo = box_val(f.pop1());
                uint16_t gv = const_pyobj(f.fn->func_globals, "globals");
                uint16_t nv = const_pyobj(PyTuple_GET_ITEM(f.co->co_names, a), "gname");
                (void)call_rt_nz(&v16_rt_store_global, "v16_rt_store_global", {gv, nv, vo});
                break;
            }
            case LOAD_ATTR: {
                if (f.stk.empty()) return false;
                BVal obj = f.pop1();
                if (!eval_load_attr_bc(obj, PyTuple_GET_ITEM(f.co->co_names, a >> 1),
                                       (a & 1) != 0, raw_op, ins.cache_ptr, depth, f.stk)) {
                    return false;
                }
                break;
            }
            case STORE_ATTR: {
                if (f.stk.size() < 2) return false;
                pin_borrowed_before_mutation(f);
                BVal obj = f.pop1(), val = f.pop1();
                eval_store_attr(obj, PyTuple_GET_ITEM(co->co_names, a), val, raw_op, ins.cache_ptr);
                break;
            }
            case LOAD_SUPER_ATTR: {
                if (f.stk.size() < 3) return false;
                BVal self_v = f.pop1(), cls_v = f.pop1(), sup_v = f.pop1();
                PyObject* anm = PyTuple_GET_ITEM(f.co->co_names, a >> 2);
                uint16_t r = call_rt_nz(&v16_rt_super_attr, "v16_rt_super_attr",
                    {box_val(sup_v), box_val(cls_v), box_val(self_v), const_pyobj(anm, "sattr")});
                if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                if ((a & 1) && !f.stk.push_back(BVal::make_null())) return false;
                break;
            }
            case POP_ITER: case BINARY_SLICE: case STORE_SLICE: case BUILD_SLICE: case BUILD_SET:
            case SET_ADD: case MAP_ADD: case BUILD_TUPLE: case BUILD_LIST: case BUILD_MAP:
            case LIST_APPEND: case UNPACK_SEQUENCE: case GET_ITER: case FOR_ITER:
                if (!eval_seq_op(f, ins_idx)) return false;
                break;
            case STORE_SUBSCR: {
                if (f.stk.size() < 3) return false;
                pin_borrowed_before_mutation(f);
                BVal sub = f.pop1(), cont = f.pop1(), val = f.pop1();
                if (!eval_store_subscr(cont, sub, val, raw_op, depth)) return false;
                break;
            }
            case UNARY_NEGATIVE:
                if (f.stk.empty() || !f.stk.push_back(eval_unary_negative(f.pop1()))) return false;
                break;
            case UNARY_NOT: {
                if (f.stk.empty()) return false;
                uint16_t t = to_truthy_i64(f.pop1());
                if (!f.stk.push_back(BVal::make_bool(mp.bin_i64(MachOp::XorI64, t, mp.imm_i64(1, cur_line), cur_line)))) return false;
                break;
            }
            case UNARY_INVERT: {
                if (f.stk.empty()) return false;
                BVal x = f.pop1();
                if (x.kind == BKind::Scalar && (x.vt == ValType::Int64 || x.vt == ValType::Bool)) {
                    if (!f.stk.push_back(BVal::make_i64(mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line), cur_line)))) return false;
                } else {
                    if (!no_observable_mutations) seen_side_effect = true;
                    uint16_t r = call_rt_nz(&PyNumber_Invert, "PyNumber_Invert", {box_val(x)});
                    if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                }
                break;
            }
            case TO_BOOL: {
                if (f.stk.empty()) return false;
                if (!f.stk.push_back(BVal::make_bool(to_truthy_i64(f.pop1())))) return false;
                break;
            }
            case BINARY_OP: {
                if (f.stk.size() < 2) return false;
                BVal r = f.pop1(), l = f.pop1();
                if (a == 5 && f.pending_anon_list1_n > 0 && l.kind == BKind::IterPad &&
                    f.pending_anon_list1[f.pending_anon_list1_n - 1].stk_idx == f.stk.size()) {
                    if (!eval_anon_list_repeat(f, r, a)) return false;
                    break;
                }
                if (has_proven_all_f64_lists && a >= 13 && a < 26 && l.kind != BKind::Scalar) {
                    retry_without_proven_list_f64 = true;
                    return false;
                }
                if (!f.stk.push_back(eval_binary_op(a, l, r, raw_op, depth))) return false;
                break;
            }
            case COMPARE_OP: {
                if (f.stk.size() < 2) return false;
                BVal r = f.pop1(), l = f.pop1();
                if (!f.stk.push_back(eval_compare_op(a, l, r, raw_op))) return false;
                break;
            }
            case IS_OP: {
                if (f.stk.size() < 2) return false;
                BVal r = f.pop1(), l = f.pop1();
                auto is_non_none = [](const BVal& v) noexcept -> bool {
                    return v.kind == BKind::Scalar || v.kind == BKind::VirtTuple || v.kind == BKind::VirtStruct ||
                           v.kind == BKind::VirtSlice || v.kind == BKind::ListSliceView;
                };
                if ((l.known_const == Py_None && is_non_none(r)) || (r.known_const == Py_None && is_non_none(l))) {
                    const int64_t bv = a ? 1 : 0;
                    if (!f.stk.push_back(BVal::make_bool(mp.imm_i64(bv, cur_line), true, bv))) return false;
                    break;
                }
                const bool l_bool = (l.kind == BKind::Scalar && l.vt == ValType::Bool);
                const bool r_bool = (r.kind == BKind::Scalar && r.vt == ValType::Bool);
                if ((l.kind == BKind::PyObj || l_bool) && (r.kind == BKind::PyObj || r_bool)) {
                    uint16_t lv = (l_bool && r_bool) ? l.vreg : box_val(l);
                    uint16_t rv = (l_bool && r_bool) ? r.vreg : box_val(r);
                    uint16_t d = cmp_i64(a ? CondCode::Ne : CondCode::Eq, lv, rv);
                    if (!f.stk.push_back(BVal::make_bool(d))) return false;
                    break;
                }
                // Unboxed Int64/Float64 or virtual aggregates cannot preserve Python object identity via re-boxing:
                // refuse compilation cleanly so Stock CPython executes `is` / `is not` with exact identity semantics!
                return false;
            }
            case CONTAINS_OP: {
                if (f.stk.size() < 2) return false;
                BVal seq = f.pop1(), item = f.pop1();
                uint16_t r = call_rt_nonneg(&v16_rt_contains, "v16_rt_contains",
                    {box_val(seq), box_val(item), mp.imm_i64(a ? 1 : 0, cur_line)});
                if (!f.stk.push_back(BVal::make_bool(r))) return false;
                break;
            }
            case CALL: case CALL_KW: {
                PyObject* kwn = nullptr;
                if (b == CALL_KW) {
                    if (f.stk.empty()) return false;
                    BVal kwv = f.pop1();
                    if (!kwv.known_const || !PyTuple_Check(kwv.known_const)) return false;
                    kwn = kwv.known_const;
                }
                if (int(f.stk.size()) < a + 2) return false;
                arena_vec<BVal> pargs(arena);
                if (!pargs.resize(static_cast<size_t>(a))) return false;
                for (int i = a - 1; i >= 0; --i) pargs[size_t(i)] = f.pop1();
                BVal self_v = f.pop1(), fn_v = f.pop1();
                const uint8_t next_b = (ins_idx + 1 < f.dec_code.size()) ? f.dec_code[ins_idx + 1].base_op : 0;
                if (int ir = kwn ? 0 : try_eval_iter_call(f, ins_idx, fn_v, self_v, pargs.span())) {
                    if (ir < 0) return false;
                    break;
                }
                pin_borrowed_before_mutation(f);
                const bool discard_res = (next_b == POP_TOP && !f.cfg.is_join(npc));
                BVal cv = eval_call(fn_v, self_v, pargs.span(), kwn, mut_attrs, depth, discard_res);
                if (cv.kind == BKind::NullMarker) return false;
                if (!f.stk.push_back(cv)) return false;
                break;
            }
            case CALL_INTRINSIC_1: {
                if (f.stk.empty()) return false;
                if (a == 5) break; // INTRINSIC_UNARY_POSITIVE (+x)
                if (a == 6) {      // INTRINSIC_LIST_TO_TUPLE
                    BVal l = f.pop1();
                    uint16_t t = call_rt_nz(&PySequence_Tuple, "PySequence_Tuple", {box_val(l)});
                    if (!f.stk.push_back(BVal::make_obj(keep_in_nursery(t), nullptr, &PyTuple_Type))) return false;
                    break;
                }
                return false;
            }
            case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: {
                if (f.stk.empty()) return false;
                BVal cv = f.pop1();
                const Py_ssize_t tpc = npc + a;
                uint16_t cond_v = to_truthy_i64(cv);
                if (!sync_to_join(f, tpc)) return false;
                mp.emit({.op = (b == POP_JUMP_IF_TRUE) ? MachOp::BranchNonZero : MachOp::BranchZero,
                         .lhs = cond_v, .target_label = f.pc_lbl[size_t(tpc)],
                         .py_line = cur_line});
                break;
            }
            case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE: {
                if (f.stk.empty()) return false;
                BVal cv = f.pop1();
                const Py_ssize_t tpc = npc + a;
                if (cv.kind == BKind::Scalar || cv.kind == BKind::VirtTuple || cv.kind == BKind::VirtStruct) {
                    if (b == POP_JUMP_IF_NOT_NONE) {
                        if (!sync_to_join(f, tpc)) return false;
                        mp.jmp(f.pc_lbl[size_t(tpc)], cur_line);
                        f.dead = true;
                    }
                    break;
                }
                uint16_t py = box_val(cv), none_v = const_pyobj(Py_None, "None");
                if (!sync_to_join(f, tpc)) return false;
                mp.br_cmp((b == POP_JUMP_IF_NONE) ? CondCode::Eq : CondCode::Ne, py, none_v, f.pc_lbl[size_t(tpc)], cur_line);
                break;
            }
            case JUMP_FORWARD: {
                const Py_ssize_t tpc = npc + a;
                if (!sync_to_join(f, tpc)) return false;
                mp.jmp(f.pc_lbl[size_t(tpc)], cur_line);
                f.dead = true;
                break;
            }
            case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT: {
                const Py_ssize_t tpc = npc - a;
                if (seen_side_effect && tpc >= 0 && size_t(tpc) < f.pc_slots && !f.hdr_se_at_entry[size_t(tpc)]) {
                    if (depth == 0 && forced_se_hdrs && forced_se_hdr_n && *forced_se_hdr_n < forced_se_hdrs->size()) {
                        (*forced_se_hdrs)[(*forced_se_hdr_n)++] = uint32_t(tpc);
                        retry_with_se_loop_hdr = true;
                    }
                    return false;
                }
                if (!sync_to_join(f, tpc)) return false;
                mp.jmp(f.pc_lbl[size_t(tpc)], cur_line);
                f.dead = true;
                break;
            }
            case RAISE_VARARGS: {
                if (a > 1 || int(f.stk.size()) < a) return false;
                uint16_t exc = (a == 1) ? box_val(f.pop1()) : mp.imm_i64(0, cur_line);
                (void)call_rt(&v16_rt_raise_exc, "v16_rt_raise_exc", {exc}, true);
                mp.jmp(lbl_callee_exc, cur_line);
                f.dead = true;
                break;
            }
            case RETURN_VALUE: {
                if (f.stk.empty()) return false;
                BVal rv = f.pop1();
                if (depth == 0) {
                    uint16_t ro = box_owned_ret(rv);
                    emit_ssa_rec(SsaOp::RetPyObj, ValType::PyObj);
                    mp.emit({.op = MachOp::MovReg, .dst = v_ret_obj, .lhs = ro, .py_line = cur_line});
                    mp.jmp(lbl_func_ret, cur_line);
                } else {
                    if (rv.kind == BKind::MaybeF64) rv = BVal::make_obj(box_val(rv));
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
                f.dead = true;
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
    void* buf, compile_arena& ar, PyFunctionObject* fn, PyCodeObject* co,
    CompiledPyUnit& u, bool box_joins, bool en_sroa, bool inspect) {
    return ::new (buf) MixedSsaCompiler(ar, fn, co, u, box_joins, en_sroa, inspect);
}

void destroy_mixed_compiler(MixedSsaState* st) noexcept {
    if (st) static_cast<MixedSsaCompiler*>(st)->~MixedSsaCompiler();
}

bool compile_root_frame(MixedSsaState& st, PyFunctionObject* fn, PyCodeObject* co,
    std::span<const BVal> init_args, uint64_t root_join_live,
    uint64_t must_pyslot_mask, const arena_hash_set<std::string_view>& mut_attrs,
    const BytecodeCfg& root_cfg) {
    auto& comp = static_cast<MixedSsaCompiler&>(st);
    arena_vec<LocalHome> root_homes(comp.arena);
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
