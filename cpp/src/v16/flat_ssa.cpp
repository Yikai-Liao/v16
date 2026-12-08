#include "mixed_compiler.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace v16::detail {

struct MixedSsaCompiler : MixedSsaState {
    using MixedSsaState::MixedSsaState;

    uint16_t stage_vc_args(std::span<const BVal> args) {
        std::array<uint16_t, 16> ba{};
        for (size_t i = 0; i < args.size(); ++i) ba[i] = box_val(args[i]);
        uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
        for (size_t i = 0; i < args.size(); ++i)
            mp.st_i64(stg, int32_t(i * 8), ba[i], cur_line);
        return stg;
    }

    void record_inlined_func(PyFunctionObject* inl_fn) {
        if (!inl_fn) return;
        (void)WatcherGraph::instance().watch_before_read_func(inl_fn);
        keep_py_ref(reinterpret_cast<PyObject*>(inl_fn));
        record_watched_func(inl_fn);
        if (inl_fn->func_globals && PyDict_CheckExact(inl_fn->func_globals) &&
            inl_fn->func_globals != root_fn->func_globals) {
            unit.watched_dicts.push_back(inl_fn->func_globals);
        }
        if (inl_fn->func_builtins && PyDict_CheckExact(inl_fn->func_builtins) &&
            inl_fn->func_builtins != root_fn->func_builtins &&
            inl_fn->func_builtins != root_fn->func_globals) {
            unit.watched_dicts.push_back(inl_fn->func_builtins);
        }
    }

    void emit_method_unshadowed_guard(uint16_t self_o, uint16_t otp, PyTypeObject* guard_cls, PyObject* mname, uint16_t slow_lbl) {
        if (guard_cls) {
            if (guard_cls->tp_getattro != PyObject_GenericGetAttr) {
                mp.jmp(slow_lbl, cur_line);
                return;
            }
            if (!(guard_cls->tp_flags & Py_TPFLAGS_MANAGED_DICT) && guard_cls->tp_dictoffset == 0) {
                return; // Slotted class with no instance __dict__: method cannot be shadowed!
            }
#if !defined(Py_GIL_DISABLED)
            const auto sg = v16::core::inspect_inline_shadow_guard(guard_cls, mname);
            if (sg.ok) {
                emit_inline_values_guard(self_o, otp, guard_cls, slow_lbl);
                uint16_t cur_dk = mp.ld_i64(otp, abi::PYHEAPTYPE_CACHED_KEYS_OFF, cur_line);
                mp.br_cmp(CondCode::Ne, cur_dk,
                          mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(sg.dk_ptr), "ht_cached_keys"), cur_line),
                          slow_lbl, cur_line);
                if (sg.match_idx >= 0) {
                    int32_t val_off = int32_t(guard_cls->tp_basicsize + abi::PYDICTV_VALUES_OFF + sg.match_idx * 8);
                    uint16_t shadow_v = mp.ld_i64(self_o, val_off, cur_line);
                    mp.emit({.op = MachOp::BranchNonZero, .lhs = shadow_v, .target_label = slow_lbl, .py_line = cur_line});
                } else {
                    uint16_t cur_ne = mp.ld_i64(cur_dk, sg.dk_nentries_off, cur_line);
                    mp.br_cmp_imm(CondCode::Ne, cur_ne, int32_t(sg.nentries), slow_lbl, cur_line);
                }
                return;
            }
#endif
        } else {
            uint16_t ga = mp.ld_i64(otp, abi::PYTYPE_GETATTRO_OFF, cur_line);
            mp.br_cmp(CondCode::Ne, ga,
                      mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr), "PyObject_GenericGetAttr"), cur_line),
                      slow_lbl, cur_line);
        }
        uint16_t ok_unsh = call_rt(&v16_rt_method_unshadowed, "v16_rt_method_unshadowed",
            {self_o, const_pyobj(mname, "mname")});
        mp.emit({.op = MachOp::BranchZero, .lhs = ok_unsh, .target_label = slow_lbl, .py_line = cur_line});
    }
    AttrPicSite* alloc_attr_pic(PyObject* attr_name, PyTypeObject* seed_tp = nullptr) {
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

    MethPicSite* alloc_meth_pic(PyObject* meth_name, PyTypeObject* seed_tp = nullptr, PyFunctionObject* seed_fn = nullptr, uint32_t seed_ver = 0) {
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

    void emit_cold_raise_void(void* fn_ptr, const char* sym, uint16_t err_lbl) {
        uint16_t ok_lbl = mp.new_label();
        mp.jmp(ok_lbl, cur_line);
        mp.mark(err_lbl, cur_line);
        emit_c_call(mp, MachOp::CallConstPtrI64, fn_ptr, sym, {}, cur_line, true);
        mp.jmp(lbl_callee_exc, cur_line);
        mp.mark(ok_lbl, cur_line);
    }

    uint16_t emit_checked_seq_index(uint16_t seq_v, uint16_t idx_v, uint16_t slow_lbl) {
        uint16_t sz = mp.ld_i64(seq_v, abi::PYVAR_SIZE_OFF, cur_line), idx = mp.new_vreg(false);
        uint16_t nn = mp.new_label();
        mp.emit({.op = MachOp::MovReg, .dst = idx, .lhs = idx_v, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ge, idx, 0, nn, cur_line);
        mp.emit({.op = MachOp::MovReg, .dst = idx,
                 .lhs = mp.bin_i64(MachOp::AddI64, idx, sz, cur_line), .py_line = cur_line});
        mp.mark(nn, cur_line);
        mp.br_cmp_imm(CondCode::Lt, idx, 0, slow_lbl, cur_line);
        mp.br_cmp(CondCode::Ge, idx, sz, slow_lbl, cur_line);
        return idx;
    }

    BVal finish_i64_binop_ovf(
        int oparg, uint16_t ia, uint16_t ib, uint16_t fast_v, uint16_t ovf_lbl) {
        uint16_t done_lbl = mp.new_label(), out_o = mp.new_vreg(false);
        uint16_t boxed_fast = box_val(BVal::make_i64(fast_v));
        mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = boxed_fast, .py_line = cur_line});
        mp.jmp(done_lbl, cur_line);
        mp.mark(ovf_lbl, cur_line);
        uint16_t r = call_rt_nz(&v16_rt_binop_i64_ovf, "v16_rt_binop_i64_ovf",
            {mp.imm_i64(oparg, cur_line), ia, ib}, true);
        uint16_t nr = keep_in_nursery(r);
        mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = nr, .py_line = cur_line});
        mp.mark(done_lbl, cur_line);
        return BVal::make_obj(out_o, nullptr, &PyLong_Type);
    }

    void emit_attr_store_guard(
        uint16_t py_o, PyTypeObject* tp, uint32_t exp_ver, bool is_slot, uint16_t fail_lbl) {
        uint16_t otp = emit_guard_tp_ver(py_o, exp_ver, fail_lbl);
        if (!is_slot) emit_inline_values_guard(py_o, otp, tp, fail_lbl);
    }

    BVal finalize_call_obj(uint16_t r, bool discard_result, int dest_pyslot = -1, PyTypeObject* rtp = nullptr) {
        if (discard_result) {
            emit_inline_decref(r);
            return BVal::make_pad();
        }
        if (dest_pyslot >= 0) {
            move_pyslot(dest_pyslot, r);
            return BVal::make_pad();
        }
        return BVal::make_obj(keep_in_nursery(r), nullptr, rtp);
    }

    uint16_t box_val_impl(const BVal& v, bool nursery) {
        if (v.kind == BKind::PyObj) {
            return nursery ? v.vreg : emit_inline_incref(v.vreg);
        }
        if (v.kind == BKind::Scalar) {
            if (v.vt == ValType::Bool) {
                emit_ssa_rec(SsaOp::BoxBool, ValType::PyObj);
                uint16_t t_obj = const_pyobj(Py_True, "Py_True");
                uint16_t f_obj = const_pyobj(Py_False, "Py_False");
                uint16_t r = mp.new_vreg(false);
                mp.emit({.op = MachOp::SelectI64, .dst = r, .lhs = t_obj, .rhs = f_obj, .fn_vreg = v.vreg, .py_line = cur_line});
                return r;
            }
            if (v.vt == ValType::Int64) {
                if (v.has_ci && v.ci >= rt::SMALL_INT_MIN && v.ci <= rt::SMALL_INT_MAX) {
                    uint16_t c = const_pyobj(rt::fast_small_int_table()[v.ci - rt::SMALL_INT_MIN], "small_int");
                    return nursery ? c : emit_inline_incref(c);
                }
                emit_ssa_rec(SsaOp::BoxInt64, ValType::PyObj);
                uint16_t adj = mp.add_imm(v.vreg, static_cast<int32_t>(-rt::SMALL_INT_MIN), cur_line);
                uint16_t slow_bi = mp.new_label(), done_bi = mp.new_label(), out_bi = mp.new_vreg(false);
                mp.br_cmp_imm(CondCode::Lt, adj, 0, slow_bi, cur_line);
                mp.br_cmp_imm(CondCode::Gt, adj, static_cast<int32_t>(rt::SMALL_INT_COUNT - 1), slow_bi, cur_line);
                uint16_t tbl_p = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(rt::fast_small_int_table()), "small_int_tbl"), cur_line);
                uint16_t hit_o = mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl_p, mp.bin_i64(MachOp::ShlI64, adj, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);
                if (!nursery) hit_o = emit_inline_incref(hit_o);
                mp.emit({.op = MachOp::MovReg, .dst = out_bi, .lhs = hit_o, .py_line = cur_line});
                mp.jmp(done_bi, cur_line);
                mp.mark(slow_bi, cur_line);
                uint16_t r = call_rt_nz(&v16_rt_box_i64, "v16_rt_box_i64", {v.vreg}, true);
                mp.emit({.op = MachOp::MovReg, .dst = out_bi, .lhs = nursery ? keep_in_nursery(r) : r, .py_line = cur_line});
                mp.mark(done_bi, cur_line);
                return out_bi;
            }
            if (v.vt == ValType::Float64) {
                emit_ssa_rec(SsaOp::BoxFloat64, ValType::PyObj);
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble),
                                         "PyFloat_FromDouble", {v.vreg}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                return nursery ? keep_in_nursery(r) : r;
            }
        }
        if (v.kind == BKind::VirtTuple) {
            std::array<uint16_t, 8> boxed{};
            for (uint8_t i = 0; i < v.agg_n; ++i) {
                BVal el; el.kind = (v.agg_vt[i] == ValType::PyObj) ? BKind::PyObj : BKind::Scalar;
                el.vt = v.agg_vt[i]; el.vreg = v.agg_v[i];
                el.exact_tp = v.agg_tp[i]; el.elem_vt = v.agg_evt[i];
                boxed[i] = box_val_impl(el, true);
            }
            if (v.agg_n == 2) {
                uint16_t t = call_rt_nz(&v16_rt_tuple2, "v16_rt_tuple2", {boxed[0], boxed[1]});
                return nursery ? keep_in_nursery(t) : t;
            }
            uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
            for (uint8_t i = 0; i < v.agg_n; ++i) mp.st_i64(stg, int32_t(i * 8), boxed[i], cur_line);
            uint16_t t = call_rt_nz(
                &v16_rt_build_tuple, "v16_rt_build_tuple", {stg, mp.imm_i64(v.agg_n, cur_line)});
            return nursery ? keep_in_nursery(t) : t;
        }
        if (v.kind == BKind::VirtSlice) {
            uint16_t none_o = const_pyobj(Py_None, "None");
            auto part = [&](int i) -> uint16_t {
                if ((v.slice_mask >> i) & 1u) return none_o;
                if (v.agg_vt[size_t(i)] == ValType::PyObj) return v.agg_v[size_t(i)];
                return box_val_impl(BVal::make_i64(v.agg_v[size_t(i)]), true);
            };
            uint16_t sl = call_rt_nz(&v16_rt_build_slice, "v16_rt_build_slice",
                {part(0), part(1), (v.agg_n == 3) ? part(2) : mp.imm_i64(0, cur_line)});
            return nursery ? keep_in_nursery(sl) : sl;
        }
        if (v.kind == BKind::ListSliceView) {
            uint16_t r = call_rt_nz(&v16_rt_eval_slice_view, "v16_rt_eval_slice_view",
                {v.vreg, v.agg_v[0], v.agg_v[1], v.agg_v[2], mp.imm_i64(v.slice_mask, cur_line)});
            return nursery ? keep_in_nursery(r) : r;
        }
        if (v.kind == BKind::VirtStruct && v.sroa_id >= 0 && v.sroa_id < int(sroa_objs.size())) {
            auto& st = sroa_objs[size_t(v.sroa_id)];
            if (nursery) {
                st.escaped = true;
                retry_without_sroa = true;
                return const_pyobj(Py_None, "None");
            }
            std::array<uint16_t, 8> fobjs{};
            for (int i = 0; i < st.schema.num_fields; ++i)
                fobjs[size_t(i)] = st.init[size_t(i)] ? box_val_impl(st.fields[size_t(i)], true) : const_pyobj(Py_None, "None");
            PyObject* nm_tup = PyTuple_New(st.schema.num_fields);
            for (int i = 0; i < st.schema.num_fields; ++i) PyTuple_SET_ITEM(nm_tup, i, Py_NewRef(st.schema.names[size_t(i)]));
            keep_py_ref(nm_tup);
            Py_DECREF(nm_tup);
            uint16_t nm_ptr = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>( reinterpret_cast<PyTupleObject*>(nm_tup)->ob_item ), "sroa_names"), cur_line);
            uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
            for (int i = 0; i < st.schema.num_fields; ++i) mp.st_i64(stg, i * 8, fobjs[size_t(i)], cur_line);
            uint16_t tp_v = const_pyobj(reinterpret_cast<PyObject*>(st.cls), st.cls->tp_name);
            uint16_t inst = call_rt_nz(&v16_rt_new_heap_instance, "v16_rt_new_heap_instance",
                {tp_v, nm_ptr, stg, mp.imm_i64(st.schema.num_fields, cur_line)});
            return inst;
        }
        return const_pyobj(Py_None, "None");
    }

    uint16_t box_val(const BVal& v) { return box_val_impl(v, true); }
    uint16_t box_owned_ret(const BVal& v) { return box_val_impl(v, false); }

    uint16_t to_f64(const BVal& v) {
        if (v.kind == BKind::Scalar) {
            if (v.vt == ValType::Float64) return v.vreg;
            uint16_t d = mp.new_vreg(true);
            mp.emit({.op = MachOp::CvtI64ToF64, .dst = d, .lhs = v.vreg, .py_line = cur_line});
            emit_ssa_rec(SsaOp::IntToFloat, ValType::Float64);
            return d;
        }
        if (!can_bail()) {
            emitted_forbidden_bail = true;
            retry_with_boxed_joins = true;
            return mp.imm_f64(0.0, cur_line);
        }
        uint16_t py = box_val(v);
        return emit_unbox_f64(mp, py, ok_slot, lbl_bail_type, cur_line, true);
    }

    uint16_t to_f64_ic_safe(const BVal& v) {
        if (v.kind == BKind::Scalar || can_bail()) return to_f64(v);
        uint16_t py = box_val(v), d = mp.new_vreg(true), slow = mp.new_label(), done = mp.new_label();
        emit_guard_type(py, &PyFloat_Type, slow, "PyFloat_Type");
        mp.emit({.op = MachOp::LoadF64, .dst = d, .lhs = py, .imm32 = abi::PYFLOAT_FVAL_OFF, .py_line = cur_line});
        mp.jmp(done, cur_line);
        mp.mark(slow, cur_line);
        uint16_t ok_ptr = mp.slot_addr(ok_slot, 0, cur_line);
        uint16_t ds = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_py_to_f64), "v16_rt_py_to_f64", {py, ok_ptr}, cur_line, true);
        mp.emit({.op = MachOp::BranchZero, .lhs = mp.ld_i64(ok_ptr, 0, cur_line), .target_label = lbl_callee_exc, .py_line = cur_line});
        mp.emit({.op = MachOp::MovF64, .dst = d, .lhs = ds, .py_line = cur_line});
        mp.mark(done, cur_line);
        return d;
    }

    uint16_t to_i64(const BVal& v) {
        if (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) return v.vreg;
        if (!can_bail()) {
            emitted_forbidden_bail = true;
            retry_with_boxed_joins = true;
            return mp.imm_i64(0, cur_line);
        }
        uint16_t py = box_val(v);
        return emit_unbox_i64(mp, py, ok_slot, lbl_bail_type, cur_line);
    }

    // Zero-bailout compact inline unbox for exact 0-or-1-digit `PyLong` (`|v| < 2^30`):
    // branches to `slow_lbl` on non-`PyLong` (including `bool` / subclasses) or >=2 digits.
    uint16_t emit_try_unbox_1digit_i64(uint16_t py_v, uint16_t slow_lbl) {
        uint16_t tp = mp.ld_i64(py_v, abi::PYOBJECT_TYPE_OFF, cur_line);
        mp.br_cmp(CondCode::Ne, tp, mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type"), cur_line), slow_lbl, cur_line);
        uint16_t tag = mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, cur_line);
        uint16_t ndig = mp.new_vreg(false);
        mp.emit({.op = MachOp::SarI64, .dst = ndig, .lhs = tag, .rhs = mp.imm_i64(3, cur_line), .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, cur_line);
        uint16_t res = mp.new_vreg(false);
        mp.emit({.op = MachOp::MovImm64, .dst = res, .imm64 = 0, .py_line = cur_line});
        uint16_t done = mp.new_label();
        mp.br_cmp_imm(CondCode::Eq, ndig, 0, done, cur_line);
        uint16_t d0 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF, .py_line = cur_line});
        uint16_t sgn = mp.bin_i64(MachOp::AndI64, tag, mp.imm_i64(3, cur_line), cur_line);
        uint16_t neg_d0 = mp.new_vreg(false);
        mp.emit({.op = MachOp::NegI64, .dst = neg_d0, .lhs = d0, .py_line = cur_line});
        uint16_t is_neg = mp.new_vreg(false);
        mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = is_neg, .lhs = sgn, .rhs = mp.imm_i64(2, cur_line), .py_line = cur_line});
        mp.emit({.op = MachOp::SelectI64, .dst = res, .lhs = neg_d0, .rhs = d0, .fn_vreg = is_neg, .py_line = cur_line});
        mp.mark(done, cur_line);
        return res;
    }

    uint16_t to_truthy_i64(const BVal& v) {
        if (v.kind == BKind::Scalar) {
            if (v.vt == ValType::Bool) return v.vreg;
            if (v.vt == ValType::Int64) {
                uint16_t r = mp.new_vreg(false);
                mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Ne, .dst = r, .lhs = v.vreg, .rhs = mp.imm_i64(0, cur_line), .py_line = cur_line});
                return r;
            }
            uint16_t r = mp.new_vreg(false);
            mp.emit({.op = MachOp::CmpF64, .cond = CondCode::Ne, .dst = r, .lhs = v.vreg, .rhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            return r;
        }
        if (v.kind == BKind::VirtTuple) return mp.imm_i64(v.agg_n > 0 ? 1 : 0, cur_line);
        if (v.kind == BKind::VirtStruct) return mp.imm_i64(1, cur_line);
        uint16_t py = box_val(v);
        uint16_t out_b = mp.new_vreg(false), check_f = mp.new_label(), slow_t = mp.new_label(), done_t = mp.new_label();
        mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_True, "Py_True"), check_f, cur_line);
        mp.emit({.op = MachOp::MovImm64, .dst = out_b, .imm64 = 1, .py_line = cur_line});
        mp.jmp(done_t, cur_line);
        mp.mark(check_f, cur_line);
        uint16_t is_fn = mp.new_label();
        mp.br_cmp(CondCode::Eq, py, const_pyobj(Py_False, "Py_False"), is_fn, cur_line);
        mp.br_cmp(CondCode::Ne, py, const_pyobj(Py_None, "None"), slow_t, cur_line);
        mp.mark(is_fn, cur_line);
        mp.emit({.op = MachOp::MovImm64, .dst = out_b, .imm64 = 0, .py_line = cur_line});
        mp.jmp(done_t, cur_line);
        mp.mark(slow_t, cur_line);
        const bool pure_builtin_truthy = v.proven_list_f64 && v.exact_tp == &PyList_Type;
        if (!no_observable_mutations && !pure_builtin_truthy) seen_side_effect = true;
        uint16_t r = call_rt_nonneg(&v16_rt_truthy, "v16_rt_truthy", {py}, true);
        mp.emit({.op = MachOp::MovReg, .dst = out_b, .lhs = r, .py_line = cur_line});
        mp.mark(done_t, cur_line);
        return out_b;
    }

    BVal load_const_val(PyObject* c) {
        if (PyBool_Check(c)) {
            int64_t bv = (c == Py_True) ? 1 : 0;
            return BVal::make_bool(mp.imm_i64(bv, cur_line), true, bv);
        }
        if (PyLong_CheckExact(c)) {
            int ov = 0; long long iv = PyLong_AsLongLongAndOverflow(c, &ov);
            if (!ov) return BVal::make_i64(mp.imm_i64(int64_t(iv), cur_line), true, int64_t(iv));
        }
        if (PyFloat_CheckExact(c)) {
            double dv = PyFloat_AS_DOUBLE(c);
            return BVal::make_f64(mp.imm_f64(dv, cur_line), true, dv);
        }
        return BVal::make_obj(const_pyobj(c, "const"), c, Py_TYPE(c));
    }

    BVal eval_binary_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op = 0, int depth = 0) {
        const int bop = (oparg >= 13 && oparg <= 25) ? (oparg - 13) : oparg;
        if (oparg == 26) {
            if (lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 &&
                (lhs.exact_tp == &PyBytes_Type || lhs.exact_tp == &PyByteArray_Type) && can_bail()) {
                const bool is_ba = (lhs.exact_tp == &PyByteArray_Type);
                uint16_t slow_b = mp.new_label(), done_b = mp.new_label(), bv = mp.new_vreg(false);
                mp.br_cmp(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYOBJECT_TYPE_OFF, cur_line),
                          mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(lhs.exact_tp), is_ba ? "PyByteArray_Type" : "PyBytes_Type"), cur_line), slow_b, cur_line);
                uint16_t idx = emit_checked_seq_index(lhs.vreg, rhs.vreg, slow_b);
                uint16_t base = is_ba ? mp.ld_i64(lhs.vreg, abi::PYBYTEARRAY_START_OFF, cur_line)
                                      : mp.add_imm(lhs.vreg, abi::PYBYTES_SVAL_OFF, cur_line);
                mp.emit({.op = MachOp::LoadU8, .dst = bv, .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line), .imm32 = 0, .py_line = cur_line});
                ++unit.fast_ops;
                mp.jmp(done_b, cur_line);
                mp.mark(slow_b, cur_line);
                uint16_t sr = call_rt_nz(
                    &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                mp.emit({.op = MachOp::MovReg, .dst = bv, .lhs = emit_unbox_i64(mp, keep_in_nursery(sr), ok_slot, lbl_bail_type, cur_line), .py_line = cur_line});
                mp.mark(done_b, cur_line);
                return BVal::make_i64(bv);
            }
            if (lhs.kind == BKind::VirtTuple && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 && rhs.has_ci) {
                int64_t idx = rhs.ci < 0 ? (int64_t(lhs.agg_n) + rhs.ci) : rhs.ci;
                if (idx >= 0 && idx < lhs.agg_n) {
                    ValType vt = lhs.agg_vt[size_t(idx)];
                    BVal r; r.kind = (vt == ValType::PyObj) ? BKind::PyObj : BKind::Scalar;
                    r.vt = vt; r.vreg = lhs.agg_v[size_t(idx)];
                    r.exact_tp = lhs.agg_tp[size_t(idx)]; r.elem_vt = lhs.agg_evt[size_t(idx)];
                    return r;
                }
            }
            if (rhs.kind == BKind::VirtSlice && lhs.kind == BKind::PyObj &&
                rhs.agg_vt[0] != ValType::PyObj && rhs.agg_vt[1] != ValType::PyObj && rhs.agg_vt[2] != ValType::PyObj) {
                BVal sv; sv.kind = BKind::ListSliceView; sv.vreg = lhs.vreg;
                sv.exact_tp = lhs.exact_tp; sv.elem_vt = lhs.elem_vt;
                sv.slice_mask = rhs.slice_mask; sv.agg_v = rhs.agg_v;
                return sv;
            }
            if (lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 &&
                rt::get_array_type() && rt::get_array_double_descr() &&
                lhs.exact_tp == rt::get_array_type() && lhs.elem_vt == ValType::Float64) {
                uint16_t slow_a = mp.new_label(), done_a = mp.new_label(), fv = mp.new_vreg(true);
                mp.br_cmp(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYOBJECT_TYPE_OFF, cur_line),
                          mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(rt::get_array_type()), "array_type"), cur_line), slow_a, cur_line);
                mp.br_cmp(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYARRAY_DESCR_OFF, cur_line),
                          mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(rt::get_array_double_descr()), "array_d_descr"), cur_line), slow_a, cur_line);
                uint16_t idx = emit_checked_seq_index(lhs.vreg, rhs.vreg, slow_a);
                uint16_t base = mp.ld_i64(lhs.vreg, abi::PYARRAY_ITEM_OFF, cur_line);
                uint16_t ptr = mp.bin_i64(MachOp::AddI64, base, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line);
                mp.emit({.op = MachOp::LoadF64, .dst = fv, .lhs = ptr, .imm32 = 0, .py_line = cur_line});
                emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64);
                mp.jmp(done_a, cur_line);
                mp.mark(slow_a, cur_line);
                uint16_t sr = call_rt_nz(
                    &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = to_f64_ic_safe(BVal::make_obj(keep_in_nursery(sr))), .py_line = cur_line});
                mp.mark(done_a, cur_line);
                return BVal::make_f64(fv);
            }
            if (lhs.known_const && PyFrozenDict_CheckExact(lhs.known_const) &&
                ((rhs.known_const != nullptr) || (rhs.kind == BKind::Scalar && (rhs.has_ci || rhs.has_cf)))) {
                PyObject* kt = rhs.known_const ? Py_NewRef(rhs.known_const)
                             : (rhs.has_ci ? PyLong_FromLongLong(rhs.ci) : PyFloat_FromDouble(rhs.cf));
                if (kt) {
                    PyObject* hit = PyDict_GetItemWithError(lhs.known_const, kt);
                    Py_DECREF(kt); PyErr_Clear();
                    if (hit) {
                        unit.intrinsics.push_back({cur_line, "pep814_frozendict_const_fold", "PyFrozenDict_CheckExact"});
                        return load_const_val(hit);
                    }
                }
            }
            if (lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && (rhs.vt == ValType::Int64 || rhs.vt == ValType::Bool) &&
                (lhs.exact_tp == &PyList_Type || lhs.elem_vt != ValType::Unknown || raw_op == BINARY_OP_SUBSCR_LIST_INT)) {
                const bool proven_list_f64 = (lhs.elem_vt == ValType::Float64 && lhs.proven_list_f64 && lhs.exact_tp == &PyList_Type);
                const bool fast_unbox_f64 = (lhs.elem_vt == ValType::Float64) && (can_bail() || proven_list_f64);
                const bool fast_unbox_i64 = (lhs.elem_vt == ValType::Int64) && can_bail();
                const bool fast_unbox_bool = (lhs.elem_vt == ValType::Bool) && can_bail();
                uint16_t slow_sub = mp.new_label(), sub_done = mp.new_label();
                if (!proven_list_f64) {
                    uint16_t tp = mp.ld_i64(lhs.vreg, abi::PYOBJECT_TYPE_OFF, cur_line);
                    uint16_t non_list_lbl = ((fast_unbox_f64 || fast_unbox_i64 || fast_unbox_bool) && can_bail()) ? lbl_bail_type : slow_sub;
                    mp.br_cmp(CondCode::Ne, tp, mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type"), cur_line), non_list_lbl, cur_line);
                }
                uint16_t idx = emit_checked_seq_index(lhs.vreg, rhs.vreg, slow_sub);
                uint16_t items = mp.ld_i64(lhs.vreg, abi::PYLIST_ITEM_OFF, cur_line);
                uint16_t raw_it = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);

                if (fast_unbox_f64) {
                    emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64);
                    uint16_t fv = mp.new_vreg(true);
                    uint16_t fast_f = proven_list_f64
                        ? mp.ld_f64(raw_it, abi::PYFLOAT_FVAL_OFF, cur_line)
                        : emit_unbox_f64(mp, raw_it, ok_slot, lbl_bail_type, cur_line, false);
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = fast_f, .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(slow_sub, cur_line);
                    uint16_t sr = call_rt_nz(
                        &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                    uint16_t sn = keep_in_nursery(sr);
                    uint16_t slow_f = proven_list_f64
                        ? mp.imm_f64(0.0, cur_line)
                        : emit_unbox_f64(mp, sn, ok_slot, lbl_bail_type, cur_line, false);
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = slow_f, .py_line = cur_line});
                    mp.mark(sub_done, cur_line);
                    return BVal::make_f64(fv);
                }
                if (fast_unbox_i64) {
                    ++unit.fast_ops;
                    uint16_t iv = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = iv, .lhs = emit_unbox_i64(mp, raw_it, ok_slot, lbl_bail_type, cur_line), .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(slow_sub, cur_line);
                    uint16_t sr = call_rt_nz(
                        &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                    mp.emit({.op = MachOp::MovReg, .dst = iv, .lhs = emit_unbox_i64(mp, keep_in_nursery(sr), ok_slot, lbl_bail_type, cur_line), .py_line = cur_line});
                    mp.mark(sub_done, cur_line);
                    return BVal::make_i64(iv);
                }
                if (fast_unbox_bool) {
                    ++unit.fast_ops;
                    uint16_t bv = mp.new_vreg(false);
                    emit_guard_type(raw_it, &PyBool_Type, lbl_bail_type, "PyBool_Type");
                    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = bv, .lhs = raw_it, .rhs = const_pyobj(Py_True, "Py_True"), .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(slow_sub, cur_line);
                    uint16_t sr = call_rt_nz(
                        &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                    mp.emit({.op = MachOp::MovReg, .dst = bv, .lhs = to_truthy_i64(BVal::make_obj(keep_in_nursery(sr))), .py_line = cur_line});
                    mp.mark(sub_done, cur_line);
                    return BVal::make_bool(bv);
                }
                ++unit.fast_ops;
                uint16_t out_o = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = raw_it, .py_line = cur_line});
                mp.jmp(sub_done, cur_line);
                mp.mark(slow_sub, cur_line);
                if (!no_observable_mutations && !(lhs.proven_list_f64 && lhs.exact_tp == &PyList_Type)) seen_side_effect = true;
                uint16_t sr = call_rt_nz(
                    &v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true);
                mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(sr), .py_line = cur_line});
                mp.mark(sub_done, cur_line);
                return BVal::make_obj(out_o, nullptr, nullptr, ValType::Unknown, nullptr, true);
            }
            if (lhs.kind == BKind::PyObj && lhs.exact_tp && (lhs.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && active_mut_attrs) {
                PyObject* gi = _PyType_Lookup(lhs.exact_tp, PyUnicode_InternFromString("__getitem__"));
                if (gi && PyFunction_Check(gi)) {
                    auto* gfn = reinterpret_cast<PyFunctionObject*>(gi);
                    auto* gco = reinterpret_cast<PyCodeObject*>(gfn->func_code);
                    if (can_inline_callee(gfn, gco, depth + 1)) {
                        Checkpoint ck = save_ckpt();
                        ArenaVec<BVal> iargs(arena);
                        BVal inl_ret;
                        if (iargs.push_back(lhs) && iargs.push_back(rhs) &&
                            resolve_inline_args(gfn, gco, iargs) &&
                            compile_frame(gfn, gco, iargs.span(), {}, *active_mut_attrs, depth + 1, inl_ret) && !retry_without_sroa) {
                            keep_py_ref(reinterpret_cast<PyObject*>(lhs.exact_tp));
                            record_inlined_func(gfn);
                            unit.intrinsics.push_back({cur_line, "inline_py_func", "__getitem__"});
                            return inl_ret;
                        }
                        restore_ckpt(ck);
                    }
                }
            }
            if (!no_observable_mutations) seen_side_effect = true;
            uint16_t lo = box_val(lhs), ro = box_val(rhs);
            uint16_t r = call_rt_nz(&v16_rt_subscr, "v16_rt_subscr", {lo, ro});
            return BVal::make_obj(keep_in_nursery(r));
        }

        if (can_bail() &&
            (raw_op == BINARY_OP_ADD_FLOAT || raw_op == BINARY_OP_SUBTRACT_FLOAT || raw_op == BINARY_OP_MULTIPLY_FLOAT) &&
            (lhs.kind == BKind::Scalar || lhs.kind == BKind::PyObj) && (rhs.kind == BKind::Scalar || rhs.kind == BKind::PyObj)) {
            lhs = BVal::make_f64(to_f64_ic_safe(lhs));
            rhs = BVal::make_f64(to_f64_ic_safe(rhs));
        }

        if (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
            if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64 || bop == 11) {
                uint16_t fa = to_f64(lhs), fb = to_f64(rhs);
                if (bop == 0 || bop == 10 || bop == 5 || bop == 11) {
                    if (bop == 11) mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                    MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64 : (bop == 5) ? MachOp::MulF64 : MachOp::DivF64;
                    SsaOp sop = (bop == 0) ? SsaOp::AddF64 : (bop == 10) ? SsaOp::SubF64 : (bop == 5) ? SsaOp::MulF64 : SsaOp::DivF64;
                    emit_ssa_rec(sop, ValType::Float64); ++unit.fast_ops;
                    return BVal::make_f64(mp.bin_f64(mop, fa, fb, cur_line));
                }
                if (bop == 8) {
                    auto emit_pow_ovf_check = [&](uint16_t base_f, uint16_t res_f) {
                        uint16_t pos_inf = mp.imm_f64(std::numeric_limits<double>::infinity(), cur_line);
                        uint16_t abs_r = mp.new_vreg(true);
                        mp.emit({.op = MachOp::AbsF64, .dst = abs_r, .lhs = res_f, .py_line = cur_line});
                        uint16_t chk_base = mp.new_label(), ok_ov = mp.new_label();
                        mp.br_fcmp(CondCode::Eq, abs_r, pos_inf, chk_base, cur_line);
                        mp.jmp(ok_ov, cur_line);
                        mp.mark(chk_base, cur_line);
                        uint16_t abs_b = mp.new_vreg(true);
                        mp.emit({.op = MachOp::AbsF64, .dst = abs_b, .lhs = base_f, .py_line = cur_line});
                        mp.br_fcmp(CondCode::Lt, abs_b, pos_inf, lbl_raise_overflow, cur_line);
                        mp.mark(ok_ov, cur_line);
                    };
                    if ((rhs.has_cf && rhs.cf == 2.0) || (rhs.has_ci && rhs.ci == 2)) {
                        emit_ssa_rec(SsaOp::MulF64, ValType::Float64);
                        uint16_t sq = mp.bin_f64(MachOp::MulF64, fa, fa, cur_line);
                        emit_pow_ovf_check(fa, sq);
                        return BVal::make_f64(sq);
                    }
                    if (can_bail()) {
                        if (rhs.has_cf && (rhs.cf == 0.5 || rhs.cf == -0.5 || rhs.cf == -1.5)) {
                            uint16_t slow_p = mp.new_label(), done_p = mp.new_label();
                            uint16_t out_p = mp.new_vreg(true);
                            // Fast path strictly for `fa > 0.0` (handles `-0.0**0.5 == +0.0`, `-inf**0.5 == +inf`, `-4.0**-0.5 == complex`, `0.0**-0.5 -> ZeroDivisionError` via slow_p)
                            uint16_t pos_p = mp.new_label();
                            mp.br_fcmp(CondCode::Gt, fa, mp.imm_f64(0.0, cur_line), pos_p, cur_line);
                            mp.jmp(slow_p, cur_line);
                            mp.mark(pos_p, cur_line);
                            uint16_t sq = mp.new_vreg(true);
                            mp.emit({.op = MachOp::SqrtF64, .dst = sq, .lhs = fa, .py_line = cur_line});
                            emit_ssa_rec(SsaOp::SqrtF64, ValType::Float64);
                            if (rhs.cf == 0.5) {
                                mp.emit({.op = MachOp::MovF64, .dst = out_p, .lhs = sq, .py_line = cur_line});
                            } else {
                                uint16_t den = (rhs.cf == -1.5) ? mp.bin_f64(MachOp::MulF64, fa, sq, cur_line) : sq;
                                emit_ssa_rec(SsaOp::DivF64, ValType::Float64);
                                uint16_t q = mp.bin_f64(MachOp::DivF64, mp.imm_f64(1.0, cur_line), den, cur_line);
                                emit_pow_ovf_check(fa, q);
                                mp.emit({.op = MachOp::MovF64, .dst = out_p, .lhs = q, .py_line = cur_line});
                            }
                            mp.jmp(done_p, cur_line);
                            mp.mark(slow_p, cur_line);
                            uint16_t st_ptr = mp.slot_addr(ok_slot, 0, cur_line);
                            uint16_t pr = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_pow_f64),
                                                      "v16_rt_pow_f64", {fa, fb, st_ptr}, cur_line, true);
                            uint16_t st_v = mp.ld_i64(st_ptr, 0, cur_line);
                            mp.br_cmp_imm(CondCode::Eq, st_v, 1, lbl_callee_exc, cur_line);
                            mp.br_cmp_imm(CondCode::Eq, st_v, 2, lbl_bail_type, cur_line);
                            mp.emit({.op = MachOp::MovF64, .dst = out_p, .lhs = pr, .py_line = cur_line});
                            mp.mark(done_p, cur_line);
                            return BVal::make_f64(out_p);
                        }
                        uint16_t st_ptr = mp.slot_addr(ok_slot, 0, cur_line);
                        emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
                        uint16_t pr = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_pow_f64),
                                                  "v16_rt_pow_f64", {fa, fb, st_ptr}, cur_line);
                        uint16_t st_v = mp.ld_i64(st_ptr, 0, cur_line);
                        mp.br_cmp_imm(CondCode::Eq, st_v, 1, lbl_callee_exc, cur_line);
                        mp.br_cmp_imm(CondCode::Eq, st_v, 2, lbl_bail_type, cur_line);
                        return BVal::make_f64(pr);
                    }
                    // After seen_side_effect: fall through to `v16_rt_binop` (`PyNumber_Power`) so complex/overflow/div0 execute in-place!
                }
                if (bop == 2) {
                    mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                    return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64,
                                                      reinterpret_cast<void*>(&v16_rt_float_floordiv),
                                                      "v16_rt_float_floordiv", {fa, fb}, cur_line));
                }
            } else {
                uint16_t ia = lhs.vreg, ib = rhs.vreg;
                if (bop == 0 || bop == 10 || bop == 5) {
                    const I64Bound la = (lhs.vt == ValType::Bool) ? I64Bound::Fits29 : lhs.i64_bound;
                    const I64Bound rb = (rhs.vt == ValType::Bool) ? I64Bound::Fits29 : rhs.i64_bound;
                    SsaOp sop = (bop == 0) ? SsaOp::AddI64 : (bop == 10) ? SsaOp::SubI64 : SsaOp::MulI64;
                    if ((bop == 0 || bop == 10) && la != I64Bound::Unknown && rb != I64Bound::Unknown) {
                        // Both operands are proven |v| <= 2^61 => |a +/- b| <= 2^62 < INT64_MAX (overflow impossible!).
                        I64Bound res_bd = I64Bound::Unknown;
                        if (la == I64Bound::Fits29 && rb == I64Bound::Fits29) res_bd = I64Bound::Fits30;
                        else if ((la == I64Bound::Fits29 && rb == I64Bound::Fits30) || (la == I64Bound::Fits30 && rb == I64Bound::Fits29)) res_bd = I64Bound::Fits31;
                        else if (static_cast<uint8_t>(la) <= static_cast<uint8_t>(I64Bound::Fits31) && static_cast<uint8_t>(rb) <= static_cast<uint8_t>(I64Bound::Fits31)) res_bd = I64Bound::Fits61;
                        uint16_t d = mp.bin_i64((bop == 0) ? MachOp::AddI64 : MachOp::SubI64, ia, ib, cur_line);
                        emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                        return BVal::make_i64(d, false, 0, res_bd);
                    }
                    if (bop == 5 && la != I64Bound::Unknown && rb != I64Bound::Unknown &&
                        static_cast<uint8_t>(la) <= static_cast<uint8_t>(I64Bound::Fits31) &&
                        static_cast<uint8_t>(rb) <= static_cast<uint8_t>(I64Bound::Fits31)) {
                        // Both operands are proven |v| <= 2^31 - 1 => |a * b| < 2^62 < INT64_MAX (overflow impossible!).
                        const I64Bound res_bd = (static_cast<uint8_t>(la) <= static_cast<uint8_t>(I64Bound::Fits30) &&
                                                 static_cast<uint8_t>(rb) <= static_cast<uint8_t>(I64Bound::Fits30))
                                                    ? I64Bound::Fits61
                                                    : I64Bound::Unknown;
                        uint16_t d = mp.bin_i64(MachOp::MulI64, ia, ib, cur_line);
                        emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                        return BVal::make_i64(d, false, 0, res_bd);
                    }
                    MachOp mop = (bop == 0) ? MachOp::AddI64Ovf : (bop == 10) ? MachOp::SubI64Ovf : MachOp::MulI64Ovf;
                    uint16_t ovf_lbl = can_bail() ? lbl_bail_ovf : mp.new_label();
                    uint16_t d = mp.new_vreg(false);
                    mp.emit({.op = mop, .dst = d, .lhs = ia, .rhs = ib, .target_label = ovf_lbl,
                             .py_line = cur_line});
                    emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                    return can_bail() ? BVal::make_i64(d)
                                      : finish_i64_binop_ovf(oparg, ia, ib, d, ovf_lbl);
                }
                if (bop == 2 || bop == 6) {
                    mp.emit({.op = MachOp::BranchZero, .lhs = ib, .target_label = lbl_raise_div0, .py_line = cur_line});
                    if (bop == 2) {
                        uint16_t nm1 = mp.new_label(), nc = mp.new_vreg(false);
                        uint16_t ovf_lbl = can_bail() ? lbl_bail_ovf : mp.new_label();
                        mp.br_cmp_imm(CondCode::Ne, ib, -1, nm1, cur_line);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = nc, .lhs = mp.imm_i64(0, cur_line),
                                 .rhs = ia, .target_label = ovf_lbl, .py_line = cur_line});
                        mp.mark(nm1, cur_line);
                        if (!can_bail()) {
                            emit_ssa_rec(SsaOp::FloorDivI64, ValType::Int64);
                            uint16_t q = call_rt(
                                &v16_rt_floordiv_i64, "v16_rt_floordiv_i64", {ia, ib});
                            return finish_i64_binop_ovf(oparg, ia, ib, q, ovf_lbl);
                        }
                    }
                    void* fp = (bop == 2) ? reinterpret_cast<void*>(&v16_rt_floordiv_i64) : reinterpret_cast<void*>(&v16_rt_mod_i64);
                    emit_ssa_rec((bop == 2) ? SsaOp::FloorDivI64 : SsaOp::ModI64, ValType::Int64);
                    const I64Bound mod_bd = (bop == 6 && rhs.has_ci && rhs.ci != 0 &&
                                             rhs.ci >= -I64_BOUND_F29 && rhs.ci <= I64_BOUND_F29)
                                                ? I64Bound::Fits29
                                                : I64Bound::Unknown;
                    return BVal::make_i64(emit_c_call(mp, MachOp::CallConstPtrI64, fp, (bop == 2) ? "v16_rt_floordiv_i64" : "v16_rt_mod_i64", {ia, ib}, cur_line),
                                          false, 0, mod_bd);
                }
                const bool both_bool = (lhs.vt == ValType::Bool && rhs.vt == ValType::Bool);
                if (bop == 1) {
                    emit_ssa_rec(SsaOp::BitAndI64, both_bool ? ValType::Bool : ValType::Int64);
                    uint16_t r = mp.bin_i64(MachOp::AndI64, ia, ib, cur_line);
                    if (both_bool) return BVal::make_bool(r);
                    const I64Bound and_bd = ((lhs.has_ci && lhs.ci >= 0 && lhs.ci <= I64_BOUND_F29) ||
                                             (rhs.has_ci && rhs.ci >= 0 && rhs.ci <= I64_BOUND_F29))
                                                ? I64Bound::Fits29
                                                : I64Bound::Unknown;
                    return BVal::make_i64(r, false, 0, and_bd);
                }
                if (bop == 7) {
                    uint16_t r = mp.bin_i64(MachOp::OrI64, ia, ib, cur_line);
                    return both_bool ? BVal::make_bool(r) : BVal::make_i64(r);
                }
                if (bop == 12) {
                    uint16_t r = mp.bin_i64(MachOp::XorI64, ia, ib, cur_line);
                    return both_bool ? BVal::make_bool(r) : BVal::make_i64(r);
                }
                if (bop == 9) {
                    uint16_t neg_sh = mp.new_label();
                    mp.br_cmp_imm(CondCode::Lt, ib, 0, neg_sh, cur_line);
                    emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_neg_shift), "v16_rt_raise_neg_shift", neg_sh);
                    uint16_t cap = mp.new_label(), sh = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = sh, .lhs = ib, .py_line = cur_line});
                    mp.br_cmp_imm(CondCode::Lt, sh, 63, cap, cur_line);
                    mp.emit({.op = MachOp::MovImm64, .dst = sh, .imm64 = 63, .py_line = cur_line});
                    mp.mark(cap, cur_line);
                    emit_ssa_rec(SsaOp::SarI64, ValType::Int64);
                    return BVal::make_i64(mp.bin_i64(MachOp::SarI64, ia, sh, cur_line));
                }
                if (bop == 3) {
                    uint16_t neg_sh = mp.new_label(), sh_done = mp.new_label();
                    uint16_t d = mp.new_vreg(false);
                    uint16_t ovf_lbl = can_bail() ? lbl_bail_ovf : mp.new_label();
                    mp.br_cmp_imm(CondCode::Lt, ib, 0, neg_sh, cur_line);
                    emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_neg_shift), "v16_rt_raise_neg_shift", neg_sh);
                    mp.emit({.op = MachOp::MovImm64, .dst = d, .imm64 = 0, .py_line = cur_line});
                    mp.emit({.op = MachOp::BranchZero, .lhs = ia, .target_label = sh_done, .py_line = cur_line});
                    mp.br_cmp_imm(CondCode::Ge, ib, 63, ovf_lbl, cur_line);
                    uint16_t s_res = mp.bin_i64(MachOp::ShlI64, ia, ib, cur_line);
                    uint16_t back = mp.bin_i64(MachOp::SarI64, s_res, ib, cur_line);
                    mp.br_cmp(CondCode::Ne, back, ia, ovf_lbl, cur_line);
                    mp.emit({.op = MachOp::MovReg, .dst = d, .lhs = s_res, .py_line = cur_line});
                    mp.mark(sh_done, cur_line);
                    emit_ssa_rec(SsaOp::ShlI64, ValType::Int64);
                    ++unit.fast_ops;
                    return can_bail() ? BVal::make_i64(d)
                                      : finish_i64_binop_ovf(oparg, ia, ib, d, ovf_lbl);
                }
            }
        }

        // Post-side-effect zero-bailout inline fast path for exact 1-digit `PyLong` `+`, `-`, `%` with `Int64`
        // (e.g., `self._count += 1`, `self._moves_done += 1`, `random.next() % 10 + 1`).
        if (!can_bail() && lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 &&
            (bop == 0 || bop == 10 || (bop == 6 && rhs.has_ci && rhs.ci > 0 && rhs.ci <= I64_BOUND_F29))) {
            uint16_t slow_bi = mp.new_label(), done_bi = mp.new_label(), out_bi = mp.new_vreg(false);
            uint16_t la = emit_try_unbox_1digit_i64(lhs.vreg, slow_bi);
            uint16_t res_i = mp.new_vreg(false);
            if (bop == 0 || bop == 10) {
                if (rhs.has_ci && rhs.ci >= -I64_BOUND_F29 && rhs.ci <= I64_BOUND_F29) {
                    res_i = mp.bin_i64((bop == 0) ? MachOp::AddI64 : MachOp::SubI64, la, rhs.vreg, cur_line);
                } else {
                    mp.emit({.op = (bop == 0) ? MachOp::AddI64Ovf : MachOp::SubI64Ovf,
                             .dst = res_i, .lhs = la, .rhs = rhs.vreg, .target_label = slow_bi, .py_line = cur_line});
                }
            } else {
                // Positive constant divisor `rhs.ci > 0`: exact Python floor modulo, zero overflow/div0 possible.
                res_i = call_rt(&v16_rt_mod_i64, "v16_rt_mod_i64", {la, rhs.vreg});
            }
            mp.emit({.op = MachOp::MovReg, .dst = out_bi, .lhs = box_val(BVal::make_i64(res_i)), .py_line = cur_line});
            ++unit.fast_ops;
            mp.jmp(done_bi, cur_line);
            mp.mark(slow_bi, cur_line);
            if (!no_observable_mutations) seen_side_effect = true;
            uint16_t sr = call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                {mp.imm_i64(oparg, cur_line), lhs.vreg, box_val(rhs)}, true);
            mp.emit({.op = MachOp::MovReg, .dst = out_bi, .lhs = keep_in_nursery(sr), .py_line = cur_line});
            mp.mark(done_bi, cur_line);
            return BVal::make_obj(out_bi);
        }

        if (bop == 5 && lhs.kind == BKind::PyObj && lhs.exact_tp == &PyList_Type &&
            ((rhs.kind == BKind::Scalar && (rhs.vt == ValType::Int64 || rhs.vt == ValType::Bool)) || rhs.kind == BKind::PyObj)) {
            uint16_t slow_rep = mp.new_label(), done_rep = mp.new_label(), out_rep = mp.new_vreg(false);
            emit_guard_type(lhs.vreg, &PyList_Type, slow_rep, "PyList_Type");
            mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYVAR_SIZE_OFF, cur_line), 1, slow_rep, cur_line);
            uint16_t cnt_v = (rhs.kind == BKind::Scalar) ? rhs.vreg : emit_try_unbox_1digit_i64(rhs.vreg, slow_rep);
            uint16_t items = mp.ld_i64(lhs.vreg, abi::PYLIST_ITEM_OFF, cur_line);
            uint16_t item0 = mp.ld_i64(items, 0, cur_line);
            uint16_t rl = call_rt_nz(
                &v16_rt_list_repeat_one, "v16_rt_list_repeat_one", {item0, cnt_v});
            mp.emit({.op = MachOp::MovReg, .dst = out_rep, .lhs = keep_in_nursery(rl), .py_line = cur_line});
            ++unit.fast_ops;
            mp.jmp(done_rep, cur_line);
            mp.mark(slow_rep, cur_line);
            if (!no_observable_mutations) seen_side_effect = true;
            uint16_t sr = call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                {mp.imm_i64(oparg, cur_line), lhs.vreg, box_val(rhs)}, true);
            mp.emit({.op = MachOp::MovReg, .dst = out_rep, .lhs = keep_in_nursery(sr), .py_line = cur_line});
            mp.mark(done_rep, cur_line);
            // `slow_rep` can return any Python object (e.g. custom `__mul__` returning `None`), so do NOT assert `&PyList_Type`.
            return BVal::make_obj(out_rep);
        }

        // Speculative operator dunder inlining (`__add__`, `__sub__`, `__mul__`, `__rmul__`, `__truediv__`) on `VirtStruct` / `HEAPTYPE`!
        if (active_mut_attrs && (bop == 0 || bop == 10 || bop == 5 || bop == 11)) {
            const char* dunder = (bop == 0) ? "__add__" : (bop == 10 ? "__sub__" : (bop == 5 ? "__mul__" : "__truediv__"));
            PyTypeObject* ltp = (lhs.kind == BKind::VirtStruct && lhs.sroa_id >= 0 && lhs.sroa_id < int(sroa_objs.size())) ? sroa_objs[size_t(lhs.sroa_id)].cls : lhs.exact_tp;
            PyTypeObject* rtp = (rhs.kind == BKind::VirtStruct && rhs.sroa_id >= 0 && rhs.sroa_id < int(sroa_objs.size())) ? sroa_objs[size_t(rhs.sroa_id)].cls : rhs.exact_tp;
            auto try_dunder = [&](PyTypeObject* dtp, const char* dnm, const BVal& a0, const BVal& a1, BVal& out_d) -> bool {
                if (!dtp || !(dtp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return false;
                PyObject* dm = _PyType_Lookup(dtp, PyUnicode_InternFromString(dnm));
                if (!dm || !PyFunction_Check(dm)) return false;
                auto* dfn = reinterpret_cast<PyFunctionObject*>(dm);
                auto* dco = reinterpret_cast<PyCodeObject*>(dfn->func_code);
                if (!can_inline_callee(dfn, dco, depth + 1)) return false;
                Checkpoint ck = save_ckpt();
                bool prev_rs = retry_without_sroa;
                ArenaVec<BVal> iargs(arena);
                if (iargs.push_back(a0) && iargs.push_back(a1) &&
                    resolve_inline_args(dfn, dco, iargs) &&
                    compile_frame(dfn, dco, iargs.span(), {}, *active_mut_attrs, depth + 1, out_d) && !retry_without_sroa) {
                    keep_py_ref(reinterpret_cast<PyObject*>(dtp));
                    record_inlined_func(dfn);
                    unit.intrinsics.push_back({cur_line, "inline_py_func", dnm});
                    ++unit.fast_ops;
                    return true;
                }
                retry_without_sroa = prev_rs;
                restore_ckpt(ck);
                return false;
            };
            BVal d_ret;
            if (ltp && (lhs.kind == BKind::VirtStruct || !seen_side_effect) && try_dunder(ltp, dunder, lhs, rhs, d_ret)) {
                if (lhs.kind != BKind::VirtStruct) {
                    // Note: exact_tp already proven on lhs
                }
                return d_ret;
            }
            if (bop == 5 && rtp && lhs.kind == BKind::Scalar && (rhs.kind == BKind::VirtStruct || !seen_side_effect) &&
                try_dunder(rtp, "__rmul__", rhs, lhs, d_ret)) {
                return d_ret;
            }
        }

        uint16_t lo = box_val(lhs), ro = box_val(rhs);
        if (!no_observable_mutations) seen_side_effect = true;
        ++unit.generic_fallback_ops;
        uint16_t r = call_rt_nz(
            &v16_rt_binop, "v16_rt_binop", {mp.imm_i64(oparg, cur_line), lo, ro});
        return BVal::make_obj(keep_in_nursery(r));
    }

    BVal eval_compare_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op = 0) {
        static constexpr CondCode kCc[6] = {CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
        const int idx = (oparg >> 5) & 7;
        const bool force_bool = (oparg & 16) != 0;
        if (can_bail() && idx <= 5 && force_bool && raw_op == COMPARE_OP_FLOAT &&
            (lhs.kind == BKind::Scalar || lhs.kind == BKind::PyObj) && (rhs.kind == BKind::Scalar || rhs.kind == BKind::PyObj)) {
            lhs = BVal::make_f64(to_f64_ic_safe(lhs));
            rhs = BVal::make_f64(to_f64_ic_safe(rhs));
        }
        if (idx <= 5 && lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
            uint16_t d = mp.new_vreg(false);
            if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64) {
                mp.emit({.op = MachOp::CmpF64, .cond = kCc[idx], .dst = d, .lhs = to_f64(lhs), .rhs = to_f64(rhs), .py_line = cur_line});
                emit_ssa_rec(SsaOp::CmpF64, ValType::Bool); ++unit.fast_ops;
            } else {
                mp.emit({.op = MachOp::CmpI64, .cond = kCc[idx], .dst = d, .lhs = lhs.vreg, .rhs = rhs.vreg, .py_line = cur_line});
                emit_ssa_rec(SsaOp::CmpI64, ValType::Bool); ++unit.fast_ops;
            }
            return BVal::make_bool(d);
        }
        if (!can_bail() && idx <= 5 && force_bool &&
            ((lhs.kind == BKind::PyObj && (rhs.kind == BKind::PyObj || (rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64))) ||
             (rhs.kind == BKind::PyObj && lhs.kind == BKind::Scalar && lhs.vt == ValType::Int64))) {
            uint16_t slow_c = mp.new_label(), done_c = mp.new_label(), out_c = mp.new_vreg(false);
            uint16_t la = (lhs.kind == BKind::Scalar) ? lhs.vreg : emit_try_unbox_1digit_i64(lhs.vreg, slow_c);
            uint16_t rb = (rhs.kind == BKind::Scalar) ? rhs.vreg : emit_try_unbox_1digit_i64(rhs.vreg, slow_c);
            mp.emit({.op = MachOp::CmpI64, .cond = kCc[idx], .dst = out_c, .lhs = la, .rhs = rb, .py_line = cur_line});
            emit_ssa_rec(SsaOp::CmpI64, ValType::Bool); ++unit.fast_ops;
            mp.jmp(done_c, cur_line);
            mp.mark(slow_c, cur_line);
            if (!no_observable_mutations) seen_side_effect = true;
            uint16_t lo = box_val(lhs), ro = box_val(rhs);
            uint16_t r = call_rt_nonneg(
                &v16_rt_richcmp, "v16_rt_richcmp", {lo, ro, mp.imm_i64(idx, cur_line)}, true);
            mp.emit({.op = MachOp::MovReg, .dst = out_c, .lhs = r, .py_line = cur_line});
            mp.mark(done_c, cur_line);
            return BVal::make_bool(out_c);
        }
        uint16_t lo = box_val(lhs), ro = box_val(rhs);
        if (!no_observable_mutations) seen_side_effect = true;
        if (!force_bool) {
            uint16_t r = call_rt_nz(
                &v16_rt_richcmp_obj, "v16_rt_richcmp_obj", {lo, ro, mp.imm_i64(idx, cur_line)});
            return BVal::make_obj(keep_in_nursery(r));
        }
        uint16_t r = call_rt_nonneg(
            &v16_rt_richcmp, "v16_rt_richcmp", {lo, ro, mp.imm_i64(idx, cur_line)});
        return BVal::make_bool(r);
    }

    BVal eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op, const v16::core::CoreCodeUnit* cache_ptr) {
        if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
            const std::string_view anm = rt::py_unicode_sv(attr_name);
            if (!anm.empty()) {
                if (const size_t* pit = promoted_self_map.find(anm)) {
                    const auto& pf = promoted_self_fields[*pit];
                    ++unit.fast_ops;
                    if (pf.vt == ValType::Float64) return BVal::make_f64(pf.vreg);
                    if (pf.vt == ValType::Bool) return BVal::make_bool(pf.vreg);
                    return BVal::make_i64(pf.vreg);
                }
                if (const BVal* hit = hoisted_self_attrs.find(anm)) {
                    ++unit.fast_ops;
                    return *hit;
                }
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
                if (cv && (PyFloat_CheckExact(cv) || (PyLong_CheckExact(cv) && !PyBool_Check(cv))) && can_bail() &&
                    tp->tp_getattro == PyObject_GenericGetAttr &&
                    !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
                    uint16_t py_o = box_val(obj);
                    emit_guard_type(py_o, tp, lbl_bail_type);
                    return load_const_val(cv);
                }
            }
        }

        uint16_t py_o = box_val(obj);
        rt::IcAttrHint ic = rt::read_ic_attr(raw_op, cache_ptr);
        uint32_t exp_ver = ic.valid ? ic.tp_ver : ((tp && tp->tp_version_tag) ? tp->tp_version_tag : 0u);
        AttrPicSite* pic = alloc_attr_pic(attr_name, tp);
        uint16_t pic_v = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(pic), "attr_pic"), cur_line);
        const int fb_slot = alloc_pyslot();
        ++unit.fast_ops;

        if (exp_ver != 0 && (ic.valid || lay.found)) {
            PyTypeObject* attr_tp = nullptr;
            ValType attr_evt = ValType::Unknown;
            if (tp && obj.sample_inst && Py_TYPE(obj.sample_inst) == tp && lay.found) {
                if (PyObject* fv = peek_live_attr_value(obj.sample_inst, lay)) {
                    if (rt::get_array_type() && Py_TYPE(fv) == rt::get_array_type() &&
                        *reinterpret_cast<const void* const*>(reinterpret_cast<const char*>(fv) + abi::PYARRAY_DESCR_OFF) == rt::get_array_double_descr()) {
                        attr_tp = rt::get_array_type();
                        attr_evt = ValType::Float64;
                    } else if (PyList_CheckExact(fv) && Py_SIZE(fv) > 0) {
                        attr_tp = &PyList_Type;
                        attr_evt = sample_list_elem_vt(fv);
                    }
                }
            }
            ValType unbox_vt = ValType::Unknown;
            if (tp && can_bail()) {
                AttrHint ah = infer_class_attr_hint(tp, attr_name);
                if (ah.vt == ValType::Float64 || ah.vt == ValType::Int64) unbox_vt = ah.vt;
                else if (obj.sample_inst && Py_TYPE(obj.sample_inst) == tp && lay.found) {
                    if (PyObject* fv = peek_live_attr_value(obj.sample_inst, lay); fv && PyFloat_CheckExact(fv))
                        unbox_vt = ValType::Float64;
                }
            }

            const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
            uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label();
            uint16_t otp = emit_guard_tp_ver(py_o, exp_ver, slow_lbl);
            (void)otp;

            uint16_t loaded = mp.new_vreg(false);
            if (is_slot) {
                int32_t off = ic.valid ? ic.byte_offset : lay.offset;
                uint16_t fv = mp.ld_i64(py_o, off, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = fv, .target_label = slow_lbl, .py_line = cur_line});
                mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = fv, .py_line = cur_line});
            } else {
#if !defined(Py_GIL_DISABLED)
                uint16_t valid_b = mp.new_vreg(false);
                if (tp) {
                    mp.emit({.op = MachOp::LoadU8, .dst = valid_b, .lhs = py_o, .imm32 = int32_t(tp->tp_basicsize + abi::PYDICTV_VALID_OFF), .py_line = cur_line});
                } else {
                    uint16_t bsz = mp.ld_i64(otp, abi::PYTYPE_BASICSIZE_OFF, cur_line);
                    mp.emit({.op = MachOp::LoadU8, .dst = valid_b, .lhs = mp.bin_i64(MachOp::AddI64, py_o, bsz, cur_line), .imm32 = abi::PYDICTV_VALID_OFF, .py_line = cur_line});
                }
                mp.emit({.op = MachOp::BranchZero, .lhs = valid_b, .target_label = slow_lbl, .py_line = cur_line});
                int32_t byte_off = ic.valid ? ic.byte_offset : lay.offset;
                uint16_t fv = mp.ld_i64(py_o, byte_off, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = fv, .target_label = slow_lbl, .py_line = cur_line});
                mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = fv, .py_line = cur_line});
#else
                mp.jmp(slow_lbl, cur_line);
#endif
            }
            mp.jmp(done_lbl, cur_line);

            mp.mark(slow_lbl, cur_line);
            uint16_t fb_addr = mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line);
            uint16_t gr = call_rt_nz(
                &v16_rt_pic_getattr, "v16_rt_pic_getattr", {py_o, pic_v, fb_addr}, true);
            mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = gr, .py_line = cur_line});
            mp.mark(done_lbl, cur_line);

            if (unbox_vt == ValType::Float64)
                return BVal::make_f64(emit_unbox_f64(mp, loaded, ok_slot, lbl_bail_type, cur_line, true));
            if (unbox_vt == ValType::Int64)
                return BVal::make_i64(emit_unbox_i64(mp, loaded, ok_slot, lbl_bail_type, cur_line));
            return BVal::make_obj(loaded, nullptr, attr_tp, attr_evt, nullptr, true);
        }

        // Dynamic 4-Way PIC with inline Slot-0 fast check (`fast_i16_tp` at +8, `fast_i16_ver` at +16, `fast_i16_off` at +20)!
#if !defined(Py_GIL_DISABLED)
        uint16_t slow_pic = mp.new_label(), done_pic = mp.new_label(), loaded_p = mp.new_vreg(false);
        uint16_t otp = mp.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, cur_line);
        uint16_t e0_tp = mp.ld_i64(pic_v, int32_t(offsetof(AttrPicSite, fast_i16_tp)), cur_line);
        mp.br_cmp(CondCode::Ne, otp, e0_tp, slow_pic, cur_line);
        uint16_t o_ver = mp.new_vreg(false), e_ver = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU32, .dst = o_ver, .lhs = otp, .imm32 = rt::kTpVersionOff, .py_line = cur_line});
        mp.emit({.op = MachOp::LoadU32, .dst = e_ver, .lhs = pic_v, .imm32 = int32_t(offsetof(AttrPicSite, fast_i16_ver)), .py_line = cur_line});
        mp.br_cmp(CondCode::Ne, o_ver, e_ver, slow_pic, cur_line);
        uint16_t vb16 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU8, .dst = vb16, .lhs = py_o, .imm32 = abi::PYOBJECT_SIZE + abi::PYDICTV_VALID_OFF, .py_line = cur_line});
        mp.emit({.op = MachOp::BranchZero, .lhs = vb16, .target_label = slow_pic, .py_line = cur_line});
        uint16_t boff = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = boff, .lhs = pic_v, .imm32 = int32_t(offsetof(AttrPicSite, fast_i16_off)), .py_line = cur_line});
        uint16_t fv0 = mp.ld_i64(mp.bin_i64(MachOp::AddI64, py_o, boff, cur_line), 0, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = fv0, .target_label = slow_pic, .py_line = cur_line});
        mp.emit({.op = MachOp::MovReg, .dst = loaded_p, .lhs = fv0, .py_line = cur_line});
        mp.jmp(done_pic, cur_line);

        mp.mark(slow_pic, cur_line);
        uint16_t fb_addr = mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line);
        uint16_t gr = call_rt_nz(&v16_rt_pic_getattr, "v16_rt_pic_getattr", {py_o, pic_v, fb_addr});
        mp.emit({.op = MachOp::MovReg, .dst = loaded_p, .lhs = gr, .py_line = cur_line});
        mp.mark(done_pic, cur_line);
        return BVal::make_obj(loaded_p, nullptr, nullptr, ValType::Unknown, nullptr, true);
#else
        uint16_t fb_addr = mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line);
        uint16_t gr = call_rt_nz(&v16_rt_pic_getattr, "v16_rt_pic_getattr", {py_o, pic_v, fb_addr});
        return BVal::make_obj(gr, nullptr, nullptr, ValType::Unknown, nullptr, true);
#endif
    }

    void eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val, uint8_t raw_op, const v16::core::CoreCodeUnit* cache_ptr) {
        if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
            const std::string_view anm = rt::py_unicode_sv(attr_name);
            if (!anm.empty()) {
                if (const size_t* pit = promoted_self_map.find(anm)) {
                    auto& pf = promoted_self_fields[*pit];
                    if (val.kind == BKind::Scalar && pf.vt == ValType::Float64) {
                        mp.emit({.op = MachOp::MovF64, .dst = pf.vreg, .lhs = to_f64(val), .py_line = cur_line});
                        pf.mutated = true; ++unit.fast_ops; return;
                    }
                    if (val.kind == BKind::Scalar &&
                        (pf.vt == ValType::Int64 || pf.vt == ValType::Bool) &&
                        (val.vt == ValType::Int64 || val.vt == ValType::Bool)) {
                        mp.emit({.op = MachOp::MovReg, .dst = pf.vreg, .lhs = val.vreg, .py_line = cur_line});
                        pf.mutated = true; ++unit.fast_ops; return;
                    }
                    // Storing a boxed PyObj or mismatched scalar into a register-promoted self field
                    // would leave `pf.vreg` stale for later loads and epilogue commits: abort promotion!
                    retry_without_self_promote = true;
                }
            }
        }
        if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
            auto& st = sroa_objs[size_t(obj.sroa_id)];
            int fidx = st.schema.index_of(attr_name);
            if (fidx >= 0) {
                st.fields[size_t(fidx)] = val;
                st.init[size_t(fidx)] = true;
                return;
            }
        }
        seen_side_effect = true;
        uint16_t py_o = box_val(obj);
        rt::IcAttrHint ic = rt::read_ic_attr(raw_op, cache_ptr);
        PyTypeObject* tp = obj.exact_tp;
        AttrLayout lay = tp ? resolve_attr_offset(tp, attr_name) : AttrLayout{};
        uint32_t exp_ver = ic.valid ? ic.tp_ver : ((tp && tp->tp_version_tag) ? tp->tp_version_tag : 0u);

        // Zero-allocation in-place float overwrite when slot holds unique (`ob_refcnt == 1`) `PyFloat`!
#if !defined(Py_GIL_DISABLED)
        if (exp_ver != 0 && val.kind == BKind::Scalar && val.vt == ValType::Float64 && (ic.valid || (lay.found && lay.can_store))) {
            const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
            int32_t off = ic.valid ? ic.byte_offset : lay.offset;
            uint16_t slow_st = mp.new_label(), fallback_set = mp.new_label(), st_done = mp.new_label();
            emit_attr_store_guard(py_o, tp, exp_ver, is_slot, fallback_set);
            uint16_t cur_f = mp.ld_i64(py_o, off, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = cur_f, .target_label = is_slot ? slow_st : fallback_set, .py_line = cur_line});
            emit_guard_type(cur_f, &PyFloat_Type, slow_st, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(cur_f, slow_st);
            mp.st_f64(cur_f, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreSlotFloatInplace, ValType::Unknown);
            mp.jmp(st_done, cur_line);

            mp.mark(slow_st, cur_line);
            uint16_t fbits = mp.new_vreg(false);
            mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = val.vreg, .py_line = cur_line});
            (void)call_rt_nz(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                {py_o, mp.imm_i64(off, cur_line), fbits}, true);
            mp.jmp(st_done, cur_line);

            mp.mark(fallback_set, cur_line);
            uint16_t bv = box_val(val), nm_v = const_pyobj(attr_name, "attr");
            (void)call_rt_nz(&v16_rt_setattr, "v16_rt_setattr", {py_o, nm_v, bv}, true);
            mp.mark(st_done, cur_line);
            return;
        }
#endif

        if (exp_ver != 0 && !(val.kind == BKind::Scalar && val.vt == ValType::Float64) &&
            (ic.valid || (lay.found && lay.can_store))) {
            const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
            int32_t off = ic.valid ? ic.byte_offset : lay.offset;
            uint16_t fallback_i = mp.new_label(), done_i = mp.new_label();
            emit_attr_store_guard(py_o, tp, exp_ver, is_slot, fallback_i);
            uint16_t cur_v = mp.ld_i64(py_o, off, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = cur_v, .target_label = fallback_i, .py_line = cur_line});
            uint16_t boxed_i = box_val(val);
            if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool)) {
                emit_inline_incref(boxed_i);
            }
            mp.st_i64(py_o, off, boxed_i, cur_line);
            emit_inline_decref(cur_v);
            ++unit.fast_ops;
            mp.jmp(done_i, cur_line);
            mp.mark(fallback_i, cur_line);
            AttrPicSite* pic_i = alloc_attr_pic(attr_name, tp);
            uint16_t pic_iv = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(pic_i), "attr_pic_st"), cur_line);
            (void)call_rt_nz(
                &v16_rt_pic_setattr, "v16_rt_pic_setattr", {py_o, pic_iv, box_val(val)}, true);
            mp.mark(done_i, cur_line);
            return;
        }
        AttrPicSite* pic_s = alloc_attr_pic(attr_name, tp);
        uint16_t pic_sv = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(pic_s), "attr_pic_st"), cur_line);
        ++unit.fast_ops;
        if (val.kind == BKind::Scalar && val.vt == ValType::Float64) {
            uint16_t fb = mp.new_vreg(false);
            mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = val.vreg, .py_line = cur_line});
            (void)call_rt_nz(&v16_rt_pic_setattr_f64, "v16_rt_pic_setattr_f64", {py_o, pic_sv, fb});
            return;
        }
        if (val.kind == BKind::Scalar && val.vt == ValType::Int64) {
            (void)call_rt_nz(
                &v16_rt_pic_setattr_i64, "v16_rt_pic_setattr_i64", {py_o, pic_sv, val.vreg});
            return;
        }
        uint16_t bv = box_val(val);
        (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr", {py_o, pic_sv, bv});
    }

    bool can_inline_callee(PyFunctionObject* fn, PyCodeObject* co, int depth) const noexcept {
        if (!fn || !co || depth >= 4 || fn == root_fn || !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
        if (fn->func_builtins && !PyDict_CheckExact(fn->func_builtins)) return false;
        if (!WatcherGraph::instance().watch_before_read_func(fn)) return false;
        if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
        if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
        if (Py_SIZE(co) > 450 || code_uses_frame_reflection(co)) return false;
        return rt::for_each_bytecode<false>(co, [](const rt::DecodedBc& ins) {
            const uint8_t b = ins.base_op;
            return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                     b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                     b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST ||
                     b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
        });
    }

    bool resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co, ArenaVec<BVal>& args) {
        if (arena.oom()) return false;
        if (!WatcherGraph::instance().watch_before_read_func(fn)) return false;
        record_watched_func(fn);
        const int exp = co->co_argcount;
        if (int(args.size()) == exp) return true;
        if (int(args.size()) > exp || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) return false;
        int ndef = int(PyTuple_GET_SIZE(fn->func_defaults)), min_a = exp - ndef;
        if (int(args.size()) < min_a) return false;
        for (int i = int(args.size()); i < exp; ++i) {
            if (!args.push_back(load_const_val(PyTuple_GET_ITEM(fn->func_defaults, i - min_a)))) return false;
        }
        return !arena.oom();
    }

    bool compile_frame(PyFunctionObject* fn, PyCodeObject* co, std::span<const BVal> init_args,
                       std::span<const LocalHome> root_homes, const ArenaHashSet<std::string_view>& mut_attrs,
                       int depth, BVal& out_inline_ret, const BytecodeCfg* precomputed_cfg = nullptr);

    uint16_t emit_pic_vcmethod_call(
        uint16_t mpic_v, uint16_t self_o, std::span<const BVal> pos_args,
        int64_t total_pos_args, uint16_t kw_o, bool cold) {
        std::array<uint16_t, 16> ba{};
        ba[0] = self_o;
        for (size_t i = 0; i < pos_args.size(); ++i) ba[i + 1] = box_val(pos_args[i]);
        // Stage `args[-1] = nullptr` at `vc_raw_slot[0]` and `args[0..N]` at `vc_raw_slot[1..N+1]`,
        // passing `stg = vc_raw_slot + 8` as `args` for PEP 590 `PY_VECTORCALL_ARGUMENTS_OFFSET`.
        uint16_t raw_stg = mp.slot_addr(vc_raw_slot, 0, cur_line);
        mp.st_i64(raw_stg, 0, mp.imm_i64(0, cur_line), cur_line);
        for (size_t i = 0; i <= pos_args.size(); ++i) mp.st_i64(raw_stg, int32_t((i + 1) * 8), ba[i], cur_line);
        uint16_t stg = mp.slot_addr(vc_raw_slot, 1, cur_line);
        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_pic_vcmethod),
                           "v16_rt_pic_vcmethod", {mpic_v, stg, mp.imm_i64(total_pos_args, cur_line), kw_o}, cur_line, cold);
    }

    BVal eval_call(const BVal& fn_val, const BVal& self_val, std::span<const BVal> pos_args, PyObject* kwnames,
                   const ArenaHashSet<std::string_view>& mut_attrs, int depth, bool discard_result = false, int dest_pyslot = -1) {
        const bool has_self = (self_val.kind != BKind::NullMarker);
        ArenaVec<BVal> full_args(arena);
        if (!full_args.reserve(pos_args.size() + 1)) return BVal::make_pad();
        if (has_self && !full_args.push_back(self_val)) return BVal::make_pad();
        for (const auto& a : pos_args) {
            if (!full_args.push_back(a)) return BVal::make_pad();
        }

        // 0. Direct Self-Recursion (`CallSelfI64` PC-relative native branch, zero trampoline/MRO!)
        bool is_direct_self = false;
        bool direct_self_is_method = false;
        if (!kwnames && depth == 0 && int(full_args.size()) == unit.expected_nargs) {
            if (fn_val.known_const == reinterpret_cast<PyObject*>(root_fn)) {
                is_direct_self = true;
            } else if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && self_val.exact_tp &&
                       self_val.exact_tp->tp_getattro == PyObject_GenericGetAttr &&
                       _PyType_Lookup(self_val.exact_tp, fn_val.known_const) == reinterpret_cast<PyObject*>(root_fn)) {
                is_direct_self = true;
                direct_self_is_method = true;
            }
        }
        if (is_direct_self) {
            if (self_rec_has_side_effects) seen_side_effect = true;
            const bool need_shadow_guard = direct_self_is_method &&
                ((self_val.exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) || self_val.exact_tp->tp_dictoffset != 0);
            uint16_t slow_self_m = need_shadow_guard ? mp.new_label() : 0;
            uint16_t done_self_m = need_shadow_guard ? mp.new_label() : 0;
            uint16_t self_guard_o = kInvalidVReg;
            if (need_shadow_guard) {
                self_guard_o = box_val(self_val);
                uint16_t otp = mp.ld_i64(self_guard_o, abi::PYOBJECT_TYPE_OFF, cur_line);
                mp.br_cmp(CondCode::Ne, otp,
                          const_pyobj(reinterpret_cast<PyObject*>(self_val.exact_tp), self_val.exact_tp->tp_name),
                          slow_self_m, cur_line);
                emit_method_unshadowed_guard(self_guard_o, otp, self_val.exact_tp, fn_val.known_const, slow_self_m);
            }
            uint16_t out_r = mp.new_vreg(false);
            if (unboxed_self_rec && inner_param_count == full_args.size() && full_args.size() <= 4) {
                std::array<uint16_t, 6> ca{kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg};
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
                        if (inner_param_tps[i] != nullptr && full_args[i].exact_tp != inner_param_tps[i]) {
                            if (i == 0 && v_root_self != kInvalidVReg && ao == v_root_self) {
                                // `self` already verified at outer entry
                            } else {
                                ok_args = false; break;
                            }
                        }
                        ca[i] = ao;
                    }
                }
                if (!ok_args) {
                    retry_with_boxed_joins = true;
                    return BVal::make_pad();
                }
                uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label();
                bool need_rec_bound_chk = false;
                if (unboxed_rec_bounded_i64) {
                    for (size_t i = 0; i < full_args.size(); ++i) {
                        if (inner_param_kinds[i] == HomeKind::Int64 && full_args[i].i64_bound != I64Bound::Fits29) {
                            need_rec_bound_chk = true;
                            mp.br_cmp(CondCode::Lt, ca[i], mp.imm_i64(-I64_BOUND_F29, cur_line), rec_slow, cur_line);
                            mp.br_cmp(CondCode::Gt, ca[i], mp.imm_i64(I64_BOUND_F29, cur_line), rec_slow, cur_line);
                        }
                    }
                }
                uint16_t next_d = mp.bin_i64(MachOp::SubI64, v_depth_rem, mp.imm_i64(1, cur_line), cur_line);
                ca[full_args.size()] = next_d;
                ca[full_args.size() + 1] = v_bail;
                uint16_t r = mp.new_vreg(false);
                const uint16_t self_arg_off = mp.push_call_args(std::span<const uint16_t>{ca.data(), full_args.size() + 2});
                mp.emit({.op = MachOp::CallSelfI64, .num_call_args = uint8_t(full_args.size() + 2), .dst = r,
                         .call_arg_off = self_arg_off, .py_line = cur_line});
                uint16_t ok_self = mp.new_label();
                mp.emit({.op = MachOp::BranchNonZero, .lhs = r, .target_label = ok_self, .py_line = cur_line});
                uint16_t bc_v = mp.ld_i64(v_bail, 0, cur_line);
                mp.emit({.op = MachOp::BranchNonZero, .lhs = bc_v, .target_label = lbl_prop_bail, .py_line = cur_line});
                mp.jmp(lbl_callee_exc, cur_line);
                mp.mark(ok_self, cur_line);
                mp.emit({.op = MachOp::MovReg, .dst = out_r, .lhs = r, .py_line = cur_line});
                if (need_rec_bound_chk) {
                    mp.jmp(rec_done, cur_line);
                    mp.mark(rec_slow, cur_line);
                    uint16_t stg = stage_vc_args(full_args.span());
                    uint16_t fn_c = const_pyobj(reinterpret_cast<PyObject*>(root_fn), "root_fn");
                    uint16_t r_orig = call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                        {fn_c, stg, mp.imm_i64(int64_t(full_args.size()), cur_line)}, true);
                    mp.emit({.op = MachOp::MovReg, .dst = out_r, .lhs = r_orig, .py_line = cur_line});
                    mp.mark(rec_done, cur_line);
                }
            } else {
                uint16_t stg = stage_vc_args(full_args.span());
                uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label();
                uint16_t ok_rec = call_rt(&v16_rt_rec_enter, "v16_rt_rec_enter", {});
                mp.emit({.op = MachOp::BranchZero, .lhs = ok_rec, .target_label = rec_slow, .py_line = cur_line});
                uint16_t r = mp.new_vreg(false);
                const uint16_t rec_arg_off = mp.push_call_args({stg, mp.imm_i64(int64_t(full_args.size()), cur_line), v_ctx, v_bail});
                mp.emit({.op = MachOp::CallSelfI64, .num_call_args = 4, .dst = r,
                         .call_arg_off = rec_arg_off, .py_line = cur_line});
                (void)call_rt(&v16_rt_rec_leave, "v16_rt_rec_leave", {});
                uint16_t ok_self = mp.new_label();
                mp.emit({.op = MachOp::BranchNonZero, .lhs = r, .target_label = ok_self, .py_line = cur_line});
                uint16_t bc_v = mp.ld_i64(v_bail, 0, cur_line);
                mp.emit({.op = MachOp::BranchNonZero, .lhs = bc_v, .target_label = lbl_prop_bail, .py_line = cur_line});
                mp.jmp(lbl_callee_exc, cur_line);
                mp.mark(ok_self, cur_line);
                mp.emit({.op = MachOp::MovReg, .dst = out_r, .lhs = r, .py_line = cur_line});
                mp.jmp(rec_done, cur_line);
                mp.mark(rec_slow, cur_line);
                uint16_t r_orig = call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                    {v_ctx, stg, mp.imm_i64(int64_t(full_args.size()), cur_line)}, true);
                mp.emit({.op = MachOp::MovReg, .dst = out_r, .lhs = r_orig, .py_line = cur_line});
                mp.mark(rec_done, cur_line);
            }
            if (need_shadow_guard) {
                mp.jmp(done_self_m, cur_line);
                mp.mark(slow_self_m, cur_line);
                MethPicSite* mpic = alloc_meth_pic(fn_val.known_const, self_val.exact_tp, root_fn, self_val.exact_tp->tp_version_tag);
                uint16_t mpic_v = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(mpic), "meth_pic"), cur_line);
                uint16_t r_fb = emit_pic_vcmethod_call(mpic_v, self_guard_o, pos_args, int64_t(1 + pos_args.size()), mp.imm_i64(0, cur_line), true);
                mp.emit({.op = MachOp::BranchZero, .lhs = r_fb, .target_label = lbl_callee_exc, .py_line = cur_line});
                mp.emit({.op = MachOp::MovReg, .dst = out_r, .lhs = r_fb, .py_line = cur_line});
                mp.mark(done_self_m, cur_line);
            }
            emit_ssa_rec(SsaOp::CallSelfUnboxed, ValType::PyObj);
            ++unit.fast_ops;
            return finalize_call_obj(out_r, discard_result, dest_pyslot);
        }

        // 0b. MethodTarget: Side-Effect-Safe Guarded Method Inlining + 4-Way Method PIC (`v16_rt_pic_vcmethod`)
        if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && pos_args.size() <= 15) {
            PyObject* mname = fn_val.known_const;
            if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyList_Type &&
                PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
                seen_side_effect = true;
                uint16_t lo = box_val(self_val), vo = box_val(pos_args[0]);
                (void)call_rt_nz(&v16_rt_list_append, "v16_rt_list_append", {lo, vo});
                ++unit.fast_ops;
                if (discard_result) return BVal::make_pad();
                if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, const_pyobj(Py_None, "None")); return BVal::make_pad(); }
                return BVal::make_obj(const_pyobj(Py_None, "None"), Py_None);
            }

            // Side-effect-safe guarded PEP 659 method inlining (branches to 4-way PIC on version mismatch, NEVER bails!)
            if (!kwnames && fn_val.meth_fn && fn_val.meth_tp_ver != 0 &&
                can_inline_callee(fn_val.meth_fn, reinterpret_cast<PyCodeObject*>(fn_val.meth_fn->func_code), depth + 1)) {
                auto* mfn = fn_val.meth_fn;
                auto* mco = reinterpret_cast<PyCodeObject*>(mfn->func_code);
                // Discover defining heap type if available in globals for slot offsets inside the guarded block
                PyTypeObject* guard_cls = self_val.exact_tp;
                if (!guard_cls && mfn->func_globals && PyDict_CheckExact(mfn->func_globals)) {
                    Py_BEGIN_CRITICAL_SECTION(mfn->func_globals);
                    Py_ssize_t gpos = 0; PyObject *gk = nullptr, *gv = nullptr;
                    while (PyDict_Next(mfn->func_globals, &gpos, &gk, &gv)) {
                        if (PyType_Check(gv) && reinterpret_cast<PyTypeObject*>(gv)->tp_version_tag == fn_val.meth_tp_ver) {
                            guard_cls = reinterpret_cast<PyTypeObject*>(gv);
                            break;
                        }
                    }
                    Py_END_CRITICAL_SECTION();
                }
                if (guard_cls && guard_cls->tp_getattro != PyObject_GenericGetAttr) {
                    goto skip_guarded_meth_inline;
                }
                Checkpoint ck = save_ckpt();
                bool prev_forbid = forbid_new_bails, prev_emit = emitted_forbidden_bail, prev_rs = retry_without_sroa, prev_rsp = retry_without_self_promote;
                const bool prev_se = seen_side_effect;
                const uint16_t saved_bail_type = lbl_bail_type;
                const uint16_t saved_bail_ovf = lbl_bail_ovf;
                bool outer_dirty_pfields = false;
                for (const auto& opf : promoted_self_fields) {
                    if (opf.mutated) { outer_dirty_pfields = true; break; }
                }
                const bool bail_to_slow_m = !outer_dirty_pfields;
                emitted_forbidden_bail = false;
                retry_without_self_promote = false;
                uint16_t self_o = box_val(self_val);
                uint16_t slow_m = mp.new_label(), done_m = mp.new_label();
                if (bail_to_slow_m) {
                    forbid_new_bails = false;
                    seen_side_effect = false;
                    lbl_bail_type = slow_m;
                    lbl_bail_ovf = slow_m;
                } else {
                    forbid_new_bails = true;
                }
                uint16_t otp = emit_guard_tp_ver(self_o, fn_val.meth_tp_ver, slow_m);
                emit_method_unshadowed_guard(self_o, otp, guard_cls, mname, slow_m);

                // Side-effect-safe pre-promotion of scalar self fields for guarded inline methods:
                // all type/valid/unbox checks branch cleanly to `slow_m` BEFORE any mutation!
                uint16_t saved_root_self = v_root_self;
                auto saved_pmap = std::move(promoted_self_map);
                auto saved_pfields = std::move(promoted_self_fields);
                promoted_self_map = ArenaHashMap<std::string_view, size_t>(arena);
                promoted_self_fields = ArenaVec<PromotedSelfField>(arena);
                bool did_inline_promote = false;
                bool has_mut_inline_promote = false;
                if (guard_cls && (guard_cls->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    // Check if mco has no external calls that could alias/mutate self fields
                    ArenaHashSet<std::string_view> m_mut(arena);
                    ArenaVec<uint8_t> m_mp(arena);
                    if (m_mp.resize_zeroed(size_t(mco->co_argcount))) {
                        bool m_rec = false, m_ext = false;
                        scan_mutations(arena, mfn, 0, m_mut, m_mp, m_rec, guard_cls, &m_ext);
                        const bool inline_vals_ok =
#if defined(Py_GIL_DISABLED)
                            !(guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES);
#else
                            true;
#endif
                        if (!m_ext && !m_rec && inline_vals_ok && !arena.oom()) {
                            if (guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES)
                                emit_inline_values_guard(self_o, otp, guard_cls, slow_m);
                            ArenaHashSet<std::string_view> seen_m(arena);
                            rt::for_each_bytecode<false>(mco, [&](const rt::DecodedBc& ins) {
                                if (arena.oom()) return false;
                                if ((ins.base_op == LOAD_ATTR && !(ins.arg & 1)) || ins.base_op == STORE_ATTR) {
                                    int nidx = (ins.base_op == LOAD_ATTR) ? (ins.arg >> 1) : ins.arg;
                                    if (nidx < PyTuple_GET_SIZE(mco->co_names)) {
                                        PyObject* nm_o = PyTuple_GET_ITEM(mco->co_names, nidx);
                                        const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                                        if (nm_sv.empty() || seen_m.contains(nm_sv)) return true;
                                        if (!seen_m.insert(nm_sv)) return false;
                                        AttrLayout lay = resolve_attr_offset(guard_cls, nm_o);
                                        if (!lay.found || !lay.can_store) return true;
                                        ValType fvt = infer_class_attr_hint(guard_cls, nm_o).vt;
                                        if (fvt != ValType::Int64 && fvt != ValType::Float64) return true;
                                        if (self_val.sample_inst && Py_TYPE(self_val.sample_inst) == guard_cls) {
                                            if (PyObject* live_fv = peek_live_attr_value(self_val.sample_inst, lay)) {
                                                if (fvt == ValType::Float64 && !PyFloat_CheckExact(live_fv)) return true;
                                                if (fvt == ValType::Int64 && (!PyLong_CheckExact(live_fv) || PyBool_Check(live_fv))) return true;
                                            }
                                        }
                                        // Under `forbid_new_bails`, Int64 arithmetic produces boxed PyObj on overflow-safe path,
                                        // so do not register-promote mutated Int64 fields unless local bail to `slow_m` is active.
                                        if (!bail_to_slow_m && fvt == ValType::Int64 && m_mut.contains(nm_sv)) return true;
                                        if (!promote_scalar_self_field(
                                                self_o, nm_o, nm_sv, lay.offset, fvt, slow_m))
                                            return false;
                                        did_inline_promote = true;
                                        if (m_mut.contains(nm_sv)) has_mut_inline_promote = true;
                                    }
                                }
                                return true;
                            });
                            if (did_inline_promote) v_root_self = self_o;
                        }
                    }
                }

                uint16_t saved_exc_lbl = lbl_callee_exc, saved_div0_lbl = lbl_raise_div0, saved_ovf_lbl = lbl_raise_overflow;
                uint16_t inl_exc_lbl = 0, inl_div0_lbl = 0, inl_ovf_lbl = 0;
                if (has_mut_inline_promote) {
                    inl_exc_lbl = mp.new_label();
                    inl_div0_lbl = mp.new_label();
                    inl_ovf_lbl = mp.new_label();
                    lbl_callee_exc = inl_exc_lbl;
                    lbl_raise_div0 = inl_div0_lbl;
                    lbl_raise_overflow = inl_ovf_lbl;
                }

                PyObject* guarded_sample = (self_val.sample_inst && Py_TYPE(self_val.sample_inst) == guard_cls)
                    ? self_val.sample_inst : nullptr;
                BVal guarded_self = BVal::make_obj(self_o, nullptr, guard_cls, self_val.elem_vt, guarded_sample, true);
                ArenaVec<BVal> iargs(arena);
                bool iargs_ok = !arena.oom() && iargs.reserve(pos_args.size() + 1) && iargs.push_back(guarded_self);
                for (size_t pi = 0; iargs_ok && pi < pos_args.size(); ++pi) iargs_ok = iargs.push_back(pos_args[pi]);
                BVal inl_ret;
                const bool inl_ok = iargs_ok && resolve_inline_args(mfn, mco, iargs) &&
                    compile_frame(mfn, mco, iargs.span(), {}, mut_attrs, depth + 1, inl_ret) &&
                    !emitted_forbidden_bail && !retry_without_sroa && !retry_without_self_promote && !arena.oom() &&
                    (discard_result || inl_ret.kind == BKind::Scalar || inl_ret.kind == BKind::PyObj);
                lbl_callee_exc = saved_exc_lbl;
                lbl_raise_div0 = saved_div0_lbl;
                lbl_raise_overflow = saved_ovf_lbl;
                bool any_inline_pf_mut = false;
                if (inl_ok && has_mut_inline_promote) {
                    for (const auto& pf : promoted_self_fields) {
                        if (pf.mutated) { any_inline_pf_mut = true; break; }
                    }
                    auto emit_inline_pfield_commits = [&](bool cold_exc) {
                        for (const auto& pf : promoted_self_fields) {
                            if (!pf.mutated) continue;
                            if (pf.vt == ValType::Float64) {
                                emit_slot_commit_f64(self_o, pf.byte_off, pf.vreg, !cold_exc);
                            } else if (!cold_exc) {
                                uint16_t old_i = mp.ld_i64(self_o, pf.byte_off, cur_line);
                                uint16_t boxed_i = box_val(pf.vt == ValType::Bool ? BVal::make_bool(pf.vreg) : BVal::make_i64(pf.vreg));
                                emit_inline_incref(boxed_i);
                                mp.st_i64(self_o, pf.byte_off, boxed_i, cur_line);
                                emit_inline_decref(old_i);
                            } else {
                                (void)call_rt(
                                    &v16_rt_slot_store_i64_fast, "v16_rt_slot_store_i64_fast",
                                    {self_o, mp.imm_i64(pf.byte_off, cur_line), pf.vreg}, true);
                            }
                        }
                    };
                    if (any_inline_pf_mut) {
                        emit_inline_pfield_commits(false);
                        uint16_t after_inl_exc = mp.new_label();
                        mp.jmp(after_inl_exc, cur_line);
                        mp.mark(inl_div0_lbl, cur_line);
                        (void)call_rt(&v16_rt_raise_div0, "v16_rt_raise_div0", {}, true);
                        mp.jmp(inl_exc_lbl, cur_line);
                        mp.mark(inl_ovf_lbl, cur_line);
                        (void)call_rt(&v16_rt_raise_overflow, "v16_rt_raise_overflow", {}, true);
                        mp.mark(inl_exc_lbl, cur_line);
                        uint16_t saved_e = call_rt(&v16_rt_exc_save, "v16_rt_exc_save", {}, true);
                        emit_inline_pfield_commits(true);
                        (void)call_rt(&v16_rt_exc_restore, "v16_rt_exc_restore", {saved_e}, true);
                        mp.jmp(lbl_callee_exc, cur_line);
                        mp.mark(after_inl_exc, cur_line);
                    } else {
                        uint16_t after_inl_exc = mp.new_label();
                        mp.jmp(after_inl_exc, cur_line);
                        mp.mark(inl_div0_lbl, cur_line);
                        mp.jmp(lbl_raise_div0, cur_line);
                        mp.mark(inl_ovf_lbl, cur_line);
                        mp.jmp(lbl_raise_overflow, cur_line);
                        mp.mark(inl_exc_lbl, cur_line);
                        mp.jmp(lbl_callee_exc, cur_line);
                        mp.mark(after_inl_exc, cur_line);
                    }
                }
                v_root_self = saved_root_self;
                promoted_self_map = std::move(saved_pmap);
                promoted_self_fields = std::move(saved_pfields);
                lbl_bail_type = saved_bail_type;
                lbl_bail_ovf = saved_bail_ovf;
                if (inl_ok) {
                    const bool callee_se = seen_side_effect;
                    forbid_new_bails = prev_forbid;
                    emitted_forbidden_bail = prev_emit;
                    retry_without_self_promote = prev_rsp;
                    seen_side_effect = prev_se || callee_se || any_inline_pf_mut;
                    if (guard_cls) keep_py_ref(reinterpret_cast<PyObject*>(guard_cls));
                    record_inlined_func(mfn);
                    unit.intrinsics.push_back({cur_line, "inline_py_func", PyUnicode_AsUTF8(mco->co_qualname) ? PyUnicode_AsUTF8(mco->co_qualname) : "meth"});
                    ++unit.fast_ops;

                    MethPicSite* mpic = alloc_meth_pic(mname, guard_cls, mfn, fn_val.meth_tp_ver);
                    const uint32_t mpic_cp = mp.add_const_u64(reinterpret_cast<uint64_t>(mpic), "meth_pic");
                    const int64_t n_tot = int64_t(1 + pos_args.size());
                    if (discard_result) {
                        mp.jmp(done_m, cur_line);
                        mp.mark(slow_m, cur_line);
                        seen_side_effect = true;
                        uint16_t mpic_v = mp.ld_cp(mpic_cp, cur_line);
                        uint16_t r = emit_pic_vcmethod_call(mpic_v, self_o, pos_args, n_tot, mp.imm_i64(0, cur_line), true);
                        mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                        emit_inline_decref(r);
                        mp.mark(done_m, cur_line);
                        return BVal::make_pad();
                    }
                    if (inl_ret.kind == BKind::Scalar && inl_ret.vt == ValType::Bool) {
                        uint16_t out_v = mp.new_vreg(false);
                        mp.emit({.op = MachOp::MovReg, .dst = out_v, .lhs = inl_ret.vreg, .py_line = cur_line});
                        mp.jmp(done_m, cur_line);
                        mp.mark(slow_m, cur_line);
                        seen_side_effect = true;
                        uint16_t mpic_v = mp.ld_cp(mpic_cp, cur_line);
                        uint16_t r = emit_pic_vcmethod_call(mpic_v, self_o, pos_args, n_tot, mp.imm_i64(0, cur_line), true);
                        mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                        mp.emit({.op = MachOp::MovReg, .dst = out_v, .lhs = to_truthy_i64(BVal::make_obj(keep_in_nursery(r))), .py_line = cur_line});
                        mp.mark(done_m, cur_line);
                        return BVal::make_bool(out_v);
                    }
                    uint16_t out_o = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = box_val(inl_ret), .py_line = cur_line});
                    mp.jmp(done_m, cur_line);
                    mp.mark(slow_m, cur_line);
                    seen_side_effect = true;
                    uint16_t mpic_v = mp.ld_cp(mpic_cp, cur_line);
                    uint16_t r = emit_pic_vcmethod_call(mpic_v, self_o, pos_args, n_tot, mp.imm_i64(0, cur_line), true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(r), .py_line = cur_line});
                    mp.mark(done_m, cur_line);
                    if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, out_o); return BVal::make_pad(); }
                    return BVal::make_obj(out_o, nullptr, nullptr, ValType::Unknown, nullptr, true);
                }
                forbid_new_bails = prev_forbid;
                emitted_forbidden_bail = prev_emit;
                retry_without_sroa = prev_rs;
                retry_without_self_promote = prev_rsp;
                restore_ckpt(ck);
            }
        skip_guarded_meth_inline:

            seen_side_effect = true;
            uint16_t self_o = box_val(self_val);
            int64_t tot = int64_t(1 + pos_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
            uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
            MethPicSite* mpic = alloc_meth_pic(mname, self_val.exact_tp, fn_val.meth_fn, fn_val.meth_tp_ver);
            uint16_t mpic_v = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(mpic), "meth_pic"), cur_line);
            ++unit.fast_ops;
            uint16_t r = emit_pic_vcmethod_call(mpic_v, self_o, pos_args, tot, kw_o, false);
            mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
            return finalize_call_obj(r, discard_result, dest_pyslot, nullptr);
        }

        PyObject* kc = fn_val.known_const;
        if (!kwnames && kc) {
            // 1. Direct `math.*` libm intrinsics (`SqrtF64`, `AbsF64`, `sin`, `cos`, `exp`, `log`, `pow`, `hypot`, `atan2`)
            int arity = 0;
            LibmId lid = identify_libm(kc, arity);
            const bool libm_args_ok = (lid != LibmId::None && int(full_args.size()) == arity) &&
                (can_bail() || (full_args[0].kind == BKind::Scalar && (arity == 1 || full_args[1].kind == BKind::Scalar)));
            if (libm_args_ok) {
                uint16_t a0 = to_f64(full_args[0]);
                if (lid == LibmId::Sqrt) {
                    uint16_t dom_err = mp.new_label();
                    mp.br_fcmp(CondCode::Lt, a0, mp.imm_f64(0.0, cur_line), dom_err, cur_line);
                    emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain), "v16_rt_raise_math_domain", dom_err);
                    uint16_t d = mp.new_vreg(true);
                    mp.emit({.op = MachOp::SqrtF64, .dst = d, .lhs = a0, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::SqrtF64, ValType::Float64);
                    return BVal::make_f64(d);
                }
                if (lid == LibmId::Fabs) {
                    uint16_t d = mp.new_vreg(true);
                    mp.emit({.op = MachOp::AbsF64, .dst = d, .lhs = a0, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::AbsF64, ValType::Float64);
                    return BVal::make_f64(d);
                }
                if (arity == 1) {
                    if (lid == LibmId::Log) {
                        uint16_t dom_err = mp.new_label();
                        mp.br_fcmp(CondCode::Le, a0, mp.imm_f64(0.0, cur_line), dom_err, cur_line);
                        emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain), "v16_rt_raise_math_domain", dom_err);
                    }
                    emit_ssa_rec(SsaOp::CallLibm1F64, ValType::Float64);
                    return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid), "libm1", {a0}, cur_line));
                }
                uint16_t a1 = to_f64(full_args[1]);
                if (lid == LibmId::Pow) {
                    uint16_t dom_err = mp.new_label(), z_ok = mp.new_label();
                    mp.br_fcmp(CondCode::Lt, a0, mp.imm_f64(0.0, cur_line), dom_err, cur_line);
                    mp.br_fcmp(CondCode::Ne, a0, mp.imm_f64(0.0, cur_line), z_ok, cur_line);
                    mp.br_fcmp(CondCode::Lt, a1, mp.imm_f64(0.0, cur_line), dom_err, cur_line);
                    mp.mark(z_ok, cur_line);
                    emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain), "v16_rt_raise_math_domain", dom_err);
                }
                emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
                return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid), "libm2", {a0, a1}, cur_line));
            }

            // 2. Builtin scalar & container fast paths (`len`, `abs`, `float`, `int`, `bool`, `min`, `max`, `ord`)
            if (kc == reinterpret_cast<PyObject*>(&PyFloat_Type) && full_args.size() == 1 && full_args[0].kind == BKind::Scalar)
                return BVal::make_f64(to_f64(full_args[0]));
            if (kc == reinterpret_cast<PyObject*>(&PyLong_Type) && full_args.size() == 1 && full_args[0].kind == BKind::Scalar) {
                if (full_args[0].vt == ValType::Float64) {
                    emit_ssa_rec(SsaOp::FloatToInt, ValType::PyObj);
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&v16_rt_f64_to_int),
                                             "v16_rt_f64_to_int", {full_args[0].vreg}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    return BVal::make_obj(keep_in_nursery(r), nullptr, &PyLong_Type);
                }
                return BVal::make_i64(full_args[0].vreg);
            }
            if (kc == reinterpret_cast<PyObject*>(&PyBool_Type) && full_args.size() == 1)
                return BVal::make_bool(to_truthy_i64(full_args[0]));

            if (PyCFunction_CheckExact(kc)) {
                auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
                const char* nm = cf->m_ml->ml_name;
                if (full_args.size() == 1 && !std::strcmp(nm, "abs") && full_args[0].kind == BKind::Scalar) {
                    if (full_args[0].vt == ValType::Float64) {
                        uint16_t d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::AbsF64, .dst = d, .lhs = full_args[0].vreg, .py_line = cur_line});
                        emit_ssa_rec(SsaOp::AbsF64, ValType::Float64);
                        return BVal::make_f64(d);
                    }
                    if (can_bail()) {
                        uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false), lt = mp.new_vreg(false), d = mp.new_vreg(false);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line), .rhs = x, .target_label = lbl_bail_ovf, .py_line = cur_line});
                        mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = lt, .lhs = x, .rhs = mp.imm_i64(0, cur_line), .py_line = cur_line});
                        mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = neg, .rhs = x, .fn_vreg = lt, .py_line = cur_line});
                        return BVal::make_i64(d);
                    }
                    uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false), lt = mp.new_vreg(false), d = mp.new_vreg(false);
                    uint16_t ovf_a = mp.new_label(), done_a = mp.new_label(), out_o = mp.new_vreg(false);
                    mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line), .rhs = x, .target_label = ovf_a, .py_line = cur_line});
                    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = lt, .lhs = x, .rhs = mp.imm_i64(0, cur_line), .py_line = cur_line});
                    mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = neg, .rhs = x, .fn_vreg = lt, .py_line = cur_line});
                    mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = box_val(BVal::make_i64(d)), .py_line = cur_line});
                    mp.jmp(done_a, cur_line);
                    mp.mark(ovf_a, cur_line);
                    uint16_t r = call_rt_nz(
                        &PyNumber_Absolute, "PyNumber_Absolute", {box_val(full_args[0])}, true);
                    mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(r), .py_line = cur_line});
                    mp.mark(done_a, cur_line);
                    return BVal::make_obj(out_o, nullptr, &PyLong_Type);
                }
                if (full_args.size() == 1 && !std::strcmp(nm, "len")) {
                    if (full_args[0].kind == BKind::VirtTuple)
                        return BVal::make_i64(mp.imm_i64(full_args[0].agg_n, cur_line), true, full_args[0].agg_n);
                    if (full_args[0].kind == BKind::PyObj &&
                        (full_args[0].exact_tp == &PyList_Type || full_args[0].exact_tp == &PyTuple_Type ||
                         full_args[0].exact_tp == &PyBytes_Type || full_args[0].exact_tp == &PyByteArray_Type ||
                         (rt::get_array_type() && full_args[0].exact_tp == rt::get_array_type()))) {
                        if (full_args[0].proven_list_f64) {
                            ++unit.fast_ops;
                            return BVal::make_i64(mp.ld_i64(full_args[0].vreg, abi::PYVAR_SIZE_OFF, cur_line),
                                                  false, 0, I64Bound::Fits61);
                        }
                        uint16_t slow_ln = mp.new_label(), done_ln = mp.new_label(), out_ln = mp.new_vreg(false);
                        mp.br_cmp(CondCode::Ne, mp.ld_i64(full_args[0].vreg, abi::PYOBJECT_TYPE_OFF, cur_line),
                                  mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(full_args[0].exact_tp), full_args[0].exact_tp->tp_name), cur_line),
                                  slow_ln, cur_line);
                        mp.emit({.op = MachOp::MovReg, .dst = out_ln, .lhs = mp.ld_i64(full_args[0].vreg, abi::PYVAR_SIZE_OFF, cur_line), .py_line = cur_line});
                        mp.jmp(done_ln, cur_line);
                        mp.mark(slow_ln, cur_line);
                        if (!no_observable_mutations) seen_side_effect = true;
                        uint16_t l_c = call_rt_nonneg(
                            &PyObject_Length, "PyObject_Length", {full_args[0].vreg}, true);
                        mp.emit({.op = MachOp::MovReg, .dst = out_ln, .lhs = l_c, .py_line = cur_line});
                        mp.mark(done_ln, cur_line);
                        // Custom `__len__` on `slow_ln` can return up to PY_SSIZE_T_MAX -> keep `I64Bound::Unknown`.
                        return BVal::make_i64(out_ln, false, 0, I64Bound::Unknown);
                    }
                }
                if (full_args.size() == 2 && !std::strcmp(nm, "isinstance")) {
                    if (full_args[0].kind == BKind::VirtStruct && full_args[0].exact_tp &&
                        full_args[1].known_const && PyType_Check(full_args[1].known_const)) {
                        int is_sub = PyType_IsSubtype(full_args[0].exact_tp, reinterpret_cast<PyTypeObject*>(full_args[1].known_const));
                        ++unit.fast_ops;
                        return BVal::make_bool(mp.imm_i64(is_sub ? 1 : 0, cur_line), true, is_sub ? 1 : 0);
                    }
                    uint16_t io = box_val(full_args[0]), co_v = box_val(full_args[1]);
                    uint16_t r = call_rt_nonneg(
                        &v16_rt_isinstance, "v16_rt_isinstance", {io, co_v});
                    ++unit.fast_ops;
                    return BVal::make_bool(r);
                }
                if (full_args.size() == 2 && (!std::strcmp(nm, "min") || !std::strcmp(nm, "max")) &&
                    full_args[0].kind == BKind::Scalar && full_args[1].kind == BKind::Scalar) {
                    const bool is_min = !std::strcmp(nm, "min");
                    CondCode cc = is_min ? CondCode::Lt : CondCode::Gt;
                    if (full_args[0].vt == ValType::Float64 && full_args[1].vt == ValType::Float64) {
                        // Exact CPython semantics: `b if b < a else a` (min) / `b if b > a else a` (max).
                        // Preserves NaN stickiness (`min(1.0, nan) == 1.0`, `min(nan, 1.0) == nan`) & `±0.0` sign!
                        uint16_t a = full_args[0].vreg, b = full_args[1].vreg, c = mp.new_vreg(false), d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::CmpF64, .cond = cc, .dst = c, .lhs = b, .rhs = a, .py_line = cur_line});
                        mp.emit({.op = MachOp::SelectF64, .dst = d, .lhs = b, .rhs = a, .fn_vreg = c, .py_line = cur_line});
                        return BVal::make_f64(d);
                    }
                    if (full_args[0].vt == ValType::Int64 && full_args[1].vt == ValType::Int64) {
                        uint16_t a = full_args[0].vreg, b = full_args[1].vreg, c = mp.new_vreg(false), d = mp.new_vreg(false);
                        mp.emit({.op = MachOp::CmpI64, .cond = cc, .dst = c, .lhs = b, .rhs = a, .py_line = cur_line});
                        mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = b, .rhs = a, .fn_vreg = c, .py_line = cur_line});
                        return BVal::make_i64(d);
                    }
                }
            }

            // 3. Escape-Sunk Heap Class Constructor (`Cls(...)` + inlined `Cls.__init__`!)
            if (allow_sroa && PyType_Check(kc) && !discard_result && dest_pyslot < 0) {
                auto* tp = reinterpret_cast<PyTypeObject*>(kc);
                SroaClassSchema sch = inspect_sroa_class(tp);
                if (sch.ok && tp->tp_dict && PyDict_Check(tp->tp_dict)) {
                    PyObject* init_fn_o = _PyType_Lookup(tp, PyUnicode_InternFromString("__init__"));
                    if (init_fn_o && PyFunction_Check(init_fn_o)) {
                        auto* ifn = reinterpret_cast<PyFunctionObject*>(init_fn_o);
                        auto* ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
                        if (can_inline_callee(ifn, ico, depth + 1)) {
                            Checkpoint ck = save_ckpt();
                            bool prev_retry_sroa = retry_without_sroa;
                            const int sid = int(sroa_objs.size());
                            if (sroa_objs.push_back(VirtualObjState{tp, sch, {}, {}, false})) {
                                BVal vself; vself.kind = BKind::VirtStruct; vself.sroa_id = sid; vself.exact_tp = tp;
                                ArenaVec<BVal> iargs(arena);
                                bool iargs_ok = iargs.reserve(full_args.size() + 1) && iargs.push_back(vself);
                                for (size_t fi = 0; iargs_ok && fi < full_args.size(); ++fi) iargs_ok = iargs.push_back(full_args[fi]);
                                BVal dummy_ret;
                                if (iargs_ok && resolve_inline_args(ifn, ico, iargs) &&
                                    compile_frame(ifn, ico, iargs.span(), {}, mut_attrs, depth + 1, dummy_ret) && !arena.oom()) {
                                    bool all_init = !sroa_objs[size_t(sid)].escaped;
                                    for (int i = 0; i < sroa_objs[size_t(sid)].schema.num_fields; ++i)
                                        all_init &= sroa_objs[size_t(sid)].init[size_t(i)];
                                    if (all_init) {
                                        keep_py_ref(reinterpret_cast<PyObject*>(tp));
                                        record_inlined_func(ifn);
                                        unit.intrinsics.push_back({cur_line, "sroa_virt_struct", tp->tp_name});
                                        return vself;
                                    }
                                }
                            }
                            retry_without_sroa = prev_retry_sroa;
                            restore_ckpt(ck);
                        }
                    }
                }
            }

            // 3b. Fast Escaping Heap Instance Allocation + Inlined `__init__` (`FastAllocAndInit`)
            if (PyType_Check(kc)) {
                auto* tp = reinterpret_cast<PyTypeObject*>(kc);
                if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && tp->tp_itemsize == 0 &&
                    tp->tp_new == PyBaseObject_Type.tp_new && tp->tp_finalize == nullptr) {
                    PyObject* init_fn_o = _PyType_Lookup(tp, PyUnicode_InternFromString("__init__"));
                    if (init_fn_o && PyFunction_Check(init_fn_o)) {
                        auto* ifn = reinterpret_cast<PyFunctionObject*>(init_fn_o);
                        auto* ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
                        if (can_inline_callee(ifn, ico, depth + 1)) {
                            Checkpoint ck = save_ckpt();
                            bool prev_rs = retry_without_sroa;
                            uint16_t tp_v = const_pyobj(reinterpret_cast<PyObject*>(tp), tp->tp_name);
                            uint16_t raw_inst = call_rt_nz(
                                &v16_rt_alloc_heap_obj, "v16_rt_alloc_heap_obj", {tp_v});
                            uint16_t held_inst = keep_in_nursery(raw_inst);
                            BVal inst_bv = BVal::make_obj(held_inst, nullptr, tp, ValType::Unknown, nullptr, false);
                            ArenaVec<BVal> iargs(arena);
                            bool iargs_ok = iargs.reserve(full_args.size() + 1) && iargs.push_back(inst_bv);
                            for (size_t fi = 0; iargs_ok && fi < full_args.size(); ++fi) iargs_ok = iargs.push_back(full_args[fi]);
                            BVal dummy_ret;
                            if (iargs_ok && resolve_inline_args(ifn, ico, iargs) &&
                                compile_frame(ifn, ico, iargs.span(), {}, mut_attrs, depth + 1, dummy_ret) &&
                                !retry_without_sroa && !arena.oom()) {
                                seen_side_effect = true;
                                record_inlined_func(ifn);
                                unit.intrinsics.push_back({cur_line, "fast_alloc_init", tp->tp_name});
                                ++unit.fast_ops;
                                if (discard_result) return BVal::make_pad();
                                if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, held_inst); return BVal::make_pad(); }
                                return inst_bv;
                            }
                            retry_without_sroa = prev_rs;
                            restore_ckpt(ck);
                        }
                    }
                }
            }

            // 4. Speculative Pure-Python Function / Bound-Method Inlining (up to depth 4, cross-module supported!)
            if (PyFunction_Check(kc)) {
                auto* cfn = reinterpret_cast<PyFunctionObject*>(kc);
                auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
                if (can_inline_callee(cfn, cco, depth + 1)) {
                    Checkpoint ck = save_ckpt();
                    ArenaVec<BVal> iargs(arena);
                    bool iargs_ok = iargs.reserve(full_args.size());
                    for (size_t fi = 0; iargs_ok && fi < full_args.size(); ++fi) iargs_ok = iargs.push_back(full_args[fi]);
                    BVal inl_ret;
                    if (iargs_ok && resolve_inline_args(cfn, cco, iargs) &&
                        compile_frame(cfn, cco, iargs.span(), {}, mut_attrs, depth + 1, inl_ret) &&
                        !retry_without_sroa && !arena.oom()) {
                        record_inlined_func(cfn);
                        unit.intrinsics.push_back({cur_line, "inline_py_func", PyUnicode_AsUTF8(cco->co_qualname) ? PyUnicode_AsUTF8(cco->co_qualname) : "fn"});
                        ++unit.fast_ops;
                        if (discard_result) return BVal::make_pad();
                        if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, box_val(inl_ret)); return BVal::make_pad(); }
                        return inl_ret;
                    }
                    restore_ckpt(ck);
                    if (retry_without_sroa) return BVal::make_null();
                }
            }

            // 5. Zero-Overhead C-Extension / Precompiled Wheel Fast Dispatch (`METH_NOARGS`, `METH_O`, `METH_FASTCALL`, `PyVectorcall_Function`)
            if (PyCFunction_CheckExact(kc) && !has_self) {
                auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
                const int flags = cf->m_ml->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
                if (flags == METH_NOARGS && full_args.empty()) {
                    seen_side_effect = true;
                    keep_py_ref(kc);
                    uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self") : mp.imm_i64(0, cur_line);
                    uint16_t r = call_rt_nz(
                        cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, mp.imm_i64(0, cur_line)});
                    emit_ssa_rec(SsaOp::CallCFunctionNoArgs, ValType::PyObj);
                    ++unit.fast_ops;
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_noargs", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
                if (flags == METH_O && full_args.size() == 1) {
                    seen_side_effect = true;
                    keep_py_ref(kc);
                    uint16_t a0 = box_val(full_args[0]);
                    uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self") : mp.imm_i64(0, cur_line);
                    uint16_t r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, a0});
                    emit_ssa_rec(SsaOp::CallCFunctionO, ValType::PyObj);
                    ++unit.fast_ops;
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_o", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
                if ((flags == METH_FASTCALL || flags == (METH_FASTCALL | METH_KEYWORDS)) && full_args.size() <= 16) {
                    seen_side_effect = true;
                    keep_py_ref(kc);
                    uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self") : mp.imm_i64(0, cur_line);
                    uint16_t stg = stage_vc_args(full_args.span());
                    uint16_t n_v = mp.imm_i64(int64_t(full_args.size()), cur_line);
                    uint16_t r = (flags == METH_FASTCALL)
                        ? call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, stg, n_v})
                        : call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                     {ms, stg, n_v, mp.imm_i64(0, cur_line)});
                    emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
                    ++unit.fast_ops;
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_fastcall", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
            }

            vectorcallfunc vcf = PyVectorcall_Function(kc);
            if (vcf && !PyFunction_Check(kc) && full_args.size() <= 16) {
                if (!(no_observable_mutations && kc == reinterpret_cast<PyObject*>(&PyRange_Type))) seen_side_effect = true;
                uint16_t fn_o = const_pyobj(kc, "wheel_vc_callable");
                uint16_t stg = stage_vc_args(full_args.span());
                uint16_t r = call_rt_nz(vcf, "wheel_vectorcall",
                    {fn_o, stg, mp.imm_i64(int64_t(full_args.size()), cur_line), mp.imm_i64(0, 
                     cur_line)});
                emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
                ++unit.fast_ops;
                unit.intrinsics.push_back({cur_line, "c_wheel_vectorcall", Py_TYPE(kc)->tp_name});
                PyTypeObject* rtp = nullptr;
                ValType revt = ValType::Unknown;
                if (kc == reinterpret_cast<PyObject*>(&PyRange_Type)) rtp = &PyRange_Type;
                else if (kc == reinterpret_cast<PyObject*>(&PyList_Type)) {
                    rtp = &PyList_Type;
                    if (full_args.size() == 1 && full_args[0].exact_tp == &PyRange_Type) revt = ValType::Int64;
                } else if (PyType_Check(kc) && (reinterpret_cast<PyTypeObject*>(kc)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    rtp = reinterpret_cast<PyTypeObject*>(kc);
                }
                BVal res_v = finalize_call_obj(r, discard_result, dest_pyslot, rtp);
                res_v.elem_vt = revt;
                return res_v;
            }
        }

        // 6. Universal Vectorcall Fallback (supports up to 8 args + keyword names!)
        if (full_args.size() <= 16) {
            seen_side_effect = true;
            uint16_t fn_o = box_val(fn_val);
            uint16_t stg = stage_vc_args(full_args.span());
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

    struct Checkpoint {
        size_t insts_n, cp_n, ssa_n, dump_n, intr_n, miss_n, refs_n, sroa_n, apic_n, mpic_n, wd_n, wdk_n, wf_n;
        uint16_t nv, nl;
        int nps;
        bool se;
    };
    Checkpoint save_ckpt() const {
        const auto* ins = unit.inspect_data.get();
        return {mp.insts.size(), mp.const_pool.size(), ins ? ins->ssa_insts.size() : 0u, ins ? ins->ssa_dump.size() : 0u,
                unit.intrinsics.size(), ins ? ins->missed_opts.size() : 0u, unit.owned_py_refs.size(), sroa_objs.size(),
                unit.attr_pics.size(), unit.meth_pics.size(), unit.watched_dicts.size(), unit.watched_dict_keys.size(), unit.watched_funcs.size(),
                mp.num_vregs, mp.num_labels, num_pyslots, seen_side_effect};
    }
    void restore_ckpt(const Checkpoint& c) {
        (void)mp.insts.resize(c.insts_n);
        (void)mp.const_pool.resize(c.cp_n);
        mp.num_vregs = c.nv;
        (void)mp.vreg_is_float.resize(c.nv);
        mp.num_labels = c.nl;
        num_pyslots = c.nps;
        mp.truncate_slot_array(pyslot_arr, uint32_t(c.nps));
        seen_side_effect = c.se;
        (void)sroa_objs.resize(c.sroa_n); // shrink-only: never allocates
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
        while (unit.owned_py_refs.size() > c.refs_n) { Py_XDECREF(unit.owned_py_refs.back()); unit.owned_py_refs.pop_back(); }
    }

    void store_to_home(const LocalHome& h, const BVal& v) {
        if (h.kind == HomeKind::BorrowedObj) {
            uint16_t pv = box_val(v);
            if (pv != h.vreg) mp.emit({.op = MachOp::MovReg, .dst = h.vreg, .lhs = pv, .py_line = cur_line});
            return;
        }
        if (h.kind == HomeKind::Int64) {
            mp.emit({.op = MachOp::MovReg, .dst = h.vreg, .lhs = to_i64(v), .py_line = cur_line});
        }
        else if (h.kind == HomeKind::Float64) mp.emit({.op = MachOp::MovF64, .dst = h.vreg, .lhs = to_f64(v), .py_line = cur_line});
        else if (h.kind == HomeKind::Bool) mp.emit({.op = MachOp::MovReg, .dst = h.vreg, .lhs = to_truthy_i64(v), .py_line = cur_line});
        else if (h.kind == HomeKind::PySlot) store_pyslot(h.pyslot, box_val(v));
    }

    BVal load_from_home(const LocalHome& h) {
        if (h.kind == HomeKind::Int64) return BVal::make_i64(h.vreg, false, 0, h.i64_bound);
        if (h.kind == HomeKind::Float64) return BVal::make_f64(h.vreg);
        if (h.kind == HomeKind::Bool) return BVal::make_bool(h.vreg);
        if (h.kind == HomeKind::BorrowedObj) {
            BVal b = BVal::make_obj(h.vreg, h.known_const, h.exact_tp, h.elem_vt, h.sample_inst, true);
            b.proven_list_f64 = h.proven_list_f64;
            return b;
        }
        BVal b = BVal::make_obj(load_pyslot(h.pyslot), nullptr, h.exact_tp, h.elem_vt, h.sample_inst, true);
        b.proven_list_f64 = h.proven_list_f64;
        return b;
    }

    struct JoinStackSlot {
        bool passthrough = false;
        BVal tmpl;
        LocalHome home;
    };
};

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

    ArenaVec<LocalHome> homes(arena);
    if (!homes.resize(static_cast<size_t>(nlocals))) return false;
    if (depth == 0) {
        for (size_t i = 0; i < root_homes.size() && i < size_t(nlocals); ++i) homes[i] = root_homes[i];
        ArenaHashMap<std::string_view, ValType> attr_sc_map(arena);
        promoted_self_map.for_each([&](const std::string_view& k, const size_t& idx) {
            (void)attr_sc_map.insert(k, promoted_self_fields[idx].vt);
        });
        hoisted_self_attrs.for_each([&](const std::string_view& k, const BVal& v) {
            if (v.kind == BKind::Scalar) (void)attr_sc_map.insert(k, v.vt);
        });
        const ArenaVec<LocalHome> inferred_h = infer_all_local_homes(
            arena, fn, co, root_homes, &attr_sc_map, &hoisted_self_attrs);
        if (arena.oom() || inferred_h.size() < size_t(nlocals)) return false;
        for (int k = int(root_homes.size()); k < nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            LocalHome lh = inferred_h[size_t(k)];
            if (force_box_joins) { lh = LocalHome{}; lh.kind = HomeKind::PySlot; }
            homes[size_t(k)] = lh;
            if (lh.kind == HomeKind::Int64 || lh.kind == HomeKind::Bool ||
                lh.kind == HomeKind::BorrowedObj) {
                homes[size_t(k)].vreg = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovImm64, .dst = homes[size_t(k)].vreg, .imm64 = 0, .py_line = cur_line});
            } else if (lh.kind == HomeKind::Float64) {
                homes[size_t(k)].vreg = mp.new_vreg(true);
                mp.emit({.op = MachOp::MovF64, .dst = homes[size_t(k)].vreg, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            } else if (lh.kind == HomeKind::PySlot) {
                homes[size_t(k)].pyslot = alloc_pyslot();
            }
        }
    } else {
        ArenaVec<LocalHome> inf_cached(arena);
        bool inf_computed = false;
        for (int k = 0; k < nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            if (k < int(init_args.size()) && init_args[size_t(k)].kind == BKind::VirtStruct) continue;
            if (k < int(init_args.size()) && !((cfg.all_defs >> k) & 1ULL)) {
                const BVal& ia = init_args[size_t(k)];
                if (ia.kind == BKind::Scalar) {
                    homes[size_t(k)].kind = (ia.vt == ValType::Float64) ? HomeKind::Float64 : (ia.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                    homes[size_t(k)].vreg = mp.new_vreg(ia.vt == ValType::Float64);
                    homes[size_t(k)].i64_bound = ia.i64_bound;
                    continue;
                }
                if (ia.kind == BKind::PyObj) {
                    homes[size_t(k)].kind = HomeKind::BorrowedObj;
                    homes[size_t(k)].vreg = ia.vreg;
                    homes[size_t(k)].known_const = ia.known_const;
                    homes[size_t(k)].exact_tp = ia.exact_tp;
                    homes[size_t(k)].sample_inst = ia.sample_inst;
                    homes[size_t(k)].elem_vt = ia.elem_vt;
                    continue;
                }
            }
            // Infer register home for inlined callee locals (e.g. `bounced = False; if ...: bounced = True`)
            LocalHome lh{};
            if (!force_box_joins) {
                if (!inf_computed) {
                    ArenaVec<LocalHome> arg_h(arena);
                    if (!arg_h.resize(init_args.size())) return false;
                    for (size_t j = 0; j < init_args.size(); ++j) {
                        const auto& ia = init_args[j];
                        if (ia.kind == BKind::Scalar) arg_h[j].kind = (ia.vt == ValType::Float64) ? HomeKind::Float64 : (ia.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                        else if (ia.kind == BKind::PyObj) { arg_h[j].kind = HomeKind::BorrowedObj; arg_h[j].exact_tp = ia.exact_tp; arg_h[j].elem_vt = ia.elem_vt; arg_h[j].proven_list_f64 = ia.proven_list_f64; }
                    }
                    ArenaHashMap<std::string_view, ValType> attr_sc_map(arena);
                    promoted_self_map.for_each([&](const std::string_view& key, const size_t& idx) {
                        (void)attr_sc_map.insert(key, promoted_self_fields[idx].vt);
                    });
                    inf_cached = infer_all_local_homes(
                        arena, fn, co, arg_h.span(), &attr_sc_map, nullptr);
                    inf_computed = true;
                    if (arena.oom()) return false;
                }
                if (size_t(k) < inf_cached.size()) lh = inf_cached[size_t(k)];
            }
            if (lh.kind == HomeKind::Int64 || lh.kind == HomeKind::Bool || lh.kind == HomeKind::BorrowedObj) {
                homes[size_t(k)] = lh;
                homes[size_t(k)].vreg = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovImm64, .dst = homes[size_t(k)].vreg, .imm64 = 0, .py_line = cur_line});
            } else if (lh.kind == HomeKind::Float64) {
                homes[size_t(k)] = lh;
                homes[size_t(k)].vreg = mp.new_vreg(true);
                mp.emit({.op = MachOp::MovF64, .dst = homes[size_t(k)].vreg, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            } else {
                homes[size_t(k)].kind = HomeKind::PySlot;
                homes[size_t(k)].pyslot = alloc_pyslot();
            }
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
            if (((lmask >> k) & 1ULL) && local_valid[size_t(k)] && homes[size_t(k)].kind != HomeKind::None) {
                if (homes[size_t(k)].kind == HomeKind::PySlot && pyslot_synced[size_t(k)]) continue;
                store_to_home(homes[size_t(k)], cur_locals[size_t(k)]);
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
                    slot.home.kind = (sv.vt == ValType::Float64) ? HomeKind::Float64 : (sv.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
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
            if (js.home.kind != HomeKind::PySlot && stk[d].kind != BKind::Scalar) {
                retry_with_boxed_joins = true;
                return false;
            }
            if ((js.home.kind == HomeKind::Int64 && stk[d].kind == BKind::Scalar && stk[d].vt == ValType::Float64) ||
                (js.home.kind == HomeKind::Float64 && stk[d].kind == BKind::Scalar && stk[d].vt != ValType::Float64)) {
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
                PyObject* anm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                if (obj.known_const && PyModule_Check(obj.known_const)) {
                    PyObject* md = PyModule_GetDict(obj.known_const);
                    if (md && PyDict_CheckExact(md)) {
                        PyObject* mv = nullptr;
                        if (WatcherGraph::instance().watched_dict_lookup(md, anm, mv) && mv) {
                            unit.watched_dict_keys.push_back({md, anm, mv});
                            const BVal cv = load_const_val(mv);
                            Py_DECREF(mv);
                            if (!stk.push_back(cv)) return false;
                            if ((a & 1) && !stk.push_back(BVal::make_null())) return false;
                            break;
                        }
                        Py_XDECREF(mv);
                    }
                }
                if (a & 1) {
                    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
                        const auto& st = sroa_objs[size_t(obj.sroa_id)];
                        if (st.cls->tp_getattro == PyObject_GenericGetAttr && st.schema.index_of(anm) < 0) {
                            PyObject* mfn = _PyType_Lookup(st.cls, anm);
                            if (mfn && PyFunction_Check(mfn)) {
                                if (!stk.push_back(BVal::make_obj(const_pyobj(mfn, "sroa_meth"), mfn)) || !stk.push_back(obj)) return false;
                                break;
                            }
                        }
                    }
                    rt::IcMethHint mh = (obj.kind == BKind::PyObj) ? rt::read_ic_method(raw_op, ins.cache_ptr) : rt::IcMethHint{};
                    if (obj.kind == BKind::PyObj && obj.exact_tp && (obj.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
                        obj.exact_tp->tp_getattro == PyObject_GenericGetAttr) {
                        PyObject* mfn = _PyType_Lookup(obj.exact_tp, anm);
                        if (mfn && PyFunction_Check(mfn) &&
                            can_inline_callee(reinterpret_cast<PyFunctionObject*>(mfn),
                                              reinterpret_cast<PyCodeObject*>(reinterpret_cast<PyFunctionObject*>(mfn)->func_code), depth + 1)) {
                            const bool no_instance_dict =
                                !(obj.exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && obj.exact_tp->tp_dictoffset == 0;
                            if (no_instance_dict && (can_bail() || is_root_self(obj))) {
                                keep_py_ref(reinterpret_cast<PyObject*>(obj.exact_tp));
                                if (can_bail()) {
                                    emit_guard_type(obj.vreg, obj.exact_tp, lbl_bail_type);
                                }
                                if (!stk.push_back(BVal::make_obj(const_pyobj(mfn, "heap_meth"), mfn)) || !stk.push_back(obj)) return false;
                                break;
                            }
                            // Dict-bearing heap type: route through MethodTarget so eval_call guards instance __dict__/inline-values shadowing!
                            if (PyUnstable_Type_AssignVersionTag(obj.exact_tp) != 0 && obj.exact_tp->tp_version_tag != 0) {
                                BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
                                mt.meth_fn = reinterpret_cast<PyFunctionObject*>(mfn);
                                mt.meth_tp_ver = obj.exact_tp->tp_version_tag;
                                if (!stk.push_back(mt) || !stk.push_back(obj)) return false;
                                break;
                            }
                        }
                    }
                    BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
                    if (mh.valid) { mt.meth_fn = mh.fn; mt.meth_tp_ver = mh.tp_ver; }
                    if (!stk.push_back(mt) || !stk.push_back(obj)) return false;
                } else {
                    if (!stk.push_back(eval_load_attr(obj, anm, raw_op, ins.cache_ptr))) return false;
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
                if (cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type &&
                    start.known_const == Py_None && stop.known_const == Py_None) {
                    uint16_t r = call_rt_nz(
                        &v16_rt_list_slice_full, "v16_rt_list_slice_full", {cont.vreg});
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, &PyList_Type, cont.elem_vt))) return false;
                    break;
                }
                uint16_t r = call_rt_nz(&v16_rt_binary_slice, "v16_rt_binary_slice",
                    {box_val(cont), box_val(start), box_val(stop)});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, cont.exact_tp == &PyList_Type ? &PyList_Type : nullptr,
                                                  cont.exact_tp == &PyList_Type ? cont.elem_vt : ValType::Unknown))) return false;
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
            case BUILD_SET: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                std::array<uint16_t, 8> items{};
                for (int i = a - 1; i >= 0; --i) items[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a; ++i) mp.st_i64(stg, i * 8, items[size_t(i)], cur_line);
                uint16_t st = call_rt_nz(
                    &v16_rt_build_set, "v16_rt_build_set", {stg, mp.imm_i64(a, cur_line)});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(st), nullptr, &PySet_Type))) return false;
                break;
            }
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
                if (!no_observable_mutations) seen_side_effect = true;
                if (has_proven_all_f64_lists) {
                    const bool safe_f64_store =
                        (cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type &&
                         sub.kind == BKind::Scalar && (sub.vt == ValType::Int64 || sub.vt == ValType::Bool) &&
                         val.kind == BKind::Scalar && val.vt == ValType::Float64);
                    if (!safe_f64_store) {
                        retry_without_proven_list_f64 = true;
                        return false;
                    }
                }
                if (cont.kind == BKind::PyObj && sub.kind == BKind::Scalar && sub.vt == ValType::Int64 &&
                    val.kind == BKind::Scalar && rt::get_array_type() && rt::get_array_double_descr() &&
                    cont.exact_tp == rt::get_array_type() && cont.elem_vt == ValType::Float64) {
                    uint16_t slow_a = mp.new_label(), done_a = mp.new_label();
                    uint16_t fv = to_f64(val);
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(cont.vreg, abi::PYOBJECT_TYPE_OFF, cur_line),
                              mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(rt::get_array_type()), "array_type"), cur_line), slow_a, cur_line);
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(cont.vreg, abi::PYARRAY_DESCR_OFF, cur_line),
                              mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(rt::get_array_double_descr()), "array_d_descr"), cur_line), slow_a, cur_line);
                    uint16_t idx = emit_checked_seq_index(cont.vreg, sub.vreg, slow_a);
                    uint16_t base = mp.ld_i64(cont.vreg, abi::PYARRAY_ITEM_OFF, cur_line);
                    uint16_t ptr = mp.bin_i64(MachOp::AddI64, base, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line);
                    mp.emit({.op = MachOp::StoreF64, .lhs = ptr, .rhs = fv, .imm32 = 0, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown);
                    mp.jmp(done_a, cur_line);
                    mp.mark(slow_a, cur_line);
                    (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                        {cont.vreg, box_val(sub), box_val(BVal::make_f64(fv))}, true);
                    mp.mark(done_a, cur_line);
                    break;
                }
                if (cont.kind == BKind::PyObj && cont.exact_tp && (cont.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    PyObject* si = _PyType_Lookup(cont.exact_tp, PyUnicode_InternFromString("__setitem__"));
                    if (si && PyFunction_Check(si)) {
                        auto* sfn = reinterpret_cast<PyFunctionObject*>(si);
                        auto* sco = reinterpret_cast<PyCodeObject*>(sfn->func_code);
                        if (can_inline_callee(sfn, sco, depth + 1)) {
                            Checkpoint ck = save_ckpt();
                            ArenaVec<BVal> iargs(arena);
                            BVal dummy_ret;
                            if (iargs.push_back(cont) && iargs.push_back(sub) && iargs.push_back(val) &&
                                resolve_inline_args(sfn, sco, iargs) &&
                                compile_frame(sfn, sco, iargs.span(), {}, mut_attrs, depth + 1, dummy_ret) &&
                                !retry_without_sroa && !arena.oom()) {
                                keep_py_ref(reinterpret_cast<PyObject*>(cont.exact_tp));
                                record_inlined_func(sfn);
                                unit.intrinsics.push_back({cur_line, "inline_py_func", "__setitem__"});
                                break;
                            }
                            restore_ckpt(ck);
                        }
                    }
                }
                if (cont.kind == BKind::PyObj && (cont.exact_tp == &PyList_Type || raw_op == STORE_SUBSCR_LIST_INT) &&
                    sub.kind == BKind::Scalar && (sub.vt == ValType::Int64 || sub.vt == ValType::Bool)) {
                    if (val.kind == BKind::Scalar && val.vt == ValType::Float64) {
                        uint16_t slow_s = mp.new_label(), fallback_s = mp.new_label(), s_done = mp.new_label();
                        emit_guard_type(cont.vreg, &PyList_Type, fallback_s, "PyList_Type");
                        uint16_t idx = emit_checked_seq_index(cont.vreg, sub.vreg, fallback_s);
                        uint16_t items = mp.ld_i64(cont.vreg, abi::PYLIST_ITEM_OFF, cur_line);
                        uint16_t cur_it = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);
                        emit_guard_type(cur_it, &PyFloat_Type, slow_s, "PyFloat_Type");
                        emit_branch_if_refcnt_not_one(cur_it, slow_s);
                        mp.st_f64(cur_it, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
                        emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown);
                        ++unit.fast_ops;
                        mp.jmp(s_done, cur_line);

                        mp.mark(slow_s, cur_line);
                        uint16_t fb = mp.new_vreg(false);
                        mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = val.vreg, .py_line = cur_line});
                        (void)call_rt_nz(&v16_rt_list_store_f64_slow, "v16_rt_list_store_f64_slow",
                            {cont.vreg, idx, fb}, true);
                        mp.jmp(s_done, cur_line);

                        mp.mark(fallback_s, cur_line);
                        (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                            {cont.vreg, box_val(sub), box_val(val)}, true);
                        mp.mark(s_done, cur_line);
                        break;
                    }
                    uint16_t fallback_o = mp.new_label(), o_done = mp.new_label();
                    emit_guard_type(cont.vreg, &PyList_Type, fallback_o, "PyList_Type");
                    uint16_t idx = emit_checked_seq_index(cont.vreg, sub.vreg, fallback_o);
                    uint16_t items = mp.ld_i64(cont.vreg, abi::PYLIST_ITEM_OFF, cur_line);
                    uint16_t slot_p = mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line);
                    uint16_t old_o = mp.ld_i64(slot_p, 0, cur_line);
                    uint16_t nv_o = box_val(val);
                    if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool)) emit_inline_incref(nv_o);
                    mp.st_i64(slot_p, 0, nv_o, cur_line);
                    emit_inline_decref(old_o);
                    emit_ssa_rec(SsaOp::StoreArrayI32, ValType::Unknown);
                    ++unit.fast_ops;
                    mp.jmp(o_done, cur_line);

                    mp.mark(fallback_o, cur_line);
                    (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                        {cont.vreg, box_val(sub), box_val(val)}, true);
                    mp.mark(o_done, cur_line);
                    break;
                }
                ++unit.generic_fallback_ops;
                (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                    {box_val(cont), box_val(sub), box_val(val)});
                break;
            }
            case UNARY_NEGATIVE: {
                if (stk.empty()) return false;
                BVal x = pop1();
                if (x.kind == BKind::Scalar) {
                    if (x.vt == ValType::Float64) {
                        uint16_t d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::NegF64, .dst = d, .lhs = x.vreg, .py_line = cur_line});
                        if (!stk.push_back(BVal::make_f64(d, x.has_cf, -x.cf))) return false;
                    } else if (can_bail()) {
                        uint16_t d = mp.new_vreg(false);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = mp.imm_i64(0, cur_line), .rhs = x.vreg, .target_label = lbl_bail_ovf, .py_line = cur_line});
                        if (!stk.push_back(BVal::make_i64(d))) return false;
                    } else {
                        uint16_t d = mp.new_vreg(false), ovf_n = mp.new_label(), done_n = mp.new_label(), out_o = mp.new_vreg(false);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = mp.imm_i64(0, cur_line), .rhs = x.vreg, .target_label = ovf_n, .py_line = cur_line});
                        mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = box_val(BVal::make_i64(d)), .py_line = cur_line});
                        mp.jmp(done_n, cur_line);
                        mp.mark(ovf_n, cur_line);
                        uint16_t r = call_rt_nz(
                            &PyNumber_Negative, "PyNumber_Negative", {box_val(x)}, true);
                        mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(r), .py_line = cur_line});
                        mp.mark(done_n, cur_line);
                        if (!stk.push_back(BVal::make_obj(out_o, nullptr, &PyLong_Type))) return false;
                    }
                } else {
                    if (!no_observable_mutations) seen_side_effect = true;
                    uint16_t r = call_rt_nz(&PyNumber_Negative, "PyNumber_Negative", {box_val(x)});
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                }
                break;
            }
            case UNARY_NOT: {
                if (stk.empty()) return false;
                uint16_t t = to_truthy_i64(pop1());
                if (!stk.push_back(BVal::make_bool(mp.bin_i64(MachOp::XorI64, t, mp.imm_i64(1, cur_line), cur_line)))) return false;
                break;
            }
            case UNARY_INVERT: {
                if (stk.empty()) return false;
                BVal x = pop1();
                if (x.kind == BKind::Scalar && (x.vt == ValType::Int64 || x.vt == ValType::Bool)) {
                    if (!stk.push_back(BVal::make_i64(mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line), cur_line)))) return false;
                } else {
                    if (!no_observable_mutations) seen_side_effect = true;
                    uint16_t r = call_rt_nz(&PyNumber_Invert, "PyNumber_Invert", {box_val(x)});
                    if (!stk.push_back(BVal::make_obj(keep_in_nursery(r)))) return false;
                }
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
                    uint16_t cnt_v = kInvalidVReg;
                    if (r.kind == BKind::Scalar && (r.vt == ValType::Int64 || r.vt == ValType::Bool)) {
                        cnt_v = r.vreg;
                    } else if (r.kind == BKind::PyObj) {
                        cnt_v = emit_try_unbox_1digit_i64(r.vreg, slow_ar);
                    } else {
                        mp.jmp(slow_ar, cur_line);
                    }
                    if (cnt_v != kInvalidVReg) {
                        uint16_t rl = call_rt_nz(
                            &v16_rt_list_repeat_one, "v16_rt_list_repeat_one", {item0, cnt_v});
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
                const bool l_bool = (l.kind == BKind::Scalar && l.vt == ValType::Bool);
                const bool r_bool = (r.kind == BKind::Scalar && r.vt == ValType::Bool);
                if (l_bool && r_bool) {
                    uint16_t d = mp.new_vreg(false);
                    mp.emit({.op = MachOp::CmpI64, .cond = a ? CondCode::Ne : CondCode::Eq, .dst = d, .lhs = l.vreg, .rhs = r.vreg, .py_line = cur_line});
                    if (!stk.push_back(BVal::make_bool(d))) return false;
                    break;
                }
                if ((l.kind == BKind::PyObj || l_bool) && (r.kind == BKind::PyObj || r_bool)) {
                    uint16_t d = mp.new_vreg(false);
                    mp.emit({.op = MachOp::CmpI64, .cond = a ? CondCode::Ne : CondCode::Eq, .dst = d, .lhs = box_val(l), .rhs = box_val(r), .py_line = cur_line});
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
                    const bool ok_p = stk.push_back(BVal::make_obj(const_pyobj(et, "empty_tuple"), et, &PyTuple_Type));
                    Py_DECREF(et);
                    if (!ok_p) return false;
                    break;
                }
                BVal vt; vt.kind = BKind::VirtTuple; vt.agg_n = uint8_t(a);
                for (int i = a - 1; i >= 0; --i) {
                    BVal el = pop1();
                    if (el.kind == BKind::Scalar) { vt.agg_v[size_t(i)] = el.vreg; vt.agg_vt[size_t(i)] = el.vt; }
                    else {
                        vt.agg_v[size_t(i)] = box_val(el); vt.agg_vt[size_t(i)] = ValType::PyObj;
                        vt.agg_tp[size_t(i)] = el.exact_tp; vt.agg_evt[size_t(i)] = el.elem_vt;
                    }
                }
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
                std::array<uint16_t, 8> items{};
                for (int i = a - 1; i >= 0; --i) items[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a; ++i) mp.st_i64(stg, i * 8, items[size_t(i)], cur_line);
                uint16_t l = call_rt_nz(
                    &v16_rt_build_list, "v16_rt_build_list", {stg, mp.imm_i64(a, cur_line)});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(l), nullptr, &PyList_Type))) return false;
                break;
            }
            case BUILD_MAP: {
                if (a < 0 || a > 4 || int(stk.size()) < a * 2) return false;
                std::array<uint16_t, 8> kv{};
                for (int i = a * 2 - 1; i >= 0; --i) kv[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a * 2; ++i) mp.st_i64(stg, i * 8, kv[size_t(i)], cur_line);
                uint16_t m = call_rt_nz(
                    &v16_rt_build_map, "v16_rt_build_map", {stg, mp.imm_i64(a, cur_line)});
                if (!stk.push_back(BVal::make_obj(keep_in_nursery(m), nullptr, &PyDict_Type))) return false;
                break;
            }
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
                        ValType vt = seq.agg_vt[size_t(i)];
                        BVal el; el.kind = (vt == ValType::PyObj) ? BKind::PyObj : BKind::Scalar;
                        el.vt = vt; el.vreg = seq.agg_v[size_t(i)];
                        el.exact_tp = seq.agg_tp[size_t(i)]; el.elem_vt = seq.agg_evt[size_t(i)];
                        if (!stk.push_back(el)) return false;
                    }
                    break;
                }
                uint16_t so = box_val(seq);
                std::array<uint16_t, 8> raw{};
                if (a >= 1 && a <= 4 && (raw_op == UNPACK_SEQUENCE_TWO_TUPLE || raw_op == UNPACK_SEQUENCE_TUPLE || raw_op == UNPACK_SEQUENCE_LIST)) {
                    const bool is_tup = (raw_op != UNPACK_SEQUENCE_LIST);
                    PyTypeObject* exp_tp = is_tup ? &PyTuple_Type : &PyList_Type;
                    const bool bail_on_slow = can_bail();
                    uint16_t slow_u = bail_on_slow ? lbl_bail_type : mp.new_label();
                    uint16_t done_u = bail_on_slow ? 0 : mp.new_label();
                    for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.new_vreg(false);
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(so, abi::PYOBJECT_TYPE_OFF, cur_line),
                              mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(exp_tp), is_tup ? "PyTuple_Type" : "PyList_Type"), cur_line), slow_u, cur_line);
                    mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(so, abi::PYVAR_SIZE_OFF, cur_line), a, slow_u, cur_line);
                    uint16_t items_base = is_tup ? so : mp.ld_i64(so, abi::PYLIST_ITEM_OFF, cur_line);
                    int32_t base_off = is_tup ? abi::PYTUPLE_ITEM_OFF : 0;
                    for (int i = 0; i < a; ++i) {
                        uint16_t v = mp.ld_i64(items_base, base_off + i * 8, cur_line);
                        mp.emit({.op = MachOp::MovReg, .dst = raw[size_t(i)], .lhs = v, .py_line = cur_line});
                    }
                    ++unit.fast_ops;
                    if (!bail_on_slow) {
                        mp.jmp(done_u, cur_line);
                        mp.mark(slow_u, cur_line);
                        seen_side_effect = true;
                        uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                        (void)call_rt_nz(&v16_rt_unpack_seq, "v16_rt_unpack_seq",
                            {so, stg, mp.imm_i64(a, cur_line)}, true);
                        for (int i = 0; i < a; ++i)
                            mp.emit({.op = MachOp::MovReg, .dst = raw[size_t(i)], .lhs = keep_in_nursery(mp.ld_i64(stg, i * 8, cur_line)), .py_line = cur_line});
                        mp.mark(done_u, cur_line);
                    }
                    for (int i = a - 1; i >= 0; --i) {
                        uint16_t el_o = raw[size_t(i)];
                        const BVal ev = (can_bail() && seq.elem_vt == ValType::Float64)
                            ? BVal::make_f64(to_f64_ic_safe(BVal::make_obj(el_o, nullptr, nullptr, ValType::Unknown, nullptr, true)))
                            : ((can_bail() && seq.elem_vt == ValType::Int64)
                                   ? BVal::make_i64(to_i64(BVal::make_obj(el_o, nullptr, nullptr, ValType::Unknown, nullptr, true)))
                                   : BVal::make_obj(el_o, nullptr, nullptr, ValType::Unknown, nullptr, true));
                        if (!stk.push_back(ev)) return false;
                    }
                } else {
                    seen_side_effect = true;
                    uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                    (void)call_rt_nz(&v16_rt_unpack_seq, "v16_rt_unpack_seq",
                        {so, stg, mp.imm_i64(a, cur_line)});
                    for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.ld_i64(stg, i * 8, cur_line);
                    for (int i = a - 1; i >= 0; --i) {
                        uint16_t el_o = keep_in_nursery(raw[size_t(i)]);
                        if (!stk.push_back(BVal::make_obj(el_o))) return false;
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
                if (seq.kind == BKind::PyObj && seq.exact_tp == &PyList_Type && (can_bail() || seq.proven_list_f64)) {
                    if (!seq.proven_list_f64) {
                        emit_guard_type(seq.vreg, &PyList_Type, lbl_bail_type, "PyList_Type");
                    }
                    int ls = alloc_pyslot(); store_pyslot(ls, seq.vreg);
                    uint16_t idx_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovImm64, .dst = idx_v, .imm64 = 0, .py_line = cur_line});
                    BVal lit; lit.kind = BKind::ListIter; lit.vreg = idx_v; lit.pyslot = ls; lit.elem_vt = seq.elem_vt; lit.proven_list_f64 = seq.proven_list_f64;
                    if (!stk.push_back(lit) || !stk.push_back(BVal::make_pad())) return false;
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
                    uint16_t items = mp.ld_i64(lo, abi::PYLIST_ITEM_OFF, cur_line);
                    uint16_t raw = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, cur_idx, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);
                    mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = mp.add_imm(cur_idx, 1, cur_line), .py_line = cur_line});
                    BVal ev;
                    if (it.proven_list_f64 && it.elem_vt == ValType::Float64) ev = BVal::make_f64(mp.ld_f64(raw, abi::PYFLOAT_FVAL_OFF, cur_line));
                    else if (can_bail() && it.elem_vt == ValType::Float64) ev = BVal::make_f64(emit_unbox_f64(mp, raw, ok_slot, lbl_bail_type, cur_line, false));
                    else if (can_bail() && it.elem_vt == ValType::Int64) ev = BVal::make_i64(emit_unbox_i64(mp, raw, ok_slot, lbl_bail_type, cur_line));
                    else ev = BVal::make_obj(raw, nullptr, nullptr, ValType::Unknown, nullptr, true);
                    ++unit.fast_ops;
                    if (it.slice_mask == 1) {
                        BVal vt; vt.kind = BKind::VirtTuple; vt.agg_n = 2;
                        vt.agg_v[0] = cur_idx; vt.agg_vt[0] = ValType::Int64;
                        if (ev.kind == BKind::Scalar) { vt.agg_v[1] = ev.vreg; vt.agg_vt[1] = ev.vt; }
                        else { vt.agg_v[1] = ev.vreg; vt.agg_vt[1] = ValType::PyObj; vt.agg_tp[1] = ev.exact_tp; vt.agg_evt[1] = ev.elem_vt; }
                        if (!stk.push_back(vt)) return false;
                    } else {
                        if (!stk.push_back(ev)) return false;
                    }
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
                const auto is_i64_scalar = [](const BVal& v) noexcept {
                    return v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool);
                };
                const bool range_args_safe = can_bail() ||
                    ((a == 1 && is_i64_scalar(pargs[0])) ||
                     ((a == 2 || a == 3) && is_i64_scalar(pargs[0]) && is_i64_scalar(pargs[1])));
                if (!kwn && self_v.kind == BKind::NullMarker && fn_v.known_const == reinterpret_cast<PyObject*>(&PyRange_Type) &&
                    next_b == GET_ITER && !cfg.is_join(npc) && range_args_safe &&
                    (a == 1 || a == 2 || (a == 3 && pargs[2].has_ci && pargs[2].ci != 0))) {
                    uint16_t start_i = (a == 1) ? mp.imm_i64(0, cur_line) : to_i64(pargs[0]);
                    uint16_t stop_i  = (a == 1) ? to_i64(pargs[0]) : to_i64(pargs[1]);
                    int64_t step_c   = (a == 3) ? pargs[2].ci : 1;
                    uint16_t cur_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = cur_v, .lhs = start_i, .py_line = cur_line});
                    BVal ri; ri.kind = BKind::RangeIter; ri.vreg = cur_v; ri.aux_v1 = stop_i;
                    ri.aux_v2 = mp.imm_i64(step_c, cur_line); ri.pos_step = (step_c > 0); ri.has_ci = true; ri.ci = step_c;
                    const I64Bound start_bd = (a == 1) ? I64Bound::Fits29
                                                       : ((pargs[0].vt == ValType::Bool) ? I64Bound::Fits29 : pargs[0].i64_bound);
                    const I64Bound stop_bd = (a == 1) ? ((pargs[0].vt == ValType::Bool) ? I64Bound::Fits29 : pargs[0].i64_bound)
                                                      : ((pargs[1].vt == ValType::Bool) ? I64Bound::Fits29 : pargs[1].i64_bound);
                    ri.i64_bound = widen_i64_bound(start_bd, stop_bd);
                    if (!stk.push_back(ri)) return false;
                    break;
                }
                if (!kwn && a == 1 && self_v.kind == BKind::NullMarker && fn_v.known_const == reinterpret_cast<PyObject*>(&PyEnum_Type) &&
                    next_b == GET_ITER && !cfg.is_join(npc) && can_bail() &&
                    pargs[0].kind == BKind::PyObj && pargs[0].exact_tp == &PyList_Type) {
                    emit_guard_type(pargs[0].vreg, &PyList_Type, lbl_bail_type, "PyList_Type");
                    int ls = alloc_pyslot(); store_pyslot(ls, pargs[0].vreg);
                    uint16_t idx_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovImm64, .dst = idx_v, .imm64 = 0, .py_line = cur_line});
                    BVal lit; lit.kind = BKind::ListIter; lit.vreg = idx_v; lit.pyslot = ls;
                    lit.elem_vt = pargs[0].elem_vt; lit.slice_mask = 1;
                    if (!stk.push_back(lit)) return false;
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
                uint16_t py = box_val(cv), none_v = const_pyobj(Py_None, "None");
                if (!sync_to_join(tpc)) return false;
                mp.br_cmp((b == POP_JUMP_IF_NONE) ? CondCode::Eq : CondCode::Ne, py, none_v, pc_lbl[size_t(tpc)], cur_line);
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

static_assert(sizeof(MixedSsaCompiler) == sizeof(MixedSsaState));
static_assert(alignof(MixedSsaCompiler) == alignof(MixedSsaState));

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
            rh.kind = (ia.vt == ValType::Float64) ? HomeKind::Float64
                    : (ia.vt == ValType::Bool)    ? HomeKind::Bool : HomeKind::Int64;
            rh.vreg = comp.mp.new_vreg(ia.vt == ValType::Float64);
            if (!((root_cfg.all_defs >> i) & 1ULL)) rh.i64_bound = ia.i64_bound;
            comp.store_to_home(rh, ia);
        } else if (!force_ps && !((root_cfg.all_defs >> i) & 1ULL)) {
            rh.kind = HomeKind::BorrowedObj; rh.vreg = ia.vreg;
            rh.known_const = ia.known_const; rh.exact_tp = ia.exact_tp;
            rh.sample_inst = ia.sample_inst; rh.elem_vt = ia.elem_vt;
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
