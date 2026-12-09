// SPDX-License-Identifier: MIT
#include "flat_ssa_compiler.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "py_runtime.hpp"
#include "ssa_values.hpp"
#include "substrate/mach_ir.hpp"
#include "tiled_loops.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"

namespace v16::detail {

uint16_t MixedSsaCompiler::emit_checked_seq_index(uint16_t seq_v, uint16_t idx_v,
                                                  uint16_t slow_lbl) {
    uint16_t sz = mp.ld_i64(seq_v, abi::PYVAR_SIZE_OFF, cur_line), idx = mp.new_vreg(false);
    uint16_t nn = mp.new_label();
    mov_i64(idx, idx_v);
    mp.br_cmp_imm(CondCode::Ge, idx, 0, nn, cur_line);
    mov_i64(idx, mp.bin_i64(MachOp::AddI64, idx, sz, cur_line));
    mp.mark(nn, cur_line);
    mp.br_cmp_imm(CondCode::Lt, idx, 0, slow_lbl, cur_line);
    mp.br_cmp(CondCode::Ge, idx, sz, slow_lbl, cur_line);
    return idx;
}

uint16_t MixedSsaCompiler::emit_array_f64_ptr(uint16_t arr_v, uint16_t idx_v, uint16_t slow_lbl) {
    emit_guard_type(arr_v, rt::get_array_type(), slow_lbl, "array_type");
    mp.br_cmp(CondCode::Ne, mp.ld_i64(arr_v, abi::PYARRAY_DESCR_OFF, cur_line),
              ld_cp_ptr(rt::get_array_double_descr(), "array_d_descr"), slow_lbl, cur_line);
    uint16_t idx = emit_checked_seq_index(arr_v, idx_v, slow_lbl);
    uint16_t base = mp.ld_i64(arr_v, abi::PYARRAY_ITEM_OFF, cur_line);
    return mp.bin_i64(MachOp::AddI64, base,
                      mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line);
}

uint16_t MixedSsaCompiler::emit_try_unbox_1digit_i64(uint16_t py_v, uint16_t slow_lbl) {
    emit_guard_type(py_v, &PyLong_Type, slow_lbl, "PyLong_Type");
    uint16_t tag = mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, cur_line);
    uint16_t ndig = mp.bin_i64(MachOp::SarI64, tag, mp.imm_i64(3, cur_line), cur_line);
    mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, cur_line);
    uint16_t res = mp.new_vreg(false), done = mp.new_label();
    mov_imm(res, 0);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, done, cur_line);
    uint16_t d0 = mp.new_vreg(false), neg_d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF,
             .py_line = cur_line});
    uint16_t sgn = mp.bin_i64(MachOp::AndI64, tag, mp.imm_i64(3, cur_line), cur_line);
    emit_u1(MachOp::NegI64, neg_d0, d0);
    mov_i64(res, select_i64(neg_d0, d0, cmp_i64(CondCode::Eq, sgn, mp.imm_i64(2, cur_line))));
    mp.mark(done, cur_line);
    return res;
}

namespace {

inline bool is_i64_exact_in_f64(const BVal& v) noexcept {
    if (v.vt == ValType::Bool) return true;
    if (v.kind == BKind::Scalar && v.has_ci) {
        return v.ci >= -(1LL << 53) && v.ci <= (1LL << 53);
    }
    return v.i64_bound != I64Bound::Unknown &&
           uint8_t(v.i64_bound) <= uint8_t(I64Bound::Fits31);
}

inline bool is_i64_or_guarded(const BVal& v) noexcept {
    return (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) ||
           (v.kind == BKind::GuardedScalar && v.vt == ValType::Int64);
}
inline bool is_f64_or_guarded(const BVal& v) noexcept {
    return ((v.kind == BKind::Scalar || v.kind == BKind::GuardedScalar) &&
            v.vt == ValType::Float64) || v.exact_tp == &PyFloat_Type;
}
inline bool is_f64_cand(const BVal& v) noexcept {
    return v.kind == BKind::Scalar || v.kind == BKind::GuardedScalar ||
           (v.kind == BKind::PyObj &&
            (!v.exact_tp || v.exact_tp == &PyFloat_Type || v.exact_tp == &PyLong_Type));
}
inline bool is_i64_cand(const BVal& v) noexcept {
    return is_i64_or_guarded(v) ||
           (v.kind == BKind::PyObj && (!v.exact_tp || v.exact_tp == &PyLong_Type));
}

} // namespace

void MixedSsaCompiler::emit_unbox_or_keep_guarded(ValType vt, uint16_t sr, uint16_t out_v,
                                                  uint16_t out_obj) {
    uint16_t keep_lbl = mp.new_label(), done = mp.new_label();
    if (vt == ValType::Float64) {
        emit_guard_type(sr, &PyFloat_Type, keep_lbl, "PyFloat_Type");
        mov_f64(out_v, mp.ld_f64(sr, abi::PYFLOAT_FVAL_OFF, cur_line));
    } else {
        mov_i64(out_v, emit_try_unbox_1digit_i64(sr, keep_lbl));
    }
    emit_inline_decref(sr);
    mov_imm(out_obj, 0);
    mp.jmp(done, cur_line);
    mp.mark(keep_lbl, cur_line);
    if (vt == ValType::Float64) mov_f64(out_v, mp.imm_f64(0.0, cur_line));
    else mov_imm(out_v, 0);
    mov_i64(out_obj, keep_in_nursery(sr));
    mp.mark(done, cur_line);
}

uint16_t MixedSsaCompiler::emit_guard_f64_operand(const BVal& v, uint16_t slow_lbl,
                                                  bool cmp_exact) {
    auto guard_i53 = [&](uint16_t iv) {
        if (cmp_exact && !is_i64_exact_in_f64(v)) {
            mp.br_cmp(CondCode::Lt, iv, mp.imm_i64(-(1LL << 53), cur_line), slow_lbl, cur_line);
            mp.br_cmp(CondCode::Gt, iv, mp.imm_i64(1LL << 53, cur_line), slow_lbl, cur_line);
        }
    };
    if (v.kind == BKind::Scalar) {
        if (v.vt != ValType::Float64) guard_i53(v.vreg);
        return to_f64(v);
    }
    if (v.kind == BKind::GuardedScalar) {
        br_nz(v.aux_v1, slow_lbl);
        if (v.vt == ValType::Float64) return v.vreg;
        guard_i53(v.vreg);
        uint16_t d = mp.new_vreg(true);
        emit_u1(MachOp::CvtI64ToF64, d, v.vreg);
        return d;
    }
    if (v.exact_tp == &PyLong_Type) {
        uint16_t iv = emit_try_unbox_1digit_i64(v.vreg, slow_lbl), d = mp.new_vreg(true);
        emit_u1(MachOp::CvtI64ToF64, d, iv);
        return d;
    }
    emit_guard_type(v.vreg, &PyFloat_Type, slow_lbl, "PyFloat_Type");
    return mp.ld_f64(v.vreg, abi::PYFLOAT_FVAL_OFF, cur_line);
}

uint16_t MixedSsaCompiler::emit_guard_i64_operand(const BVal& v, uint16_t slow_lbl) {
    if (v.kind == BKind::Scalar) return v.vreg;
    if (v.kind == BKind::GuardedScalar) {
        br_nz(v.aux_v1, slow_lbl);
        return v.vreg;
    }
    return emit_try_unbox_1digit_i64(v.vreg, slow_lbl);
}

BVal MixedSsaCompiler::finish_i64_unary_ovf(uint16_t fast_v, uint16_t ovf_lbl,
                                            PyObject* (*rt_fn)(PyObject*), const char* sym,
                                            const BVal& orig) {
    return join_guarded(ValType::Int64, fast_v, ovf_lbl,
                        [&] { return call_rt_nz(rt_fn, sym, {box_val(orig)}, true); },
                        &PyLong_Type);
}

BVal MixedSsaCompiler::eval_unary_num(const BVal& x, bool invert) {
    const auto rt_fn = invert ? &PyNumber_Invert : &PyNumber_Negative;
    const char* sym = invert ? "PyNumber_Invert" : "PyNumber_Negative";
    if (x.kind == BKind::Scalar && (!invert || x.vt != ValType::Float64)) {
        if (x.vt == ValType::Float64) {
            uint16_t d = mp.new_vreg(true);
            emit_u1(MachOp::NegF64, d, x.vreg);
            return BVal::make_f64(d, x.has_cf, -x.cf);
        }
        if (invert) {
            return BVal::make_i64(
                mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line), cur_line));
        }
        uint16_t d = mp.new_vreg(false), ovf_n = can_bail() ? lbl_bail_ovf : mp.new_label();
        mp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = mp.imm_i64(0, cur_line), .rhs = x.vreg,
                 .target_label = ovf_n, .py_line = cur_line});
        return can_bail() ? BVal::make_i64(d) : finish_i64_unary_ovf(d, ovf_n, rt_fn, sym, x);
    }
    if (x.kind == BKind::GuardedScalar && (!invert || x.vt == ValType::Int64)) {
        const bool is_f = (x.vt == ValType::Float64);
        uint16_t slow_n = mp.new_label(), fast_n = mp.new_vreg(is_f);
        br_nz(x.aux_v1, slow_n);
        if (is_f) emit_u1(MachOp::NegF64, fast_n, x.vreg);
        else if (invert)
            mov_i64(fast_n, mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line), cur_line));
        else mp.emit({.op = MachOp::SubI64Ovf, .dst = fast_n, .lhs = mp.imm_i64(0, cur_line),
                      .rhs = x.vreg, .target_label = slow_n, .py_line = cur_line});
        ++unit.fast_ops;
        return join_guarded(x.vt, fast_n, slow_n, [&] {
            if (!no_observable_mutations) seen_side_effect = true;
            return call_rt_nz(rt_fn, sym, {(is_f || invert) ? x.aux_v1 : box_val(x)}, true);
        }, x.exact_tp);
    }
    if (!no_observable_mutations) seen_side_effect = true;
    return BVal::make_obj(keep_in_nursery(call_rt_nz(rt_fn, sym, {box_val(x)})));
}

BVal MixedSsaCompiler::eval_binary_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op, int depth) {
    const int bop = (oparg >= 13 && oparg <= 25) ? (oparg - 13) : oparg;
    if (oparg == 26) {
        auto subscr_cold = [&]() {
            return keep_in_nursery(
                call_rt_nz(&v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true));
        };
        if (lhs.kind == BKind::PyObj && is_i64_or_guarded(rhs) &&
            (lhs.exact_tp == &PyBytes_Type || lhs.exact_tp == &PyByteArray_Type)) {
            const bool is_ba = (lhs.exact_tp == &PyByteArray_Type);
            uint16_t slow_b = mp.new_label(), fast_b = mp.new_vreg(false);
            emit_guard_type(lhs.vreg, lhs.exact_tp, slow_b,
                            is_ba ? "PyByteArray_Type" : "PyBytes_Type");
            uint16_t idx = emit_checked_seq_index(
                lhs.vreg, emit_guard_i64_operand(rhs, slow_b), slow_b);
            uint16_t base = is_ba ? mp.ld_i64(lhs.vreg, abi::PYBYTEARRAY_START_OFF, cur_line)
                                  : mp.add_imm(lhs.vreg, abi::PYBYTES_SVAL_OFF, cur_line);
            mp.emit({.op = MachOp::LoadU8, .dst = fast_b,
                     .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line), .py_line = cur_line});
            ++unit.fast_ops;
            return BVal::make_i64(join_vreg(false, fast_b, slow_b, [&] {
                uint16_t sn = subscr_cold();
                if (can_bail()) return emit_unbox_i64(mp, sn, ok_slot, lbl_bail_type, cur_line);
                uint16_t ndig = mp.bin_i64(MachOp::SarI64,
                    mp.ld_i64(sn, abi::PYLONG_LV_TAG_OFF, cur_line), mp.imm_i64(3, cur_line),
                    cur_line);
                uint16_t d0 = mp.new_vreg(false);
                mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = sn,
                         .imm32 = abi::PYLONG_OB_DIGIT_OFF, .py_line = cur_line});
                return select_i64(mp.imm_i64(0, cur_line), d0,
                                  cmp_i64(CondCode::Eq, ndig, mp.imm_i64(0, cur_line)));
            }), false, 0, I64Bound::Fits29);
        }
        if (lhs.kind == BKind::VirtTuple && rhs.kind == BKind::Scalar &&
            rhs.vt == ValType::Int64 && rhs.has_ci) {
            int64_t idx = rhs.ci < 0 ? (int64_t(lhs.agg_n) + rhs.ci) : rhs.ci;
            if (idx >= 0 && idx < lhs.agg_n) return tuple_elem(lhs, size_t(idx));
        }
        if (rhs.kind == BKind::VirtSlice && lhs.kind == BKind::PyObj &&
            rhs.agg_vt[0] != ValType::PyObj && rhs.agg_vt[1] != ValType::PyObj &&
            rhs.agg_vt[2] != ValType::PyObj) {
            BVal sv; sv.kind = BKind::ListSliceView; sv.vreg = lhs.vreg;
            sv.exact_tp = lhs.exact_tp; sv.elem_vt = lhs.elem_vt;
            sv.slice_mask = rhs.slice_mask; sv.agg_v = rhs.agg_v;
            return sv;
        }
        if (lhs.kind == BKind::PyObj && is_i64_or_guarded(rhs) && rhs.vt == ValType::Int64 &&
            rt::get_array_type() && rt::get_array_double_descr() &&
            lhs.exact_tp == rt::get_array_type() && lhs.elem_vt == ValType::Float64) {
            uint16_t slow_a = mp.new_label();
            uint16_t ptr = emit_array_f64_ptr(
                lhs.vreg, emit_guard_i64_operand(rhs, slow_a), slow_a);
            uint16_t fast_f = mp.ld_f64(ptr, 0, cur_line);
            emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64);
            return BVal::make_f64(join_vreg(true, fast_f, slow_a, [&] {
                return to_f64_ic_safe(BVal::make_obj(subscr_cold()));
            }));
        }
        if (lhs.known_const && PyFrozenDict_CheckExact(lhs.known_const) &&
            (rhs.known_const || (rhs.kind == BKind::Scalar && (rhs.has_ci || rhs.has_cf)))) {
            PyObject* kt = rhs.known_const ? Py_NewRef(rhs.known_const)
                         : (rhs.has_ci ? PyLong_FromLongLong(rhs.ci) : PyFloat_FromDouble(rhs.cf));
            if (kt) {
                PyObject* hit = PyDict_GetItemWithError(lhs.known_const, kt);
                Py_DECREF(kt); PyErr_Clear();
                if (hit) {
                    unit.intrinsics.push_back(
                        {cur_line, "pep814_frozendict_const_fold", "PyFrozenDict_CheckExact"});
                    return load_const_val(hit);
                }
            }
        }
        if (lhs.kind == BKind::PyObj &&
            (is_i64_or_guarded(rhs) ||
             (rhs.kind == BKind::PyObj && rhs.exact_tp == &PyLong_Type)) &&
            (lhs.exact_tp == &PyList_Type || lhs.elem_vt != ValType::Unknown ||
             raw_op == BINARY_OP_SUBSCR_LIST_INT)) {
            const bool proven_f64 = lhs.elem_vt == ValType::Float64 && lhs.proven_list_f64 &&
                                    lhs.exact_tp == &PyList_Type;
            const bool u_f64 = lhs.elem_vt == ValType::Float64 && (can_bail() || proven_f64);
            const bool u_i64 = lhs.elem_vt == ValType::Int64 && can_bail();
            const bool u_bool = lhs.elem_vt == ValType::Bool && can_bail();
            uint16_t slow_sub = mp.new_label();
            if (!proven_f64) {
                uint16_t nl = ((u_f64 || u_i64 || u_bool) && can_bail()) ? lbl_bail_type : slow_sub;
                emit_guard_type(lhs.vreg, &PyList_Type, nl, "PyList_Type");
            }
            uint16_t idx_in = emit_guard_i64_operand(rhs, slow_sub);
            uint16_t idx = emit_checked_seq_index(lhs.vreg, idx_in, slow_sub);
            uint16_t raw_it = mp.ld_i64(emit_list_slot_ptr(lhs.vreg, idx), 0, cur_line);
            if (u_f64) {
                emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64);
                uint16_t fast_f = proven_f64
                    ? mp.ld_f64(raw_it, abi::PYFLOAT_FVAL_OFF, cur_line)
                    : emit_unbox_f64(mp, raw_it, ok_slot, lbl_bail_type, cur_line, false);
                return BVal::make_f64(join_vreg(true, fast_f, slow_sub, [&] {
                    uint16_t sn = subscr_cold();
                    return proven_f64 ? mp.imm_f64(0.0, cur_line)
                        : emit_unbox_f64(mp, sn, ok_slot, lbl_bail_type, cur_line, false);
                }));
            }
            ++unit.fast_ops;
            uint16_t fast_v = u_i64 ? emit_unbox_i64(mp, raw_it, ok_slot, lbl_bail_type, cur_line)
                                    : (u_bool ? emit_unbox_bool(raw_it, lbl_bail_type) : raw_it);
            uint16_t out_v = join_vreg(false, fast_v, slow_sub, [&] {
                if (!u_i64 && !u_bool && !no_observable_mutations &&
                    !(lhs.proven_list_f64 && lhs.exact_tp == &PyList_Type)) {
                    seen_side_effect = true;
                }
                uint16_t sn = subscr_cold();
                return u_i64 ? emit_unbox_i64(mp, sn, ok_slot, lbl_bail_type, cur_line)
                             : (u_bool ? to_truthy_i64(BVal::make_obj(sn)) : sn);
            });
            return u_i64 ? BVal::make_i64(out_v)
                         : (u_bool ? BVal::make_bool(out_v) : make_borrowed_obj(out_v));
        }
        BVal inl_ret;
        if (lhs.kind == BKind::PyObj &&
            try_inline_dunder(lhs.exact_tp, "__getitem__", {lhs, rhs}, depth, inl_ret)) {
            return inl_ret;
        }
        if (!no_observable_mutations) seen_side_effect = true;
        uint16_t sr = call_rt_nz(&v16_rt_subscr, "v16_rt_subscr", {box_val(lhs), box_val(rhs)});
        return BVal::make_obj(keep_in_nursery(sr));
    }

    if (can_bail() &&
        (raw_op == BINARY_OP_ADD_FLOAT || raw_op == BINARY_OP_SUBTRACT_FLOAT ||
         raw_op == BINARY_OP_MULTIPLY_FLOAT) &&
        (lhs.kind == BKind::Scalar || lhs.kind == BKind::PyObj) &&
        (rhs.kind == BKind::Scalar || rhs.kind == BKind::PyObj)) {
        lhs = BVal::make_f64(to_f64_ic_safe(lhs));
        rhs = BVal::make_f64(to_f64_ic_safe(rhs));
    }

    auto emit_i64_alu = [&](uint16_t ia, uint16_t ib, uint16_t ovf_lbl,
                            bool& out_has_ovf) -> uint16_t {
        out_has_ovf = false;
        if (bop == 0 || bop == 10 || bop == 5) {
            MachOp mop = (bop == 0) ? MachOp::AddI64Ovf
                       : (bop == 10) ? MachOp::SubI64Ovf : MachOp::MulI64Ovf;
            uint16_t d = mp.new_vreg(false);
            mp.emit({.op = mop, .dst = d, .lhs = ia, .rhs = ib, .target_label = ovf_lbl,
                     .py_line = cur_line});
            emit_ssa_rec((bop == 0) ? SsaOp::AddI64 : (bop == 10) ? SsaOp::SubI64 : SsaOp::MulI64,
                         ValType::Int64);
            ++unit.fast_ops;
            out_has_ovf = true;
            return d;
        }
        if (bop == 2 || bop == 6) {
            br_z(ib, lbl_raise_div0);
            if (bop == 2) {
                uint16_t nm1 = mp.new_label(), nc = mp.new_vreg(false);
                mp.br_cmp_imm(CondCode::Ne, ib, -1, nm1, cur_line);
                mp.emit({.op = MachOp::SubI64Ovf, .dst = nc, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = ia, .target_label = ovf_lbl, .py_line = cur_line});
                mp.mark(nm1, cur_line);
                out_has_ovf = true;
            }
            emit_ssa_rec((bop == 2) ? SsaOp::FloorDivI64 : SsaOp::ModI64, ValType::Int64);
            return (bop == 2) ? call_rt(&v16_rt_floordiv_i64, "v16_rt_floordiv_i64", {ia, ib})
                              : call_rt(&v16_rt_mod_i64, "v16_rt_mod_i64", {ia, ib});
        }
        if (bop == 1 || bop == 7 || bop == 12) {
            if (bop == 1) emit_ssa_rec(SsaOp::BitAndI64, ValType::Int64);
            return mp.bin_i64((bop == 1) ? MachOp::AndI64
                            : (bop == 7) ? MachOp::OrI64 : MachOp::XorI64, ia, ib, cur_line);
        }
        if (bop == 9) {
            uint16_t neg_sh = mp.new_label(), cap = mp.new_label(), sh = mp.new_vreg(false);
            mp.br_cmp_imm(CondCode::Lt, ib, 0, neg_sh, cur_line);
            emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_neg_shift),
                                 "v16_rt_raise_neg_shift", neg_sh);
            mov_i64(sh, ib);
            mp.br_cmp_imm(CondCode::Lt, sh, 63, cap, cur_line);
            mov_imm(sh, 63);
            mp.mark(cap, cur_line);
            emit_ssa_rec(SsaOp::SarI64, ValType::Int64);
            return mp.bin_i64(MachOp::SarI64, ia, sh, cur_line);
        }
        if (bop == 3) {
            uint16_t neg_sh = mp.new_label(), sh_done = mp.new_label(), d = mp.new_vreg(false);
            mp.br_cmp_imm(CondCode::Lt, ib, 0, neg_sh, cur_line);
            emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_neg_shift),
                                 "v16_rt_raise_neg_shift", neg_sh);
            mov_imm(d, 0); br_z(ia, sh_done);
            mp.br_cmp_imm(CondCode::Ge, ib, 63, ovf_lbl, cur_line);
            uint16_t s_res = mp.bin_i64(MachOp::ShlI64, ia, ib, cur_line);
            mp.br_cmp(CondCode::Ne, mp.bin_i64(MachOp::SarI64, s_res, ib, cur_line), ia, ovf_lbl,
                      cur_line);
            mov_i64(d, s_res);
            mp.mark(sh_done, cur_line);
            emit_ssa_rec(SsaOp::ShlI64, ValType::Int64); ++unit.fast_ops;
            out_has_ovf = true;
            return d;
        }
        return kInvalidVReg;
    };

    if (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
        if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64 ||
            (bop == 11 && is_i64_exact_in_f64(lhs) && is_i64_exact_in_f64(rhs))) {
            uint16_t fa = to_f64(lhs), fb = to_f64(rhs);
            if (bop == 0 || bop == 10 || bop == 5 || bop == 11) {
                if (bop == 11) mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line),
                                          lbl_raise_div0, cur_line);
                MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64
                           : (bop == 5) ? MachOp::MulF64 : MachOp::DivF64;
                SsaOp sop = (bop == 0) ? SsaOp::AddF64 : (bop == 10) ? SsaOp::SubF64
                          : (bop == 5) ? SsaOp::MulF64 : SsaOp::DivF64;
                emit_ssa_rec(sop, ValType::Float64); ++unit.fast_ops;
                return BVal::make_f64(mp.bin_f64(mop, fa, fb, cur_line));
            }
            if (bop == 8) {
                auto check_pow_ovf = [&](uint16_t base_f, uint16_t res_f) {
                    uint16_t inf = mp.imm_f64(std::numeric_limits<double>::infinity(), cur_line);
                    uint16_t ar = mp.new_vreg(true), ab = mp.new_vreg(true);
                    uint16_t chk = mp.new_label(), ok_ov = mp.new_label();
                    emit_u1(MachOp::AbsF64, ar, res_f);
                    mp.br_fcmp(CondCode::Eq, ar, inf, chk, cur_line);
                    mp.jmp(ok_ov, cur_line);
                    mp.mark(chk, cur_line);
                    emit_u1(MachOp::AbsF64, ab, base_f);
                    mp.br_fcmp(CondCode::Lt, ab, inf, lbl_raise_overflow, cur_line);
                    mp.mark(ok_ov, cur_line);
                };
                auto call_pow_f64 = [&](bool cold) {
                    uint16_t st_ptr = mp.slot_addr(ok_slot, 0, cur_line);
                    uint16_t pr = emit_c_call(
                        mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_pow_f64),
                        "v16_rt_pow_f64", {fa, fb, st_ptr}, cur_line, cold);
                    uint16_t st_v = mp.ld_i64(st_ptr, 0, cur_line);
                    mp.br_cmp_imm(CondCode::Eq, st_v, 1, lbl_callee_exc, cur_line);
                    mp.br_cmp_imm(CondCode::Eq, st_v, 2, lbl_bail_type, cur_line);
                    return pr;
                };
                if ((rhs.has_cf && rhs.cf == 2.0) || (rhs.has_ci && rhs.ci == 2)) {
                    emit_ssa_rec(SsaOp::MulF64, ValType::Float64);
                    uint16_t sq = mp.bin_f64(MachOp::MulF64, fa, fa, cur_line);
                    check_pow_ovf(fa, sq);
                    return BVal::make_f64(sq);
                }
                if (can_bail()) {
                    if (rhs.has_cf && (rhs.cf == 0.5 || rhs.cf == -0.5 || rhs.cf == -1.5)) {
                        uint16_t slow_p = mp.new_label(), pos_p = mp.new_label();
                        mp.br_fcmp(CondCode::Gt, fa, mp.imm_f64(0.0, cur_line), pos_p, cur_line);
                        mp.jmp(slow_p, cur_line);
                        mp.mark(pos_p, cur_line);
                        uint16_t sq = mp.new_vreg(true);
                        emit_u1(MachOp::SqrtF64, sq, fa);
                        emit_ssa_rec(SsaOp::SqrtF64, ValType::Float64);
                        uint16_t fast_p = sq;
                        if (rhs.cf != 0.5) {
                            uint16_t den = (rhs.cf == -1.5)
                                ? mp.bin_f64(MachOp::MulF64, fa, sq, cur_line) : sq;
                            emit_ssa_rec(SsaOp::DivF64, ValType::Float64);
                            fast_p = mp.bin_f64(MachOp::DivF64, mp.imm_f64(1.0, cur_line), den,
                                                cur_line);
                            check_pow_ovf(fa, fast_p);
                        }
                        return BVal::make_f64(
                            join_vreg(true, fast_p, slow_p, [&] { return call_pow_f64(true); }));
                    }
                    emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
                    return BVal::make_f64(call_pow_f64(false));
                }
            }
            if (bop == 2) {
                mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                return BVal::make_f64(emit_c_call(
                    mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_float_floordiv),
                    "v16_rt_float_floordiv", {fa, fb}, cur_line));
            }
        } else {
            uint16_t ia = lhs.vreg, ib = rhs.vreg;
            if (bop == 0 || bop == 10 || bop == 5) {
                const I64Bound la = (lhs.vt == ValType::Bool) ? I64Bound::Fits29 : lhs.i64_bound;
                const I64Bound rb = (rhs.vt == ValType::Bool) ? I64Bound::Fits29 : rhs.i64_bound;
                SsaOp sop = (bop == 0) ? SsaOp::AddI64
                          : (bop == 10) ? SsaOp::SubI64 : SsaOp::MulI64;
                const auto u_la = uint8_t(la), u_rb = uint8_t(rb);
                if ((bop == 0 || bop == 10) && la != I64Bound::Unknown && rb != I64Bound::Unknown) {
                    I64Bound bd = I64Bound::Unknown;
                    if (la == I64Bound::Fits29 && rb == I64Bound::Fits29) bd = I64Bound::Fits30;
                    else if ((la == I64Bound::Fits29 && rb == I64Bound::Fits30) ||
                             (la == I64Bound::Fits30 && rb == I64Bound::Fits29)) {
                        bd = I64Bound::Fits31;
                    } else if (u_la <= uint8_t(I64Bound::Fits31) &&
                               u_rb <= uint8_t(I64Bound::Fits31)) bd = I64Bound::Fits61;
                    uint16_t d = mp.bin_i64((bop == 0) ? MachOp::AddI64 : MachOp::SubI64, ia, ib,
                                            cur_line);
                    emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                    return BVal::make_i64(d, false, 0, bd);
                }
                if (bop == 5 && la != I64Bound::Unknown && rb != I64Bound::Unknown &&
                    u_la <= uint8_t(I64Bound::Fits31) && u_rb <= uint8_t(I64Bound::Fits31)) {
                    const I64Bound bd = (u_la <= uint8_t(I64Bound::Fits30) &&
                                         u_rb <= uint8_t(I64Bound::Fits30))
                        ? I64Bound::Fits61 : I64Bound::Unknown;
                    emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                    return BVal::make_i64(mp.bin_i64(MachOp::MulI64, ia, ib, cur_line), false, 0,
                                          bd);
                }
            }
            if (lhs.vt == ValType::Bool && rhs.vt == ValType::Bool &&
                (bop == 1 || bop == 7 || bop == 12)) {
                if (bop == 1) emit_ssa_rec(SsaOp::BitAndI64, ValType::Bool);
                MachOp mop = (bop == 1) ? MachOp::AndI64
                           : (bop == 7) ? MachOp::OrI64 : MachOp::XorI64;
                return BVal::make_bool(mp.bin_i64(mop, ia, ib, cur_line));
            }
            bool has_ovf = false;
            uint16_t ovf = can_bail() ? lbl_bail_ovf : mp.new_label();
            if (uint16_t d = emit_i64_alu(ia, ib, ovf, has_ovf); d != kInvalidVReg) {
                if (has_ovf && !can_bail()) {
                    return join_guarded(ValType::Int64, d, ovf, [&] {
                        return call_rt_nz(&v16_rt_binop_i64_ovf, "v16_rt_binop_i64_ovf",
                                          {mp.imm_i64(oparg, cur_line), ia, ib}, true);
                    }, &PyLong_Type);
                }
                const bool f29 = (bop == 6 && rhs.has_ci && rhs.ci != 0 &&
                                  rhs.ci >= -I64_BOUND_F29 && rhs.ci <= I64_BOUND_F29) ||
                                 (bop == 1 &&
                                  ((lhs.has_ci && lhs.ci >= 0 && lhs.ci <= I64_BOUND_F29) ||
                                   (rhs.has_ci && rhs.ci >= 0 && rhs.ci <= I64_BOUND_F29)));
                return BVal::make_i64(d, false, 0, f29 ? I64Bound::Fits29 : I64Bound::Unknown);
            }
        }
    }

    auto binop_cold = [&]() {
        uint16_t lo = box_val(lhs), ro = box_val(rhs);
        if (!no_observable_mutations) seen_side_effect = true;
        return call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                          {mp.imm_i64(oparg, cur_line), lo, ro}, true);
    };
    const bool both_sc = (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar);
    const bool any_gs = (lhs.kind == BKind::GuardedScalar || rhs.kind == BKind::GuardedScalar);
    const bool any_f64 = is_f64_or_guarded(lhs) || is_f64_or_guarded(rhs);
    const bool any_i64 = is_i64_or_guarded(lhs) || is_i64_or_guarded(rhs) ||
                         lhs.exact_tp == &PyLong_Type || rhs.exact_tp == &PyLong_Type;
    const bool div_i53 = (bop == 11 && any_i64 && !any_f64);
    if ((!can_bail() || any_gs || (bop == 11 && both_sc)) &&
        (bop == 0 || bop == 10 || bop == 5 || bop == 11) &&
        is_f64_cand(lhs) && is_f64_cand(rhs) &&
        (any_f64 || div_i53 || raw_op == BINARY_OP_ADD_FLOAT ||
         raw_op == BINARY_OP_SUBTRACT_FLOAT || raw_op == BINARY_OP_MULTIPLY_FLOAT)) {
        uint16_t slow_f = mp.new_label();
        uint16_t fa = emit_guard_f64_operand(lhs, slow_f, div_i53);
        uint16_t fb = emit_guard_f64_operand(rhs, slow_f, div_i53);
        if (bop == 11) mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0,
                                  cur_line);
        MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64
                   : (bop == 5) ? MachOp::MulF64 : MachOp::DivF64;
        emit_ssa_rec((bop == 0) ? SsaOp::AddF64 : (bop == 10) ? SsaOp::SubF64
                   : (bop == 5) ? SsaOp::MulF64 : SsaOp::DivF64, ValType::Float64);
        ++unit.fast_ops;
        BVal res = join_guarded(ValType::Float64, mp.bin_f64(mop, fa, fb, cur_line), slow_f,
                                binop_cold);
        return both_sc ? BVal::make_f64(res.vreg) : res;
    }

    const bool i64_raw = (raw_op == BINARY_OP_ADD_INT || raw_op == BINARY_OP_SUBTRACT_INT ||
                          raw_op == BINARY_OP_MULTIPLY_INT);
    if ((!can_bail() || any_gs) && bop <= 12 && bop != 4 && bop != 8 && bop != 11 &&
        is_i64_cand(lhs) && is_i64_cand(rhs) && (any_i64 || i64_raw)) {
        uint16_t slow_i = mp.new_label();
        uint16_t ia = emit_guard_i64_operand(lhs, slow_i);
        uint16_t ib = emit_guard_i64_operand(rhs, slow_i);
        bool unused_ovf = false;
        uint16_t fast_i = emit_i64_alu(ia, ib, slow_i, unused_ovf);
        if (bop != 0 && bop != 10 && bop != 5 && bop != 3) ++unit.fast_ops;
        PyTypeObject* rtp = ((lhs.kind == BKind::Scalar || lhs.exact_tp == &PyLong_Type) &&
                             (rhs.kind == BKind::Scalar || rhs.exact_tp == &PyLong_Type) &&
                             !(lhs.vt == ValType::Bool && rhs.vt == ValType::Bool))
            ? &PyLong_Type : nullptr;
        const bool f29 = (bop == 6 && rhs.has_ci && rhs.ci != 0 &&
                          rhs.ci >= -I64_BOUND_F29 && rhs.ci <= I64_BOUND_F29);
        return join_guarded(ValType::Int64, fast_i, slow_i, binop_cold, rtp,
                            f29 ? I64Bound::Fits29 : I64Bound::Unknown);
    }

    if (bop == 5 && lhs.kind == BKind::PyObj && lhs.exact_tp == &PyList_Type &&
        (is_i64_or_guarded(rhs) || rhs.kind == BKind::PyObj)) {
        uint16_t slow_rep = mp.new_label();
        emit_guard_type(lhs.vreg, &PyList_Type, slow_rep, "PyList_Type");
        mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYVAR_SIZE_OFF, cur_line), 1,
                      slow_rep, cur_line);
        uint16_t cnt_v = emit_guard_i64_operand(rhs, slow_rep);
        uint16_t items = mp.ld_i64(lhs.vreg, abi::PYLIST_ITEM_OFF, cur_line);
        uint16_t rl = call_rt_nz(&v16_rt_list_repeat_one, "v16_rt_list_repeat_one",
                                 {mp.ld_i64(items, 0, cur_line), cnt_v});
        ++unit.fast_ops;
        return join_boxed_obj(keep_in_nursery(rl), slow_rep, binop_cold);
    }

    if (active_mut_attrs && (bop == 0 || bop == 10 || bop == 5 || bop == 11)) {
        const char* dnm = (bop == 0) ? "__add__" : (bop == 10) ? "__sub__"
                        : (bop == 5) ? "__mul__" : "__truediv__";
        auto tp_of = [&](const BVal& v) {
            return (v.kind == BKind::VirtStruct && v.sroa_id >= 0 &&
                    v.sroa_id < int(sroa_objs.size()))
                ? sroa_objs[size_t(v.sroa_id)].cls : v.exact_tp;
        };
        BVal d_ret;
        if (PyTypeObject* ltp = tp_of(lhs);
            ltp && (lhs.kind == BKind::VirtStruct || !seen_side_effect) &&
            try_inline_dunder(ltp, dnm, {lhs, rhs}, depth, d_ret, true, true)) return d_ret;
        if (PyTypeObject* rtp = tp_of(rhs);
            bop == 5 && rtp && lhs.kind == BKind::Scalar &&
            (rhs.kind == BKind::VirtStruct || !seen_side_effect) &&
            try_inline_dunder(rtp, "__rmul__", {rhs, lhs}, depth, d_ret, true, true)) return d_ret;
    }

    uint16_t lo = box_val(lhs), ro = box_val(rhs);
    if (!no_observable_mutations) seen_side_effect = true;
    ++unit.generic_fallback_ops;
    return BVal::make_obj(keep_in_nursery(
        call_rt_nz(&v16_rt_binop, "v16_rt_binop", {mp.imm_i64(oparg, cur_line), lo, ro})));
}

BVal MixedSsaCompiler::eval_compare_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op) {
    static constexpr CondCode kCc[6] = {
        CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
    const int idx = (oparg >> 5) & 7;
    const bool force_bool = (oparg & 16) != 0;
    if (idx <= 5 && lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
        const bool is_f = (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64);
        if (!is_f || ((lhs.vt == ValType::Float64 || is_i64_exact_in_f64(lhs)) &&
                      (rhs.vt == ValType::Float64 || is_i64_exact_in_f64(rhs)))) {
            uint16_t d = is_f ? cmp_f64(kCc[idx], to_f64(lhs), to_f64(rhs))
                              : cmp_i64(kCc[idx], lhs.vreg, rhs.vreg);
            emit_ssa_rec(is_f ? SsaOp::CmpF64 : SsaOp::CmpI64, ValType::Bool);
            ++unit.fast_ops;
            return BVal::make_bool(d);
        }
    }
    const bool both_scalar = (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar);
    auto richcmp_bool = [&](bool cold) {
        if (!both_scalar && !no_observable_mutations) seen_side_effect = true;
        return call_rt_nonneg(&v16_rt_richcmp, "v16_rt_richcmp",
                              {box_val(lhs), box_val(rhs), mp.imm_i64(idx, cur_line)}, cold);
    };
    if (idx <= 5 && force_bool && is_f64_cand(lhs) && is_f64_cand(rhs) &&
        (is_f64_or_guarded(lhs) || is_f64_or_guarded(rhs) || raw_op == COMPARE_OP_FLOAT)) {
        uint16_t slow_fc = mp.new_label();
        uint16_t fa = emit_guard_f64_operand(lhs, slow_fc, true);
        uint16_t fb = emit_guard_f64_operand(rhs, slow_fc, true);
        emit_ssa_rec(SsaOp::CmpF64, ValType::Bool); ++unit.fast_ops;
        return BVal::make_bool(join_vreg(false, cmp_f64(kCc[idx], fa, fb), slow_fc,
                                         [&] { return richcmp_bool(true); }));
    }
    const bool any_gs = (lhs.kind == BKind::GuardedScalar || rhs.kind == BKind::GuardedScalar);
    const bool any_i64 = is_i64_or_guarded(lhs) || is_i64_or_guarded(rhs) ||
                         lhs.exact_tp == &PyLong_Type || rhs.exact_tp == &PyLong_Type;
    if ((!can_bail() || any_gs) && idx <= 5 && force_bool &&
        is_i64_cand(lhs) && is_i64_cand(rhs) &&
        (any_i64 || raw_op == COMPARE_OP_INT)) {
        uint16_t slow_c = mp.new_label();
        uint16_t la = emit_guard_i64_operand(lhs, slow_c);
        uint16_t rb = emit_guard_i64_operand(rhs, slow_c);
        emit_ssa_rec(SsaOp::CmpI64, ValType::Bool); ++unit.fast_ops;
        return BVal::make_bool(join_vreg(false, cmp_i64(kCc[idx], la, rb), slow_c,
                                         [&] { return richcmp_bool(true); }));
    }
    if (!force_bool) {
        if (!no_observable_mutations) seen_side_effect = true;
        return BVal::make_obj(keep_in_nursery(
            call_rt_nz(&v16_rt_richcmp_obj, "v16_rt_richcmp_obj",
                       {box_val(lhs), box_val(rhs), mp.imm_i64(idx, cur_line)})));
    }
    return BVal::make_bool(richcmp_bool(false));
}

bool MixedSsaCompiler::eval_store_subscr(const BVal& cont, const BVal& sub, const BVal& val,
                                         uint8_t raw_op, int depth) {
    if (!no_observable_mutations) seen_side_effect = true;
    if (has_proven_all_f64_lists &&
        !(cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type &&
          sub.kind == BKind::Scalar && (sub.vt == ValType::Int64 || sub.vt == ValType::Bool) &&
          val.kind == BKind::Scalar && val.vt == ValType::Float64)) {
        retry_without_proven_list_f64 = true;
        return false;
    }
    if (cont.kind == BKind::PyObj && sub.kind == BKind::Scalar && sub.vt == ValType::Int64 &&
        val.kind == BKind::Scalar && rt::get_array_type() && rt::get_array_double_descr() &&
        cont.exact_tp == rt::get_array_type() && cont.elem_vt == ValType::Float64) {
        uint16_t slow_a = mp.new_label(), done_a = mp.new_label(), fv = to_f64(val);
        mp.st_f64(emit_array_f64_ptr(cont.vreg, sub.vreg, slow_a), 0, fv, cur_line);
        emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown);
        mp.jmp(done_a, cur_line);
        mp.mark(slow_a, cur_line);
        (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                         {cont.vreg, box_val(sub), box_val(BVal::make_f64(fv))}, true);
        mp.mark(done_a, cur_line);
        return true;
    }
    BVal dummy_ret;
    if (cont.kind == BKind::PyObj &&
        try_inline_dunder(cont.exact_tp, "__setitem__", {cont, sub, val}, depth, dummy_ret)) {
        return true;
    }
    if (cont.kind == BKind::PyObj &&
        (cont.exact_tp == &PyList_Type || raw_op == STORE_SUBSCR_LIST_INT) &&
        is_i64_or_guarded(sub)) {
        uint16_t fallback_s = mp.new_label(), s_done = mp.new_label();
        emit_guard_type(cont.vreg, &PyList_Type, fallback_s, "PyList_Type");
        uint16_t idx = emit_checked_seq_index(
            cont.vreg, emit_guard_i64_operand(sub, fallback_s), fallback_s);
        uint16_t slot_p = emit_list_slot_ptr(cont.vreg, idx);
        uint16_t old_o = mp.ld_i64(slot_p, 0, cur_line);
        if ((val.kind == BKind::Scalar || val.kind == BKind::GuardedScalar) &&
            val.vt == ValType::Float64) {
            uint16_t fv = emit_guard_f64_operand(val, fallback_s), slow_s = mp.new_label();
            emit_guard_type(old_o, &PyFloat_Type, slow_s, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(old_o, slow_s);
            mp.st_f64(old_o, abi::PYFLOAT_FVAL_OFF, fv, cur_line);
            emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown); ++unit.fast_ops;
            mp.jmp(s_done, cur_line);
            mp.mark(slow_s, cur_line);
            (void)call_rt_nz(&v16_rt_list_store_f64_slow, "v16_rt_list_store_f64_slow",
                             {cont.vreg, idx, bitcast_f64_i64(fv)}, true);
        } else {
            uint16_t nv_o = box_val(val);
            if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool)) emit_inline_incref(nv_o);
            mp.st_i64(slot_p, 0, nv_o, cur_line);
            emit_inline_decref(old_o);
            emit_ssa_rec(SsaOp::StoreArrayI32, ValType::Unknown); ++unit.fast_ops;
        }
        mp.jmp(s_done, cur_line);
        mp.mark(fallback_s, cur_line);
        (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                         {cont.vreg, box_val(sub), box_val(val)}, true);
        mp.mark(s_done, cur_line);
        return true;
    }
    if (cont.kind == BKind::PyObj &&
        (cont.exact_tp == &PyByteArray_Type || (!cont.exact_tp && raw_op == STORE_SUBSCR)) &&
        is_i64_or_guarded(sub) && is_i64_or_guarded(val)) {
        uint16_t slow_ba = mp.new_label(), ba_done = mp.new_label();
        emit_guard_type(cont.vreg, &PyByteArray_Type, slow_ba, "PyByteArray_Type");
        uint16_t idx = emit_checked_seq_index(
            cont.vreg, emit_guard_i64_operand(sub, slow_ba), slow_ba);
        uint16_t bv = emit_guard_i64_operand(val, slow_ba);
        if (val.vt != ValType::Bool) {
            mp.br_cmp_imm(CondCode::Lt, bv, 0, slow_ba, cur_line);
            mp.br_cmp_imm(CondCode::Gt, bv, 255, slow_ba, cur_line);
        }
        uint16_t base = mp.ld_i64(cont.vreg, abi::PYBYTEARRAY_START_OFF, cur_line);
        mp.emit({.op = MachOp::StoreU8, .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line),
                 .rhs = bv, .py_line = cur_line});
        ++unit.fast_ops; mp.jmp(ba_done, cur_line); mp.mark(slow_ba, cur_line);
        (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                         {cont.vreg, box_val(sub), box_val(val)}, true);
        mp.mark(ba_done, cur_line);
        return true;
    }
    ++unit.generic_fallback_ops;
    (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                     {box_val(cont), box_val(sub), box_val(val)});
    return true;
}

} // namespace v16::detail
