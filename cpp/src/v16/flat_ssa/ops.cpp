// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <limits>

#include "tiled_loops.hpp"
namespace v16::detail {

namespace {
extern "C" {
PyObject* v16_op_dict_subscr(PyObject* d, PyObject* k) noexcept {
    if (PyDict_CheckExact(d)) {
        PyObject* res = nullptr;
        if (PyDict_GetItemRef(d, k, &res) > 0) return res;
        if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, k);
        return nullptr;
    }
    return PyObject_GetItem(d, k);
}
int64_t v16_op_dict_setitem(PyObject* d, PyObject* k, PyObject* v) noexcept {
    return (PyDict_CheckExact(d) ? PyDict_SetItem(d, k, v) : PyObject_SetItem(d, k, v)) == 0
               ? 1 : 0;
}
PyObject* v16_op_str_getitem(PyObject* s, int64_t idx) noexcept {
    if (PyUnicode_CheckExact(s)) {
        const Py_ssize_t n = PyUnicode_GET_LENGTH(s);
        const Py_ssize_t i = (idx < 0) ? (idx + n) : idx;
        if (size_t(i) < size_t(n)) return PyUnicode_FromOrdinal(int(PyUnicode_READ_CHAR(s, i)));
        PyErr_SetString(PyExc_IndexError, "string index out of range");
        return nullptr;
    }
    PyObject* py_i = PyLong_FromLongLong(idx);
    if (!py_i) return nullptr;
    PyObject* r = PyObject_GetItem(s, py_i);
    Py_DECREF(py_i);
    return r;
}
int64_t v16_op_str_eq_c1(PyObject* a, PyObject* kc, int64_t c0, int64_t is_ne) noexcept {
    if (a == kc) return is_ne ? 0 : 1;
    if (PyUnicode_CheckExact(a)) {
        const bool eq = PyUnicode_GET_LENGTH(a) == 1 && int64_t(PyUnicode_READ_CHAR(a, 0)) == c0;
        return is_ne ? !eq : eq;
    }
    const int r = PyObject_RichCompareBool(a, kc, is_ne ? Py_NE : Py_EQ);
    return (r < 0) ? -1 : r;
}
PyObject* v16_op_box_gi64(int64_t iv, PyObject* ov) noexcept {
    return ov ? Py_NewRef(ov) : PyLong_FromLongLong(iv);
}
} // extern "C"

uint16_t box_cold(MixedSsaCompiler& c, const BVal& v) {
    if (v.is_guarded_i64() && v.aux_v2 == kInvalidVReg)
        return c.keep_in_nursery(
            c.call_rt_nz(&v16_op_box_gi64, "v16_op_box_gi64", {v.vreg, v.aux_v1}, true));
    if (v.kind == BKind::Scalar && v.vt == ValType::Int64 && !v.has_ci)
        return c.keep_in_nursery(
            c.call_rt_nz(&v16_rt_box_i64, "v16_rt_box_i64", {v.vreg}, true));
    return c.box_val(v);
}

constexpr int64_t I64_EXACT_F64_MAX = (1LL << 53);

[[nodiscard]] inline bool is_i64_exact_53(const BVal& v) noexcept {
    return v.vt == ValType::Bool ||
           (v.has_ci && v.ci >= -I64_EXACT_F64_MAX && v.ci <= I64_EXACT_F64_MAX) ||
           (v.i64_bound != I64Bound::Unknown &&
            uint8_t(v.i64_bound) <= uint8_t(I64Bound::Fits31));
}

[[nodiscard]] inline bool can_guard_idx(const BVal& v) noexcept {
    return v.is_i64_like() ||
           (v.kind == BKind::PyObj && (!v.exact_tp || v.exact_tp == &PyLong_Type));
}

uint16_t guard_i64_op(MixedSsaCompiler& c, const BVal& v, uint16_t slow_lbl) {
    if (v.kind == BKind::Scalar) return v.vreg;
    if (v.is_guarded_i64()) { c.br_nz(v.aux_v1, slow_lbl); return v.vreg; }
    return c.emit_try_unbox_1digit_i64(v.vreg, slow_lbl);
}

uint16_t guard_i64_as_f64_53(MixedSsaCompiler& c, uint16_t iv, bool proven_53, uint16_t slow_lbl) {
    if (!proven_53) {
        c.mp.br_cmp(CondCode::Lt, iv, c.mp.imm_i64(-I64_EXACT_F64_MAX, c.cur_line), slow_lbl,
                    c.cur_line);
        c.mp.br_cmp(CondCode::Gt, iv, c.mp.imm_i64(I64_EXACT_F64_MAX, c.cur_line), slow_lbl,
                    c.cur_line);
    }
    uint16_t d = c.mp.new_vreg(true);
    c.mp.emit({.op = MachOp::CvtI64ToF64, .dst = d, .lhs = iv, .py_line = c.cur_line});
    return d;
}

uint16_t guard_f64_exact_53(MixedSsaCompiler& c, const BVal& v, uint16_t slow_lbl) {
    if (v.kind == BKind::Scalar) {
        return (v.vt == ValType::Float64)
            ? v.vreg : guard_i64_as_f64_53(c, v.vreg, is_i64_exact_53(v), slow_lbl);
    }
    if (v.is_guarded_f64()) { c.br_nz(v.aux_v1, slow_lbl); return v.vreg; }
    if (v.is_guarded_i64()) {
        c.br_nz(v.aux_v1, slow_lbl);
        return guard_i64_as_f64_53(c, v.vreg, is_i64_exact_53(v), slow_lbl);
    }
    if (v.exact_tp == &PyLong_Type) {
        return guard_i64_as_f64_53(c, c.emit_try_unbox_1digit_i64(v.vreg, slow_lbl), false,
                                   slow_lbl);
    }
    c.emit_guard_type(v.vreg, &PyFloat_Type, slow_lbl, "PyFloat_Type");
    return c.mp.ld_f64(v.vreg, abi::PYFLOAT_FVAL_OFF, c.cur_line);
}

template <typename ColdFn>
BVal join_guarded_i64(MixedSsaCompiler& c, uint16_t fast_i, uint16_t slow_lbl, ColdFn&& cold_fn,
                      I64Bound bd = I64Bound::Unknown) {
    uint16_t out_i = c.mp.new_vreg(false), out_o = c.mp.new_vreg(false), done = c.mp.new_label();
    c.mov_i64(out_i, fast_i); c.mov_imm(out_o, 0); c.mp.jmp(done, c.cur_line);
    c.mp.mark(slow_lbl, c.cur_line);
    c.mov_imm(out_i, 0); c.mov_i64(out_o, c.keep_in_nursery(cold_fn()));
    c.mp.mark(done, c.cur_line);
    return BVal::make_guarded_i64(out_i, out_o, bd);
}

core::CoreArrayDescr peek_array_descr(const BVal& v) noexcept {
    if (v.kind != BKind::PyObj || !v.sample_inst || !rt::get_array_type() ||
        v.exact_tp != rt::get_array_type() || Py_TYPE(v.sample_inst) != v.exact_tp) return {};
    const void* dp = *reinterpret_cast<const void* const*>(
        reinterpret_cast<const char*>(v.sample_inst) + abi::PYARRAY_DESCR_OFF);
    return core::lookup_array_descr(dp);
}

uint16_t emit_array_elem_ptr(MixedSsaCompiler& c, uint16_t arr_v, uint16_t idx_v,
                             const core::CoreArrayDescr& ad, uint16_t slow_lbl) {
    c.emit_guard_type(arr_v, rt::get_array_type(), slow_lbl, "array_type");
    c.mp.br_cmp(CondCode::Ne, c.mp.ld_i64(arr_v, abi::PYARRAY_DESCR_OFF, c.cur_line),
                c.ld_cp_ptr(ad.descr, "array_descr"), slow_lbl, c.cur_line);
    uint16_t idx = c.emit_checked_seq_index(arr_v, idx_v, slow_lbl);
    uint16_t base = c.mp.ld_i64(arr_v, abi::PYARRAY_ITEM_OFF, c.cur_line);
    uint16_t off = ad.shift
        ? c.mp.bin_i64(MachOp::ShlI64, idx, c.mp.imm_i64(ad.shift, c.cur_line), c.cur_line)
        : idx;
    return c.mp.bin_i64(MachOp::AddI64, base, off, c.cur_line);
}
} // namespace

uint16_t MixedSsaCompiler::emit_checked_seq_index(uint16_t seq_v, uint16_t idx_v,
                                                  uint16_t slow_lbl) {
    uint16_t sz = mp.ld_i64(seq_v, abi::PYVAR_SIZE_OFF, cur_line), idx = mp.new_vreg(false);
    uint16_t nn = mp.new_label();
    mov_i64(idx, idx_v);
    mp.br_cmp_imm(CondCode::Ge, idx, 0, nn, cur_line);
    mov_i64(idx, mp.bin_i64(MachOp::AddI64, idx, sz, cur_line));
    mp.mark(nn, cur_line);
    mp.br_cmp(CondCode::Uge, idx, sz, slow_lbl, cur_line);
    return idx;
}

uint16_t MixedSsaCompiler::emit_try_unbox_1digit_i64(uint16_t py_v, uint16_t slow_lbl) {
    emit_guard_type(py_v, &PyLong_Type, slow_lbl, "PyLong_Type");
    uint16_t tag = mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, cur_line);
    uint16_t ndig = mp.bin_i64(MachOp::SarI64, tag, mp.imm_i64(3, cur_line), cur_line);
    uint16_t mag = mp.new_vreg(false), sign_l = mp.new_label(), done_l = mp.new_label();
    mov_imm(mag, 0);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, done_l, cur_line);
    mp.emit({.op = MachOp::LoadU32, .dst = mag, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF,
             .py_line = cur_line});
    mp.br_cmp_imm(CondCode::Eq, ndig, 1, sign_l, cur_line);
    mp.br_cmp_imm(CondCode::Gt, ndig, 3, slow_lbl, cur_line);
    uint16_t d = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF + 4,
             .py_line = cur_line});
    mov_i64(mag, mp.bin_i64(MachOp::OrI64, mag,
        mp.bin_i64(MachOp::ShlI64, d, mp.imm_i64(30, cur_line), cur_line), cur_line));
    mp.br_cmp_imm(CondCode::Eq, ndig, 2, sign_l, cur_line);
    mp.emit({.op = MachOp::LoadU32, .dst = d, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF + 8,
             .py_line = cur_line});
    mp.br_cmp_imm(CondCode::Gt, d, 8, slow_lbl, cur_line);
    mov_i64(mag, mp.bin_i64(MachOp::OrI64, mag,
        mp.bin_i64(MachOp::ShlI64, d, mp.imm_i64(60, cur_line), cur_line), cur_line));
    uint16_t neg3 = cmp_i64(
        CondCode::Eq,
        mp.bin_i64(MachOp::AndI64, mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, cur_line),
                   mp.imm_i64(3, cur_line), cur_line),
        mp.imm_i64(2, cur_line));
    mp.br_cmp_imm(CondCode::Lt, mp.bin_i64(MachOp::SubI64, mag, neg3, cur_line), 0, slow_lbl,
                  cur_line);
    mp.mark(sign_l, cur_line);
    uint16_t is_neg = cmp_i64(
        CondCode::Eq,
        mp.bin_i64(MachOp::AndI64, mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, cur_line),
                   mp.imm_i64(3, cur_line), cur_line),
        mp.imm_i64(2, cur_line));
    uint16_t neg_m = mp.new_vreg(false);
    emit_u1(MachOp::NegI64, neg_m, mag);
    mov_i64(mag, select_i64(neg_m, mag, is_neg));
    mp.mark(done_l, cur_line);
    return mag;
}

void MixedSsaCompiler::emit_unbox_or_keep_maybe_f64(uint16_t sr, uint16_t out_f, uint16_t out_obj) {
    uint16_t not_f = mp.new_label(), done = mp.new_label();
    emit_guard_type(sr, &PyFloat_Type, not_f, "PyFloat_Type");
    mov_f64(out_f, mp.ld_f64(sr, abi::PYFLOAT_FVAL_OFF, cur_line));
    emit_inline_decref(sr); mov_imm(out_obj, 0); mp.jmp(done, cur_line);
    mp.mark(not_f, cur_line);
    mov_f64(out_f, mp.imm_f64(0.0, cur_line)); mov_i64(out_obj, keep_in_nursery(sr));
    mp.mark(done, cur_line);
}

uint16_t MixedSsaCompiler::emit_guard_maybe_f64_operand(const BVal& v, uint16_t slow_lbl) {
    if (v.kind == BKind::Scalar) return to_f64(v);
    if (v.is_guarded_f64()) {
        br_nz(v.aux_v1, slow_lbl);
        return v.vreg;
    }
    if (v.is_guarded_i64()) {
        br_nz(v.aux_v1, slow_lbl);
        uint16_t d = mp.new_vreg(true);
        mp.emit({.op = MachOp::CvtI64ToF64, .dst = d, .lhs = v.vreg, .py_line = cur_line});
        return d;
    }
    emit_guard_type(v.vreg, &PyFloat_Type, slow_lbl, "PyFloat_Type");
    return mp.ld_f64(v.vreg, abi::PYFLOAT_FVAL_OFF, cur_line);
}

BVal MixedSsaCompiler::finish_i64_binop_ovf(int oparg, uint16_t ia, uint16_t ib, uint16_t fast_v,
                                            uint16_t ovf_lbl) {
    return join_boxed_obj(box_val(BVal::make_i64(fast_v)), ovf_lbl, [&] {
        return call_rt_nz(&v16_rt_binop_i64_ovf, "v16_rt_binop_i64_ovf",
                          {mp.imm_i64(oparg, cur_line), ia, ib}, true);
    }, &PyLong_Type);
}

BVal MixedSsaCompiler::finish_i64_unary_ovf(uint16_t fast_v, uint16_t ovf_lbl,
                                            PyObject* (*rt_fn)(PyObject*), const char* sym,
                                            const BVal& orig) {
    return join_boxed_obj(box_val(BVal::make_i64(fast_v)), ovf_lbl,
                          [&] { return call_rt_nz(rt_fn, sym, {box_val(orig)}, true); },
                          &PyLong_Type);
}

BVal MixedSsaCompiler::eval_unary_negative(const BVal& x) {
    if (x.kind == BKind::Scalar) {
        if (x.vt == ValType::Float64) {
            uint16_t d = mp.new_vreg(true);
            emit_u1(MachOp::NegF64, d, x.vreg);
            return BVal::make_f64(d, x.has_cf, -x.cf);
        }
        uint16_t d = mp.new_vreg(false), ovf_n = can_bail() ? lbl_bail_ovf : mp.new_label();
        mp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = mp.imm_i64(0, cur_line), .rhs = x.vreg,
                 .target_label = ovf_n, .py_line = cur_line});
        return can_bail() ? BVal::make_i64(d)
                          : finish_i64_unary_ovf(d, ovf_n, &PyNumber_Negative,
                                                 "PyNumber_Negative", x);
    }
    if (x.is_guarded_f64()) {
        uint16_t slow_n = mp.new_label(), fast_n = mp.new_vreg(true);
        br_nz(x.aux_v1, slow_n); emit_u1(MachOp::NegF64, fast_n, x.vreg); ++unit.fast_ops;
        return join_maybe_f64(fast_n, slow_n, [&] {
            if (!no_observable_mutations) seen_side_effect = true;
            return call_rt_nz(&PyNumber_Negative, "PyNumber_Negative", {x.aux_v1}, true);
        });
    }
    if (x.is_guarded_i64()) {
        uint16_t slow_n = mp.new_label(), fast_n = mp.new_vreg(false);
        br_nz(x.aux_v1, slow_n);
        mp.emit({.op = MachOp::SubI64Ovf, .dst = fast_n, .lhs = mp.imm_i64(0, cur_line),
                 .rhs = x.vreg, .target_label = slow_n, .py_line = cur_line});
        ++unit.fast_ops;
        return join_guarded_i64(*this, fast_n, slow_n, [&] {
            if (!no_observable_mutations) seen_side_effect = true;
            return call_rt_nz(&PyNumber_Negative, "PyNumber_Negative", {box_cold(*this, x)}, true);
        });
    }
    if (!no_observable_mutations) seen_side_effect = true;
    return BVal::make_obj(keep_in_nursery(call_rt_nz(&PyNumber_Negative, "PyNumber_Negative",
                                                     {box_val(x)})));
}

BVal MixedSsaCompiler::eval_binary_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op, int depth,
                                      bool wrap_mod64) {
    const int bop = (oparg >= 13 && oparg <= 25) ? (oparg - 13) : oparg;
    if (oparg == 26) {
        auto subscr_cold = [&]() {
            return keep_in_nursery(
                call_rt_nz(&v16_rt_subscr, "v16_rt_subscr", {lhs.vreg, box_val(rhs)}, true));
        };
        if (lhs.kind == BKind::PyObj && can_guard_idx(rhs) &&
            (lhs.exact_tp == &PyBytes_Type || lhs.exact_tp == &PyByteArray_Type)) {
            const bool is_ba = (lhs.exact_tp == &PyByteArray_Type);
            uint16_t slow_b = mp.new_label(), fast_b = mp.new_vreg(false);
            emit_guard_type(lhs.vreg, lhs.exact_tp, slow_b,
                            is_ba ? "PyByteArray_Type" : "PyBytes_Type");
            uint16_t idx = emit_checked_seq_index(lhs.vreg, guard_i64_op(*this, rhs, slow_b),
                                                  slow_b);
            uint16_t base = is_ba ? mp.ld_i64(lhs.vreg, abi::PYBYTEARRAY_START_OFF, cur_line)
                                  : mp.add_imm(lhs.vreg, abi::PYBYTES_SVAL_OFF, cur_line);
            mp.emit({.op = MachOp::LoadU8, .dst = fast_b,
                     .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line), .py_line = cur_line});
            ++unit.fast_ops;
            return BVal::make_i64(join_vreg(false, fast_b, slow_b, [&] {
                uint16_t sn = subscr_cold();
                if (can_bail()) return emit_unbox_i64(mp, sn, ok_slot, lbl_bail_type, cur_line);
                uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
                return call_rt(&v16_rt_unbox_i64_slow, "v16_rt_unbox_i64_slow", {sn, ok_p}, true);
            }), false, 0, I64Bound::Fits29);
        }
        if (lhs.kind == BKind::PyObj && lhs.exact_tp == &PyUnicode_Type && can_guard_idx(rhs)) {
            uint16_t slow_s = mp.new_label();
            uint16_t idx = guard_i64_op(*this, rhs, slow_s);
            uint16_t fast_s = keep_in_nursery(
                call_rt_nz(&v16_op_str_getitem, "v16_op_str_getitem", {lhs.vreg, idx}));
            ++unit.fast_ops;
            return BVal::make_obj(join_vreg(false, fast_s, slow_s, subscr_cold), nullptr,
                                  &PyUnicode_Type);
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
        if (const auto ad = peek_array_descr(lhs); ad.descr && can_guard_idx(rhs)) {
            uint16_t slow_a = mp.new_label();
            uint16_t ptr = emit_array_elem_ptr(*this, lhs.vreg, guard_i64_op(*this, rhs, slow_a),
                                               ad, slow_a);
            if (ad.is_float) {
                uint16_t fast_f = mp.new_vreg(true);
                mp.emit({.op = (ad.shift == 3) ? MachOp::LoadF64 : MachOp::LoadF32AsF64,
                         .dst = fast_f, .lhs = ptr, .py_line = cur_line});
                emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64); ++unit.fast_ops;
                return BVal::make_f64(join_vreg(true, fast_f, slow_a, [&] {
                    return to_f64_ic_safe(BVal::make_obj(subscr_cold()));
                }));
            }
            MachOp lop = (ad.shift == 0) ? (ad.is_signed ? MachOp::LoadS8 : MachOp::LoadU8)
                       : (ad.shift == 1) ? (ad.is_signed ? MachOp::LoadS16 : MachOp::LoadU16)
                       : (ad.shift == 2) ? (ad.is_signed ? MachOp::LoadS32 : MachOp::LoadU32)
                                         : MachOp::LoadI64;
            uint16_t fast_i = mp.new_vreg(false);
            mp.emit({.op = lop, .dst = fast_i, .lhs = ptr, .py_line = cur_line});
            ++unit.fast_ops;
            if (ad.is_u64) {
                mp.br_cmp_imm(CondCode::Lt, fast_i, 0, slow_a, cur_line);
                return join_guarded_i64(*this, fast_i, slow_a, [&] {
                    return call_rt_nz(&v16_rt_subscr, "v16_rt_subscr",
                                      {lhs.vreg, box_val(rhs)}, true);
                });
            }
            I64Bound bd = (ad.shift <= 1) ? I64Bound::Fits29
                        : (ad.shift == 2) ? (ad.is_signed ? I64Bound::Fits31 : I64Bound::Fits61)
                                          : I64Bound::Unknown;
            return BVal::make_i64(join_vreg(false, fast_i, slow_a, [&] {
                uint16_t sn = subscr_cold();
                if (can_bail()) return emit_unbox_i64(mp, sn, ok_slot, lbl_bail_type, cur_line);
                uint16_t ok_p = mp.slot_addr(ok_slot, 0, cur_line);
                return call_rt(&v16_rt_unbox_i64_slow, "v16_rt_unbox_i64_slow", {sn, ok_p}, true);
            }), false, 0, bd);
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
        if (lhs.kind == BKind::PyObj && can_guard_idx(rhs) &&
            (!lhs.exact_tp || lhs.exact_tp == &PyList_Type) &&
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
            uint16_t idx_in = guard_i64_op(*this, rhs, slow_sub);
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
            if (u_i64) return BVal::make_i64(out_v);
            if (u_bool) return BVal::make_bool(out_v);
            BVal lres = make_borrowed_obj(out_v, lhs.elem_tp);
            lres.poly_id = lhs.elem_poly_id;
            return lres;
        }
        BVal inl_ret;
        if (lhs.kind == BKind::PyObj &&
            try_inline_dunder(lhs.exact_tp, "__getitem__", {lhs, rhs}, depth, inl_ret)) {
            return inl_ret;
        }
        if (lhs.kind == BKind::PyObj &&
            (lhs.exact_tp == &PyDict_Type || raw_op == BINARY_OP_SUBSCR_DICT)) {
            if (!no_observable_mutations) seen_side_effect = true;
            ++unit.fast_ops;
            uint16_t dr = call_rt_nz(&v16_op_dict_subscr, "v16_op_dict_subscr",
                                     {lhs.vreg, box_val(rhs)});
            return BVal::make_obj(keep_in_nursery(dr));
        }
        if (!no_observable_mutations) seen_side_effect = true;
        uint16_t sr = call_rt_nz(&v16_rt_subscr, "v16_rt_subscr", {box_val(lhs), box_val(rhs)});
        return BVal::make_obj(keep_in_nursery(sr));
    }

    if (can_bail() && (raw_op == BINARY_OP_ADD_FLOAT || raw_op == BINARY_OP_SUBTRACT_FLOAT ||
         raw_op == BINARY_OP_MULTIPLY_FLOAT) &&
        (lhs.kind == BKind::Scalar || lhs.kind == BKind::PyObj) &&
        (rhs.kind == BKind::Scalar || rhs.kind == BKind::PyObj)) {
        lhs = BVal::make_f64(to_f64_ic_safe(lhs));
        rhs = BVal::make_f64(to_f64_ic_safe(rhs));
    }

    auto emit_i64_alu = [&](uint16_t ia, uint16_t ib, uint16_t div0_l, uint16_t neg_l,
                            uint16_t ovf_l, I64Bound& bd) -> uint16_t {
        if (bop == 1 || bop == 7 || bop == 12) {
            if (bop == 1 && ((lhs.has_ci && lhs.ci >= 0 && lhs.ci <= I64_BOUND_F29) ||
                             (rhs.has_ci && rhs.ci >= 0 && rhs.ci <= I64_BOUND_F29)))
                bd = I64Bound::Fits29;
            MachOp m = (bop == 1) ? MachOp::AndI64 : (bop == 7) ? MachOp::OrI64 : MachOp::XorI64;
            return mp.bin_i64(m, ia, ib, cur_line);
        }
        if (bop == 2 || bop == 6) {
            br_z(ib, div0_l);
            if (bop == 2) {
                uint16_t nm1 = mp.new_label(), nc = mp.new_vreg(false);
                mp.br_cmp_imm(CondCode::Ne, ib, -1, nm1, cur_line);
                mp.emit({.op = MachOp::SubI64Ovf, .dst = nc, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = ia, .target_label = ovf_l, .py_line = cur_line});
                mp.mark(nm1, cur_line);
                return call_rt(&v16_rt_floordiv_i64, "v16_rt_floordiv_i64", {ia, ib});
            }
            if (rhs.has_ci && rhs.ci != 0 && rhs.ci >= -I64_BOUND_F29 && rhs.ci <= I64_BOUND_F29)
                bd = I64Bound::Fits29;
            return call_rt(&v16_rt_mod_i64, "v16_rt_mod_i64", {ia, ib});
        }
        mp.br_cmp_imm(CondCode::Lt, ib, 0, neg_l, cur_line);
        if (bop == 9) {
            uint16_t cap = mp.new_label(), sh = mp.new_vreg(false);
            mov_i64(sh, ib);
            mp.br_cmp_imm(CondCode::Lt, sh, 63, cap, cur_line);
            mov_imm(sh, 63); mp.mark(cap, cur_line);
            return mp.bin_i64(MachOp::SarI64, ia, sh, cur_line);
        }
        uint16_t sh_z = mp.new_label(), d = mp.new_vreg(false);
        mov_imm(d, 0); br_z(ia, sh_z);
        mp.br_cmp_imm(CondCode::Ge, ib, 63, ovf_l, cur_line);
        uint16_t sr = mp.bin_i64(MachOp::ShlI64, ia, ib, cur_line);
        mp.br_cmp(CondCode::Ne, mp.bin_i64(MachOp::SarI64, sr, ib, cur_line), ia, ovf_l, cur_line);
        mov_i64(d, sr); mp.mark(sh_z, cur_line);
        return d;
    };

    if (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
        if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64 || bop == 11) {
            if (bop == 11 && lhs.vt != ValType::Float64 && rhs.vt != ValType::Float64 &&
                (!is_i64_exact_53(lhs) || !is_i64_exact_53(rhs))) {
                uint16_t slow_d = mp.new_label();
                uint16_t fa = guard_i64_as_f64_53(*this, lhs.vreg, is_i64_exact_53(lhs), slow_d);
                uint16_t fb = guard_i64_as_f64_53(*this, rhs.vreg, is_i64_exact_53(rhs), slow_d);
                mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                emit_ssa_rec(SsaOp::DivF64, ValType::Float64); ++unit.fast_ops;
                return BVal::make_f64(join_vreg(
                    true, mp.bin_f64(MachOp::DivF64, fa, fb, cur_line), slow_d, [&] {
                        uint16_t sr = keep_in_nursery(call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                            {mp.imm_i64(oparg, cur_line), box_val(lhs), box_val(rhs)}, true));
                        return mp.ld_f64(sr, abi::PYFLOAT_FVAL_OFF, cur_line);
                    }));
            }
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
                if (wrap_mod64) {
                    MachOp wm = (bop == 0) ? MachOp::AddI64
                              : (bop == 10) ? MachOp::SubI64 : MachOp::MulI64;
                    emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                    return BVal::make_i64(mp.bin_i64(wm, ia, ib, cur_line));
                }
                MachOp mop = (bop == 0) ? MachOp::AddI64Ovf : (bop == 10) ? MachOp::SubI64Ovf
                                                                          : MachOp::MulI64Ovf;
                uint16_t ovf = can_bail() ? lbl_bail_ovf : mp.new_label(), d = mp.new_vreg(false);
                mp.emit({.op = mop, .dst = d, .lhs = ia, .rhs = ib, .target_label = ovf,
                         .py_line = cur_line});
                emit_ssa_rec(sop, ValType::Int64); ++unit.fast_ops;
                return can_bail() ? BVal::make_i64(d) : finish_i64_binop_ovf(oparg, ia, ib, d, ovf);
            }

            if (bop == 1 || bop == 2 || bop == 3 || bop == 6 || bop == 7 || bop == 9 || bop == 12) {
                const bool bb = (lhs.vt == ValType::Bool && rhs.vt == ValType::Bool);
                uint16_t neg_sh = (bop == 9 || bop == 3) ? mp.new_label() : 0;
                uint16_t ovf = can_bail() ? lbl_bail_ovf : mp.new_label();
                I64Bound bd = I64Bound::Unknown;
                uint16_t r = emit_i64_alu(ia, ib, lbl_raise_div0, neg_sh, ovf, bd);
                if (bop == 9 || bop == 3)
                    emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_neg_shift),
                                         "v16_rt_raise_neg_shift", neg_sh);
                if (bop == 1 || bop == 7 || bop == 12) {
                    if (bop == 1)
                        emit_ssa_rec(SsaOp::BitAndI64, bb ? ValType::Bool : ValType::Int64);
                    return bb ? BVal::make_bool(r) : BVal::make_i64(r, false, 0, bd);
                }
                emit_ssa_rec((bop == 2) ? SsaOp::FloorDivI64 : (bop == 6) ? SsaOp::ModI64
                           : (bop == 9) ? SsaOp::SarI64 : SsaOp::ShlI64, ValType::Int64);
                if (bop == 3) ++unit.fast_ops;
                return ((bop == 2 || bop == 3) && !can_bail())
                    ? finish_i64_binop_ovf(oparg, ia, ib, r, ovf)
                    : BVal::make_i64(r, false, 0, bd);
            }
        }
    }

    auto call_cold_binop = [&]() {
        uint16_t lo = box_cold(*this, lhs), ro = box_cold(*this, rhs);
        if (!no_observable_mutations) seen_side_effect = true;
        return call_rt_nz(&v16_rt_binop, "v16_rt_binop",
                          {mp.imm_i64(oparg, cur_line), lo, ro}, true);
    };

    if (bop == 5 && lhs.kind == BKind::PyObj && lhs.exact_tp == &PyList_Type &&
        can_guard_idx(rhs)) {
        uint16_t slow_rep = mp.new_label();
        emit_guard_type(lhs.vreg, &PyList_Type, slow_rep, "PyList_Type");
        mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(lhs.vreg, abi::PYVAR_SIZE_OFF, cur_line), 1,
                      slow_rep, cur_line);
        uint16_t cnt_v = guard_i64_op(*this, rhs, slow_rep);
        uint16_t items = mp.ld_i64(lhs.vreg, abi::PYLIST_ITEM_OFF, cur_line);
        uint16_t rl = call_rt_nz(&v16_rt_list_repeat_one, "v16_rt_list_repeat_one",
                                 {mp.ld_i64(items, 0, cur_line), cnt_v});
        ++unit.fast_ops;
        return join_boxed_obj(keep_in_nursery(rl), slow_rep, call_cold_binop);
    }

    const auto is_f64_cand = [](const BVal& v) noexcept {
        return v.kind == BKind::Scalar || v.kind == BKind::GuardedScalar ||
               (v.kind == BKind::PyObj &&
                (!v.exact_tp || v.exact_tp == &PyFloat_Type || v.exact_tp == &PyLong_Type));
    };
    const bool has_f64_op =
        lhs.is_guarded_f64() || rhs.is_guarded_f64() ||
        (lhs.kind == BKind::Scalar && lhs.vt == ValType::Float64) ||
        (rhs.kind == BKind::Scalar && rhs.vt == ValType::Float64) ||
        lhs.exact_tp == &PyFloat_Type || rhs.exact_tp == &PyFloat_Type ||
        (!can_bail() && (raw_op == BINARY_OP_ADD_FLOAT || raw_op == BINARY_OP_SUBTRACT_FLOAT ||
                         raw_op == BINARY_OP_MULTIPLY_FLOAT));
    if ((bop == 0 || bop == 10 || bop == 5 || bop == 11) && is_f64_cand(lhs) && is_f64_cand(rhs) &&
        (has_f64_op || (bop == 11 && (lhs.is_i64_like() || rhs.is_i64_like() ||
                                      lhs.exact_tp == &PyLong_Type ||
                                      rhs.exact_tp == &PyLong_Type)))) {
        uint16_t slow_f = mp.new_label();
        uint16_t fa = (bop == 11 && !has_f64_op) ? guard_f64_exact_53(*this, lhs, slow_f)
                                                 : emit_guard_maybe_f64_operand(lhs, slow_f);
        uint16_t fb = (bop == 11 && !has_f64_op) ? guard_f64_exact_53(*this, rhs, slow_f)
                                                 : emit_guard_maybe_f64_operand(rhs, slow_f);
        if (bop == 11) mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), slow_f, cur_line);
        MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64
                   : (bop == 5) ? MachOp::MulF64 : MachOp::DivF64;
        emit_ssa_rec((bop == 0) ? SsaOp::AddF64 : (bop == 10) ? SsaOp::SubF64
                   : (bop == 5) ? SsaOp::MulF64 : SsaOp::DivF64, ValType::Float64);
        ++unit.fast_ops;
        return join_maybe_f64(mp.bin_f64(mop, fa, fb, cur_line), slow_f, call_cold_binop);
    }

    const bool is_i64_bop = (bop == 0 || bop == 1 || bop == 2 || bop == 3 || bop == 5 ||
                             bop == 6 || bop == 7 || bop == 9 || bop == 10 || bop == 12);
    const bool cold_cl = (bop == 0 || bop == 10 || bop == 5) && raw_op == BINARY_OP &&
        unit.code_obj && reinterpret_cast<PyCodeObject*>(unit.code_obj)->co_nfreevars > 0 &&
        ((lhs.kind == BKind::PyObj && !lhs.exact_tp && !lhs.borrowed) ||
         (rhs.kind == BKind::PyObj && !rhs.exact_tp && !rhs.borrowed));
    if (is_i64_bop && !cold_cl && can_guard_idx(lhs) && can_guard_idx(rhs) &&
        (lhs.is_i64_like() || rhs.is_i64_like() ||
         (lhs.exact_tp == &PyLong_Type && rhs.exact_tp == &PyLong_Type) ||
         (!can_bail() && (raw_op == BINARY_OP_ADD_INT || raw_op == BINARY_OP_SUBTRACT_INT ||
                          raw_op == BINARY_OP_MULTIPLY_INT)))) {
        uint16_t slow_i = mp.new_label();
        uint16_t ia = guard_i64_op(*this, lhs, slow_i), ib = guard_i64_op(*this, rhs, slow_i);
        uint16_t res_i = 0;
        I64Bound bd = I64Bound::Unknown;
        if (bop == 0 || bop == 10 || bop == 5) {
            if (wrap_mod64) {
                MachOp wm = (bop == 0) ? MachOp::AddI64
                          : (bop == 10) ? MachOp::SubI64 : MachOp::MulI64;
                res_i = mp.bin_i64(wm, ia, ib, cur_line);
            } else {
                res_i = mp.new_vreg(false);
                MachOp mop = (bop == 0) ? MachOp::AddI64Ovf
                           : (bop == 10) ? MachOp::SubI64Ovf : MachOp::MulI64Ovf;
                mp.emit({.op = mop, .dst = res_i, .lhs = ia, .rhs = ib, .target_label = slow_i,
                         .py_line = cur_line});
            }
        } else {
            res_i = emit_i64_alu(ia, ib, slow_i, slow_i, slow_i, bd);
        }
        ++unit.fast_ops;
        if ((bop == 0 || bop == 10) &&
            ((lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && rhs.has_ci) ||
             (rhs.kind == BKind::PyObj && lhs.kind == BKind::Scalar && lhs.has_ci))) {
            return join_boxed_obj(box_val(BVal::make_i64(res_i)), slow_i, call_cold_binop,
                                  &PyLong_Type);
        }
        return join_guarded_i64(*this, res_i, slow_i, call_cold_binop, bd);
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
    if (can_bail() && idx <= 5 && force_bool && raw_op == COMPARE_OP_FLOAT &&
        (lhs.kind == BKind::Scalar || lhs.kind == BKind::PyObj) &&
        (rhs.kind == BKind::Scalar || rhs.kind == BKind::PyObj)) {
        lhs = BVal::make_f64(to_f64_ic_safe(lhs));
        rhs = BVal::make_f64(to_f64_ic_safe(rhs));
    }
    auto richcmp_bool = [&](bool cold) {
        if (!no_observable_mutations) seen_side_effect = true;
        uint16_t lo = cold ? box_cold(*this, lhs) : box_val(lhs);
        uint16_t ro = cold ? box_cold(*this, rhs) : box_val(rhs);
        return call_rt_nonneg(&v16_rt_richcmp, "v16_rt_richcmp",
                              {lo, ro, mp.imm_i64(idx, cur_line)}, cold);
    };
    if (idx <= 5 && lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
        const bool is_f = (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64);
        if (is_f && ((lhs.vt != ValType::Float64 && !is_i64_exact_53(lhs)) ||
                     (rhs.vt != ValType::Float64 && !is_i64_exact_53(rhs)))) {
            uint16_t slow_sc = mp.new_label();
            uint16_t fa = guard_f64_exact_53(*this, lhs, slow_sc);
            uint16_t fb = guard_f64_exact_53(*this, rhs, slow_sc);
            emit_ssa_rec(SsaOp::CmpF64, ValType::Bool); ++unit.fast_ops;
            return BVal::make_bool(join_vreg(false, cmp_f64(kCc[idx], fa, fb), slow_sc,
                                             [&] { return richcmp_bool(true); }));
        }
        uint16_t d = is_f ? cmp_f64(kCc[idx], to_f64(lhs), to_f64(rhs))
                          : cmp_i64(kCc[idx], lhs.vreg, rhs.vreg);
        emit_ssa_rec(is_f ? SsaOp::CmpF64 : SsaOp::CmpI64, ValType::Bool);
        ++unit.fast_ops;
        return BVal::make_bool(d);
    }
    const auto is_f64_cmp_cand = [](const BVal& v) noexcept {
        return v.kind == BKind::Scalar || v.kind == BKind::GuardedScalar ||
               (v.kind == BKind::PyObj &&
                (!v.exact_tp || v.exact_tp == &PyFloat_Type || v.exact_tp == &PyLong_Type));
    };
    if (idx <= 5 && force_bool && is_f64_cmp_cand(lhs) && is_f64_cmp_cand(rhs) &&
        (lhs.is_guarded_f64() || rhs.is_guarded_f64() ||
         (!can_bail() && raw_op == COMPARE_OP_FLOAT) ||
         (lhs.kind == BKind::Scalar && lhs.vt == ValType::Float64) ||
         (rhs.kind == BKind::Scalar && rhs.vt == ValType::Float64) ||
         lhs.exact_tp == &PyFloat_Type || rhs.exact_tp == &PyFloat_Type)) {
        uint16_t slow_fc = mp.new_label();
        uint16_t fa = guard_f64_exact_53(*this, lhs, slow_fc);
        uint16_t fb = guard_f64_exact_53(*this, rhs, slow_fc);
        emit_ssa_rec(SsaOp::CmpF64, ValType::Bool); ++unit.fast_ops;
        return BVal::make_bool(join_vreg(false, cmp_f64(kCc[idx], fa, fb), slow_fc,
                                         [&] { return richcmp_bool(true); }));
    }
    if (idx <= 5 && force_bool && can_guard_idx(lhs) && can_guard_idx(rhs) &&
        (lhs.is_i64_like() || rhs.is_i64_like() || (!can_bail() && raw_op == COMPARE_OP_INT) ||
         lhs.exact_tp == &PyLong_Type || rhs.exact_tp == &PyLong_Type)) {
        uint16_t slow_c = mp.new_label();
        uint16_t la = guard_i64_op(*this, lhs, slow_c), rb = guard_i64_op(*this, rhs, slow_c);
        emit_ssa_rec(SsaOp::CmpI64, ValType::Bool); ++unit.fast_ops;
        return BVal::make_bool(join_vreg(false, cmp_i64(kCc[idx], la, rb), slow_c,
                                         [&] { return richcmp_bool(true); }));
    }
    if ((idx == 2 || idx == 3) && force_bool) {
        PyObject* kc = (lhs.known_const && PyUnicode_CheckExact(lhs.known_const) &&
                        PyUnicode_GET_LENGTH(lhs.known_const) == 1)
            ? lhs.known_const
            : ((rhs.known_const && PyUnicode_CheckExact(rhs.known_const) &&
                PyUnicode_GET_LENGTH(rhs.known_const) == 1)
                   ? rhs.known_const : nullptr);
        if (kc) {
            const BVal& oth = (kc == lhs.known_const) ? rhs : lhs;
            const int64_t c0 = int64_t(PyUnicode_READ_CHAR(kc, 0));
            const int64_t is_ne = (idx == 3) ? 1 : 0;
            ++unit.fast_ops;
            uint16_t r = call_rt_nonneg(&v16_op_str_eq_c1, "v16_op_str_eq_c1",
                {box_val(oth), const_pyobj(kc, "c1"), mp.imm_i64(c0, cur_line),
                 mp.imm_i64(is_ne, cur_line)});
            return BVal::make_bool(r);
        }
    }
    if (!force_bool) {
        if (!no_observable_mutations) seen_side_effect = true;
        return BVal::make_obj(keep_in_nursery(call_rt_nz(&v16_rt_richcmp_obj, "v16_rt_richcmp_obj",
                       {box_val(lhs), box_val(rhs), mp.imm_i64(idx, cur_line)})));
    }
    return BVal::make_bool(richcmp_bool(false));
}

bool MixedSsaCompiler::eval_store_subscr(const BVal& cont, const BVal& sub, const BVal& val,
                                         uint8_t raw_op, int depth) {
    if (!no_observable_mutations) seen_side_effect = true;
    if (has_proven_all_f64_lists && !(cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type &&
          sub.kind == BKind::Scalar && (sub.vt == ValType::Int64 || sub.vt == ValType::Bool) &&
          val.kind == BKind::Scalar && val.vt == ValType::Float64)) {
        retry_without_proven_list_f64 = true;
        return false;
    }
    if (const auto ad = peek_array_descr(cont); ad.descr && can_guard_idx(sub)) {
        const bool v_f64_ok = ad.is_float &&
            (val.kind == BKind::Scalar || val.kind == BKind::GuardedScalar ||
             (val.kind == BKind::PyObj &&
              (!val.exact_tp || val.exact_tp == &PyFloat_Type || val.exact_tp == &PyLong_Type)));
        if (v_f64_ok || (!ad.is_float && can_guard_idx(val))) {
            uint16_t slow_a = mp.new_label(), done_a = mp.new_label();
            uint16_t ptr = emit_array_elem_ptr(*this, cont.vreg, guard_i64_op(*this, sub, slow_a),
                                               ad, slow_a);
            if (ad.is_float) {
                uint16_t fv;
                if (val.kind == BKind::PyObj && val.exact_tp == &PyLong_Type) {
                    uint16_t iv = emit_try_unbox_1digit_i64(val.vreg, slow_a);
                    fv = mp.new_vreg(true);
                    mp.emit({.op = MachOp::CvtI64ToF64, .dst = fv, .lhs = iv, .py_line = cur_line});
                } else {
                    fv = emit_guard_maybe_f64_operand(val, slow_a);
                }
                mp.emit({.op = (ad.shift == 3) ? MachOp::StoreF64 : MachOp::StoreF64AsF32,
                         .lhs = ptr, .rhs = fv, .py_line = cur_line});
                emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown);
            } else {
                uint16_t iv = guard_i64_op(*this, val, slow_a);
                if (ad.is_u64) {
                    mp.br_cmp_imm(CondCode::Lt, iv, 0, slow_a, cur_line);
                } else if (ad.shift < 3) {
                    mp.br_cmp(CondCode::Lt, iv, mp.imm_i64(ad.min_i64, cur_line), slow_a, cur_line);
                    mp.br_cmp(CondCode::Gt, iv, mp.imm_i64(ad.max_i64, cur_line), slow_a, cur_line);
                }
                MachOp sop = (ad.shift == 0) ? MachOp::StoreU8
                           : (ad.shift == 1) ? MachOp::StoreI16
                           : (ad.shift == 2) ? MachOp::StoreI32 : MachOp::StoreI64;
                mp.emit({.op = sop, .lhs = ptr, .rhs = iv, .py_line = cur_line});
            }
            ++unit.fast_ops;
            mp.jmp(done_a, cur_line);
            mp.mark(slow_a, cur_line);
            (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                             {cont.vreg, box_val(sub), box_val(val)}, true);
            mp.mark(done_a, cur_line);
            return true;
        }
    }
    BVal dummy_ret;
    if (cont.kind == BKind::PyObj &&
        try_inline_dunder(cont.exact_tp, "__setitem__", {cont, sub, val}, depth, dummy_ret)) {
        return true;
    }
    const bool is_f64_store =
        (val.kind == BKind::Scalar && val.vt == ValType::Float64) || val.is_guarded_f64();
    if (cont.kind == BKind::PyObj && (!cont.exact_tp || cont.exact_tp == &PyList_Type) &&
        (cont.exact_tp == &PyList_Type || raw_op == STORE_SUBSCR_LIST_INT) && can_guard_idx(sub)) {
        uint16_t fallback_s = mp.new_label(), s_done = mp.new_label();
        emit_guard_type(cont.vreg, &PyList_Type, fallback_s, "PyList_Type");
        uint16_t idx = emit_checked_seq_index(cont.vreg, guard_i64_op(*this, sub, fallback_s),
                                              fallback_s);
        uint16_t slot_p = emit_list_slot_ptr(cont.vreg, idx);
        uint16_t old_o = mp.ld_i64(slot_p, 0, cur_line);
        if (is_f64_store) {
            if (val.is_guarded_f64()) br_nz(val.aux_v1, fallback_s);
            uint16_t slow_s = mp.new_label();
            emit_guard_type(old_o, &PyFloat_Type, slow_s, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(old_o, slow_s);
            mp.st_f64(old_o, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown); ++unit.fast_ops;
            mp.jmp(s_done, cur_line);
            mp.mark(slow_s, cur_line);
            (void)call_rt_nz(&v16_rt_list_store_f64_slow, "v16_rt_list_store_f64_slow",
                             {cont.vreg, idx, bitcast_f64_i64(val.vreg)}, true);
        } else {
            uint16_t nv_o;
            if (val.known_const == Py_None ||
                (val.kind == BKind::Scalar && val.vt == ValType::Bool)) {
                nv_o = (val.known_const == Py_None) ? const_pyobj(Py_None, "None")
                    : (val.has_ci ? const_pyobj(val.ci ? Py_True : Py_False, "b") : box_val(val));
            } else if (val.is_i64_like()) {
                if (val.is_guarded_i64()) br_nz(val.aux_v1, fallback_s);
                if (val.has_ci && val.ci >= rt::SMALL_INT_MIN && val.ci <= rt::SMALL_INT_MAX) {
                    nv_o = const_pyobj(rt::fast_small_int_table()[val.ci - rt::SMALL_INT_MIN],
                                       "small_int");
                } else {
                    uint16_t adj = mp.add_imm(val.vreg, int32_t(-rt::SMALL_INT_MIN), cur_line);
                    mp.br_cmp(CondCode::Uge, adj, mp.imm_i64(rt::SMALL_INT_COUNT, cur_line),
                              fallback_s, cur_line);
                    uint16_t tbl = ld_cp_ptr(rt::fast_small_int_table(), "small_int_tbl");
                    uint16_t off = mp.bin_i64(MachOp::ShlI64, adj, mp.imm_i64(3, cur_line),
                                              cur_line);
                    nv_o = mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl, off, cur_line), 0, cur_line);
                }
            } else {
                nv_o = emit_inline_incref(box_val(val));
            }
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
    if (cont.kind == BKind::PyObj && can_guard_idx(sub) && can_guard_idx(val) &&
        (cont.exact_tp == &PyByteArray_Type ||
         (!cont.exact_tp && raw_op == STORE_SUBSCR && sub.kind == BKind::Scalar &&
          val.kind == BKind::Scalar))) {
        uint16_t slow_ba = mp.new_label(), ba_done = mp.new_label();
        emit_guard_type(cont.vreg, &PyByteArray_Type, slow_ba, "PyByteArray_Type");
        uint16_t idx = emit_checked_seq_index(cont.vreg, guard_i64_op(*this, sub, slow_ba),
                                              slow_ba);
        uint16_t iv = guard_i64_op(*this, val, slow_ba);
        if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool))
            mp.br_cmp(CondCode::Ugt, iv, mp.imm_i64(255, cur_line), slow_ba, cur_line);
        uint16_t base = mp.ld_i64(cont.vreg, abi::PYBYTEARRAY_START_OFF, cur_line);
        mp.emit({.op = MachOp::StoreU8, .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line),
                 .rhs = iv, .py_line = cur_line});
        ++unit.fast_ops; mp.jmp(ba_done, cur_line); mp.mark(slow_ba, cur_line);
        (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                         {cont.vreg, box_val(sub), box_val(val)}, true);
        mp.mark(ba_done, cur_line);
        return true;
    }
    if (cont.kind == BKind::PyObj &&
        (cont.exact_tp == &PyDict_Type || raw_op == STORE_SUBSCR_DICT)) {
        ++unit.fast_ops;
        (void)call_rt_nz(&v16_op_dict_setitem, "v16_op_dict_setitem",
                         {cont.vreg, box_val(sub), box_val(val)});
        return true;
    }
    ++unit.generic_fallback_ops;
    (void)call_rt_nz(&v16_rt_store_subscr, "v16_rt_store_subscr",
                     {box_val(cont), box_val(sub), box_val(val)});
    return true;
}

} // namespace v16::detail
