#include "mixed_compiler.hpp"

namespace fulmen::pyjit {
namespace detail {

struct MixedSsaCompiler {
    PyFunctionObject* root_fn = nullptr;
    PyCodeObject* root_co = nullptr;
    CompiledPyUnit& unit;
    MachProgram mp;
    bool force_box_joins = false;
    bool allow_sroa = true;
    bool retry_with_boxed_joins = false;
    bool retry_without_sroa = false;

    uint16_t v_args = kInvalidVReg, v_nargs = kInvalidVReg, v_ctx = kInvalidVReg, v_bail = kInvalidVReg;
    uint16_t v_ref_mark = kInvalidVReg;
    uint16_t lbl_prologue_hook = 0;
    FrameSlot ok_slot;
    FrameSlot vc_slot;
    FrameSlot pyslot_arr;
    bool used_py_nursery = false;
    bool seen_side_effect = false;
    int num_pyslots = 0;

    uint16_t lbl_bail_type = 0, lbl_bail_ovf = 0, lbl_raise_div0 = 0, lbl_callee_exc = 0;
    uint32_t cur_line = 1;
    std::vector<VirtualObjState> sroa_objs;

    MixedSsaCompiler(PyFunctionObject* fn, PyCodeObject* co, CompiledPyUnit& u, bool box_joins, bool en_sroa = true)
        : root_fn(fn), root_co(co), unit(u), force_box_joins(box_joins), allow_sroa(en_sroa) {
        ok_slot = mp.alloc_slot(8);
        vc_slot = mp.alloc_vectorcall_staging(8);
        pyslot_arr = mp.begin_slot_array();
    }

    int alloc_pyslot() {
        const int idx = int(mp.push_slot_array(pyslot_arr));
        num_pyslots = int(pyslot_arr.count_qwords());
        return idx;
    }

    uint16_t emit_ssa_rec(SsaOp op, ValType vt, uint16_t lhs = 0xFFFF, uint16_t rhs = 0xFFFF) {
        uint16_t id = uint16_t(unit.ssa_insts.size());
        FlatSsaInst s{.op = op, .type = vt, .dst = id, .lhs = lhs, .rhs = rhs, .py_line = cur_line};
        unit.ssa_insts.push_back(s);
        if (unit.ssa_dump.size() < 256) unit.ssa_dump.push_back(fmt_ssa(id, s));
        return id;
    }

    PyObject* keep_py_ref(PyObject* o) {
        if (o) { Py_INCREF(o); unit.owned_py_refs.push_back(o); }
        return o;
    }

    uint16_t const_pyobj(PyObject* o, const char* label = "pyobj") {
        keep_py_ref(o);
        return mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(o), label), cur_line);
    }

    uint16_t keep_in_nursery(uint16_t py_v) {
        used_py_nursery = true;
        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_ref_keep),
                           "fulmen_rt_ref_keep", {py_v}, cur_line);
    }

    uint16_t emit_inline_incref(uint16_t py_v) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t skip_inc = mp.new_label();
        mp.emit({.op = MachOp::BranchZero, .lhs = py_v, .target_label = skip_inc, .py_line = cur_line});
        uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, skip_inc, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v, .rhs = mp.add_imm(rc32, 1, cur_line), .imm32 = 0, .py_line = cur_line});
        mp.mark(skip_inc, cur_line);
        return py_v;
#else
        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_incref), "fulmen_rt_incref", {py_v}, cur_line);
#endif
    }

    void emit_branch_if_refcnt_not_one(uint16_t py_v, uint16_t slow_lbl) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, rc32, 1, slow_lbl, cur_line);
#else
        (void)py_v;
        mp.jmp(slow_lbl, cur_line);
#endif
    }

    void emit_cold_raise_void(void* fn_ptr, const char* sym, uint16_t err_lbl) {
        uint16_t ok_lbl = mp.new_label();
        mp.jmp(ok_lbl, cur_line);
        mp.mark(err_lbl, cur_line);
        emit_c_call(mp, MachOp::CallConstPtrI64, fn_ptr, sym, {}, cur_line, true);
        mp.jmp(lbl_callee_exc, cur_line);
        mp.mark(ok_lbl, cur_line);
    }

    // Inline CPython 3.15+ Py_DECREF for statement-discarded (`POP_TOP`) owned returns:
    // checks 32-bit sign bit for immortal objects (`>= 2**31`), decrements `ob_refcnt`
    // in 4 scalar instructions, and calls `_Py_Dealloc` only on the cold `0` edge.
    void emit_inline_decref(uint16_t py_v) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t done_lbl = mp.new_label();
        uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, done_lbl, cur_line);
        uint16_t dec = mp.add_imm(rc32, -1, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v, .rhs = dec, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, dec, 0, done_lbl, cur_line);
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&_Py_Dealloc),
                    "_Py_Dealloc", {py_v}, cur_line, true);
        mp.mark(done_lbl, cur_line);
#else
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_decref),
                    "fulmen_rt_decref", {py_v}, cur_line);
#endif
    }

    void store_pyslot(int slot_idx, uint16_t py_v) {
        uint16_t addr = mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line);
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_store_pyslot),
                    "fulmen_rt_store_pyslot", {addr, py_v}, cur_line);
    }

    void move_pyslot(int slot_idx, uint16_t owned_py_v) {
        uint16_t addr = mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line);
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_move_pyslot),
                    "fulmen_rt_move_pyslot", {addr, owned_py_v}, cur_line);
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

    uint16_t load_pyslot(int slot_idx) {
        uint16_t addr = mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line);
        return mp.ld_i64(addr, 0, cur_line);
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
                if (v.has_ci && v.ci >= 0 && v.ci <= 256)
                    return const_pyobj(rt::small_int_table()[v.ci], "small_int");
                emit_ssa_rec(SsaOp::BoxInt64, ValType::PyObj);
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_box_i64),
                                         "fulmen_rt_box_i64", {v.vreg}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                return nursery ? keep_in_nursery(r) : r;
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
                boxed[i] = box_val_impl(el, true);
            }
            uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
            for (uint8_t i = 0; i < v.agg_n; ++i) mp.st_i64(stg, int32_t(i * 8), boxed[i], cur_line);
            uint16_t t = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_build_tuple),
                                     "fulmen_rt_build_tuple", {stg, mp.imm_i64(v.agg_n, cur_line)}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = t, .target_label = lbl_callee_exc, .py_line = cur_line});
            return nursery ? keep_in_nursery(t) : t;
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
            uint16_t inst = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_new_heap_instance),
                                        "fulmen_rt_new_heap_instance", {tp_v, nm_ptr, stg, mp.imm_i64(st.schema.num_fields, cur_line)}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = inst, .target_label = lbl_callee_exc, .py_line = cur_line});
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
        uint16_t py = box_val(v);
        return emit_unbox_f64(mp, py, ok_slot, lbl_bail_type, cur_line, true);
    }

    uint16_t to_i64(const BVal& v) {
        if (v.kind == BKind::Scalar && (v.vt == ValType::Int64 || v.vt == ValType::Bool)) return v.vreg;
        uint16_t py = box_val(v);
        return emit_unbox_i64(mp, py, ok_slot, lbl_bail_type, cur_line);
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
        uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_truthy), "fulmen_rt_truthy", {py}, cur_line);
        mp.br_cmp_imm(CondCode::Lt, r, 0, lbl_callee_exc, cur_line);
        return r;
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

    BVal eval_binary_op(int oparg, const BVal& lhs, const BVal& rhs) {
        const int bop = (oparg >= 13 && oparg <= 25) ? (oparg - 13) : oparg;
        if (oparg == 26) {
            if (lhs.kind == BKind::VirtTuple && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 && rhs.has_ci) {
                int64_t idx = rhs.ci < 0 ? (int64_t(lhs.agg_n) + rhs.ci) : rhs.ci;
                if (idx >= 0 && idx < lhs.agg_n) {
                    ValType vt = lhs.agg_vt[size_t(idx)];
                    BVal r; r.kind = (vt == ValType::PyObj) ? BKind::PyObj : BKind::Scalar;
                    r.vt = vt; r.vreg = lhs.agg_v[size_t(idx)];
                    return r;
                }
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
            if (lhs.kind == BKind::PyObj && rhs.kind == BKind::Scalar && rhs.vt == ValType::Int64 &&
                (lhs.exact_tp == &PyList_Type || lhs.elem_vt == ValType::Float64 || lhs.elem_vt == ValType::Int64)) {
                uint16_t slow_sub = mp.new_label(), sub_done = mp.new_label();
                uint16_t tp = mp.ld_i64(lhs.vreg, 8, cur_line);
                mp.br_cmp(CondCode::Ne, tp, mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type"), cur_line), slow_sub, cur_line);
                uint16_t sz = mp.ld_i64(lhs.vreg, 16, cur_line);
                uint16_t idx = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovReg, .dst = idx, .lhs = rhs.vreg, .py_line = cur_line});
                uint16_t nonneg = mp.new_label();
                mp.br_cmp_imm(CondCode::Ge, idx, 0, nonneg, cur_line);
                mp.emit({.op = MachOp::MovReg, .dst = idx, .lhs = mp.bin_i64(MachOp::AddI64, idx, sz, cur_line), .py_line = cur_line});
                mp.mark(nonneg, cur_line);
                mp.br_cmp_imm(CondCode::Lt, idx, 0, slow_sub, cur_line);
                mp.br_cmp(CondCode::Ge, idx, sz, slow_sub, cur_line);
                uint16_t items = mp.ld_i64(lhs.vreg, 24, cur_line);
                uint16_t raw_it = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);

                if (lhs.elem_vt == ValType::Float64) {
                    emit_ssa_rec(SsaOp::LoadArrayF64, ValType::Float64);
                    uint16_t fv = mp.new_vreg(true);
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
                    uint16_t chk = mp.new_label();
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(raw_it, 8, cur_line), mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), cur_line), chk, cur_line);
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = mp.ld_f64(raw_it, 16, cur_line), .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(chk, cur_line);
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = emit_unbox_f64(mp, raw_it, ok_slot, lbl_bail_type, cur_line, true), .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(slow_sub, cur_line);
                    uint16_t sr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_subscr), "fulmen_rt_subscr", {lhs.vreg, box_val(rhs)}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = sr, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.emit({.op = MachOp::MovF64, .dst = fv, .lhs = emit_unbox_f64(mp, keep_in_nursery(sr), ok_slot, lbl_bail_type, cur_line, true), .py_line = cur_line});
                    mp.mark(sub_done, cur_line);
                    return BVal::make_f64(fv);
                }
                if (lhs.elem_vt == ValType::Int64) {
                    uint16_t iv = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = iv, .lhs = emit_unbox_i64(mp, raw_it, ok_slot, lbl_bail_type, cur_line), .py_line = cur_line});
                    mp.jmp(sub_done, cur_line);
                    mp.mark(slow_sub, cur_line);
                    uint16_t sr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_subscr), "fulmen_rt_subscr", {lhs.vreg, box_val(rhs)}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = sr, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.emit({.op = MachOp::MovReg, .dst = iv, .lhs = emit_unbox_i64(mp, keep_in_nursery(sr), ok_slot, lbl_bail_type, cur_line), .py_line = cur_line});
                    mp.mark(sub_done, cur_line);
                    return BVal::make_i64(iv);
                }
                uint16_t out_o = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(emit_inline_incref(raw_it)), .py_line = cur_line});
                mp.jmp(sub_done, cur_line);
                mp.mark(slow_sub, cur_line);
                uint16_t sr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_subscr), "fulmen_rt_subscr", {lhs.vreg, box_val(rhs)}, cur_line, true);
                mp.emit({.op = MachOp::BranchZero, .lhs = sr, .target_label = lbl_callee_exc, .py_line = cur_line});
                mp.emit({.op = MachOp::MovReg, .dst = out_o, .lhs = keep_in_nursery(sr), .py_line = cur_line});
                mp.mark(sub_done, cur_line);
                return BVal::make_obj(out_o);
            }
            uint16_t lo = box_val(lhs), ro = box_val(rhs);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_subscr), "fulmen_rt_subscr", {lo, ro}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
            return BVal::make_obj(keep_in_nursery(r));
        }

        if (lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
            if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64 || bop == 11) {
                uint16_t fa = to_f64(lhs), fb = to_f64(rhs);
                if (bop == 0 || bop == 10 || bop == 5 || bop == 11) {
                    if (bop == 11) mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                    MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64 : (bop == 5) ? MachOp::MulF64 : MachOp::DivF64;
                    SsaOp sop = (bop == 0) ? SsaOp::AddF64 : (bop == 10) ? SsaOp::SubF64 : (bop == 5) ? SsaOp::MulF64 : SsaOp::DivF64;
                    emit_ssa_rec(sop, ValType::Float64);
                    return BVal::make_f64(mp.bin_f64(mop, fa, fb, cur_line));
                }
                if (bop == 8 && !seen_side_effect) {
                    if ((rhs.has_cf && rhs.cf == 2.0) || (rhs.has_ci && rhs.ci == 2))
                        return BVal::make_f64(mp.bin_f64(MachOp::MulF64, fa, fa, cur_line));
                    if (rhs.has_cf && rhs.cf == 0.5) {
                        mp.br_fcmp(CondCode::Lt, fa, mp.imm_f64(0.0, cur_line), lbl_bail_type, cur_line);
                        uint16_t d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::SqrtF64, .dst = d, .lhs = fa, .py_line = cur_line});
                        emit_ssa_rec(SsaOp::SqrtF64, ValType::Float64);
                        return BVal::make_f64(d);
                    }
                    if (!rhs.has_ci) mp.br_fcmp(CondCode::Lt, fa, mp.imm_f64(0.0, cur_line), lbl_bail_type, cur_line);
                    uint16_t z_ok = mp.new_label();
                    mp.br_fcmp(CondCode::Ne, fa, mp.imm_f64(0.0, cur_line), z_ok, cur_line);
                    mp.br_fcmp(CondCode::Lt, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                    mp.mark(z_ok, cur_line);
                    emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
                    return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(LibmId::Pow), "libm::pow", {fa, fb}, cur_line));
                }
                if (bop == 2) {
                    mp.br_fcmp(CondCode::Eq, fb, mp.imm_f64(0.0, cur_line), lbl_raise_div0, cur_line);
                    uint16_t q = mp.bin_f64(MachOp::DivF64, fa, fb, cur_line);
                    return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(LibmId::Floor), "libm::floor", {q}, cur_line));
                }
            } else {
                uint16_t ia = lhs.vreg, ib = rhs.vreg;
                if (bop == 0 || bop == 10 || bop == 5) {
                    uint16_t d = mp.new_vreg(false);
                    MachOp mop = (bop == 0) ? MachOp::AddI64Ovf : (bop == 10) ? MachOp::SubI64Ovf : MachOp::MulI64Ovf;
                    SsaOp sop = (bop == 0) ? SsaOp::AddI64 : (bop == 10) ? SsaOp::SubI64 : SsaOp::MulI64;
                    mp.emit({.op = mop, .dst = d, .lhs = ia, .rhs = ib, .target_label = lbl_bail_ovf, .py_line = cur_line});
                    emit_ssa_rec(sop, ValType::Int64);
                    return BVal::make_i64(d);
                }
                if (bop == 2 || bop == 6) {
                    mp.emit({.op = MachOp::BranchZero, .lhs = ib, .target_label = lbl_raise_div0, .py_line = cur_line});
                    if (bop == 2) {
                        uint16_t nm1 = mp.new_label(), nc = mp.new_vreg(false);
                        mp.br_cmp_imm(CondCode::Ne, ib, -1, nm1, cur_line);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = nc, .lhs = mp.imm_i64(0, cur_line), .rhs = ia, .target_label = lbl_bail_ovf, .py_line = cur_line});
                        mp.mark(nm1, cur_line);
                    }
                    void* fp = (bop == 2) ? reinterpret_cast<void*>(&fulmen_rt_floordiv_i64) : reinterpret_cast<void*>(&fulmen_rt_mod_i64);
                    emit_ssa_rec((bop == 2) ? SsaOp::FloorDivI64 : SsaOp::ModI64, ValType::Int64);
                    return BVal::make_i64(emit_c_call(mp, MachOp::CallConstPtrI64, fp, (bop == 2) ? "fulmen_rt_floordiv_i64" : "fulmen_rt_mod_i64", {ia, ib}, cur_line));
                }
                const bool both_bool = (lhs.vt == ValType::Bool && rhs.vt == ValType::Bool);
                if (bop == 1) {
                    emit_ssa_rec(SsaOp::BitAndI64, both_bool ? ValType::Bool : ValType::Int64);
                    uint16_t r = mp.bin_i64(MachOp::AndI64, ia, ib, cur_line);
                    return both_bool ? BVal::make_bool(r) : BVal::make_i64(r);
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
                    emit_cold_raise_void(reinterpret_cast<void*>(&fulmen_rt_raise_neg_shift), "fulmen_rt_raise_neg_shift", neg_sh);
                    uint16_t cap = mp.new_label(), sh = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = sh, .lhs = ib, .py_line = cur_line});
                    mp.br_cmp_imm(CondCode::Lt, sh, 63, cap, cur_line);
                    mp.emit({.op = MachOp::MovImm64, .dst = sh, .imm64 = 63, .py_line = cur_line});
                    mp.mark(cap, cur_line);
                    emit_ssa_rec(SsaOp::SarI64, ValType::Int64);
                    return BVal::make_i64(mp.bin_i64(MachOp::SarI64, ia, sh, cur_line));
                }
                if (bop == 3 && rhs.has_ci && rhs.ci >= 0 && rhs.ci <= 30) {
                    uint16_t d = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MulI64Ovf, .dst = d, .lhs = ia, .rhs = mp.imm_i64(1LL << rhs.ci, cur_line), .target_label = lbl_bail_ovf, .py_line = cur_line});
                    return BVal::make_i64(d);
                }
            }
        }

        uint16_t lo = box_val(lhs), ro = box_val(rhs);
        uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_binop),
                                 "fulmen_rt_binop", {mp.imm_i64(oparg, cur_line), lo, ro}, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
        return BVal::make_obj(keep_in_nursery(r));
    }

    BVal eval_compare_op(int oparg, const BVal& lhs, const BVal& rhs) {
        static constexpr CondCode kCc[6] = {CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
        const int idx = (oparg >> 5) & 7;
        const bool force_bool = (oparg & 16) != 0;
        if (idx <= 5 && lhs.kind == BKind::Scalar && rhs.kind == BKind::Scalar) {
            uint16_t d = mp.new_vreg(false);
            if (lhs.vt == ValType::Float64 || rhs.vt == ValType::Float64) {
                mp.emit({.op = MachOp::CmpF64, .cond = kCc[idx], .dst = d, .lhs = to_f64(lhs), .rhs = to_f64(rhs), .py_line = cur_line});
                emit_ssa_rec(SsaOp::CmpF64, ValType::Bool);
            } else {
                mp.emit({.op = MachOp::CmpI64, .cond = kCc[idx], .dst = d, .lhs = lhs.vreg, .rhs = rhs.vreg, .py_line = cur_line});
                emit_ssa_rec(SsaOp::CmpI64, ValType::Bool);
            }
            return BVal::make_bool(d);
        }
        uint16_t lo = box_val(lhs), ro = box_val(rhs);
        if (!force_bool) {
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_richcmp_obj),
                                     "fulmen_rt_richcmp_obj", {lo, ro, mp.imm_i64(idx, cur_line)}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
            return BVal::make_obj(keep_in_nursery(r));
        }
        uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_richcmp),
                                 "fulmen_rt_richcmp", {lo, ro, mp.imm_i64(idx, cur_line)}, cur_line);
        mp.br_cmp_imm(CondCode::Lt, r, 0, lbl_callee_exc, cur_line);
        return BVal::make_bool(r);
    }

    BVal eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op, const _Py_CODEUNIT* cache_ptr) {
        if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
            const auto& st = sroa_objs[size_t(obj.sroa_id)];
            int fidx = st.schema.index_of(attr_name);
            if (fidx >= 0 && st.init[size_t(fidx)]) return st.fields[size_t(fidx)];
        }

        uint16_t py_o = box_val(obj);
        rt::IcAttrHint ic = rt::read_ic_attr(raw_op, cache_ptr);
        PyTypeObject* tp = obj.exact_tp;
        AttrLayout lay = tp ? resolve_attr_offset(tp, attr_name) : AttrLayout{};
        uint32_t exp_ver = ic.valid ? ic.tp_ver : ((tp && tp->tp_version_tag) ? tp->tp_version_tag : 0u);

        if (exp_ver != 0 && (ic.valid || lay.found)) {
            ValType unbox_vt = ValType::Unknown;
            if (tp) {
                AttrHint ah = infer_class_attr_hint(tp, attr_name);
                if (ah.vt == ValType::Float64 || ah.vt == ValType::Int64) unbox_vt = ah.vt;
                else if (!seen_side_effect && obj.sample_inst && Py_TYPE(obj.sample_inst) == tp && lay.found) {
                    if (PyObject* fv = peek_live_attr_value(obj.sample_inst, lay); fv && PyFloat_CheckExact(fv))
                        unbox_vt = ValType::Float64;
                }
            }

            const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
            uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label();
            uint16_t otp = mp.ld_i64(py_o, 8, cur_line);
            uint16_t ver = mp.new_vreg(false);
            mp.emit({.op = MachOp::LoadU32, .dst = ver, .lhs = otp, .imm32 = rt::kTpVersionOff, .py_line = cur_line});
            mp.br_cmp_imm(CondCode::Ne, ver, int32_t(exp_ver), slow_lbl, cur_line);

            uint16_t loaded = mp.new_vreg(false);
            if (is_slot) {
                int32_t off = ic.valid ? ic.byte_offset : lay.offset;
                uint16_t fv = mp.ld_i64(py_o, off, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = fv, .target_label = slow_lbl, .py_line = cur_line});
                if (unbox_vt == ValType::Unknown) fv = keep_in_nursery(emit_inline_incref(fv));
                mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = fv, .py_line = cur_line});
            } else {
                uint16_t bsz = tp ? mp.imm_i64(tp->tp_basicsize, cur_line) : mp.ld_i64(otp, 32, cur_line);
                uint16_t vbase = mp.bin_i64(MachOp::AddI64, py_o, bsz, cur_line);
                uint16_t valid_b = mp.new_vreg(false);
                mp.emit({.op = MachOp::LoadU8, .dst = valid_b, .lhs = vbase, .imm32 = 3, .py_line = cur_line});
                mp.emit({.op = MachOp::BranchZero, .lhs = valid_b, .target_label = slow_lbl, .py_line = cur_line});
                int32_t byte_off = ic.valid ? ic.byte_offset : lay.offset;
                uint16_t fv = mp.ld_i64(py_o, byte_off, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = fv, .target_label = slow_lbl, .py_line = cur_line});
                if (unbox_vt == ValType::Unknown) fv = keep_in_nursery(emit_inline_incref(fv));
                mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = fv, .py_line = cur_line});
            }
            mp.jmp(done_lbl, cur_line);

            mp.mark(slow_lbl, cur_line);
            uint16_t nm_v = const_pyobj(attr_name, "attr");
            uint16_t gr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_getattr), "fulmen_rt_getattr", {py_o, nm_v}, cur_line, true);
            mp.emit({.op = MachOp::BranchZero, .lhs = gr, .target_label = lbl_callee_exc, .py_line = cur_line});
            mp.emit({.op = MachOp::MovReg, .dst = loaded, .lhs = keep_in_nursery(gr), .py_line = cur_line});
            mp.mark(done_lbl, cur_line);

            if (unbox_vt == ValType::Float64)
                return BVal::make_f64(emit_unbox_f64(mp, loaded, ok_slot, lbl_bail_type, cur_line, true));
            if (unbox_vt == ValType::Int64)
                return BVal::make_i64(emit_unbox_i64(mp, loaded, ok_slot, lbl_bail_type, cur_line));
            return BVal::make_obj(loaded);
        }

        uint16_t nm_v = const_pyobj(attr_name, "attr");
        uint16_t gr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_getattr), "fulmen_rt_getattr", {py_o, nm_v}, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = gr, .target_label = lbl_callee_exc, .py_line = cur_line});
        return BVal::make_obj(keep_in_nursery(gr));
    }

    void eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val, uint8_t raw_op, const _Py_CODEUNIT* cache_ptr) {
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
        if (exp_ver != 0 && val.kind == BKind::Scalar && val.vt == ValType::Float64 && (ic.valid || lay.found)) {
            const bool is_slot = ic.valid ? ic.is_slot : lay.is_slot;
            int32_t off = ic.valid ? ic.byte_offset : lay.offset;
            uint16_t slow_st = mp.new_label(), fallback_set = mp.new_label(), st_done = mp.new_label();
            uint16_t otp = mp.ld_i64(py_o, 8, cur_line);
            uint16_t ver = mp.new_vreg(false);
            mp.emit({.op = MachOp::LoadU32, .dst = ver, .lhs = otp, .imm32 = rt::kTpVersionOff, .py_line = cur_line});
            mp.br_cmp_imm(CondCode::Ne, ver, int32_t(exp_ver), fallback_set, cur_line);
            if (!is_slot) {
                uint16_t bsz = tp ? mp.imm_i64(tp->tp_basicsize, cur_line) : mp.ld_i64(otp, 32, cur_line);
                uint16_t vbase = mp.bin_i64(MachOp::AddI64, py_o, bsz, cur_line);
                uint16_t vb = mp.new_vreg(false);
                mp.emit({.op = MachOp::LoadU8, .dst = vb, .lhs = vbase, .imm32 = 3, .py_line = cur_line});
                mp.emit({.op = MachOp::BranchZero, .lhs = vb, .target_label = fallback_set, .py_line = cur_line});
            }
            uint16_t cur_f = mp.ld_i64(py_o, off, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = cur_f, .target_label = slow_st, .py_line = cur_line});
            mp.br_cmp(CondCode::Ne, mp.ld_i64(cur_f, 8, cur_line), mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), cur_line), slow_st, cur_line);
            emit_branch_if_refcnt_not_one(cur_f, slow_st);
            mp.st_f64(cur_f, 16, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreSlotFloatInplace, ValType::Unknown);
            mp.jmp(st_done, cur_line);

            mp.mark(slow_st, cur_line);
            uint16_t fbits = mp.new_vreg(false);
            mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = val.vreg, .py_line = cur_line});
            uint16_t ok1 = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_slot_store_f64_slow),
                                       "fulmen_rt_slot_store_f64_slow", {py_o, mp.imm_i64(off, cur_line), fbits}, cur_line, true);
            mp.emit({.op = MachOp::BranchZero, .lhs = ok1, .target_label = lbl_callee_exc, .py_line = cur_line});
            mp.jmp(st_done, cur_line);

            mp.mark(fallback_set, cur_line);
            uint16_t bv = box_val(val), nm_v = const_pyobj(attr_name, "attr");
            uint16_t ok2 = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_setattr), "fulmen_rt_setattr", {py_o, nm_v, bv}, cur_line, true);
            mp.emit({.op = MachOp::BranchZero, .lhs = ok2, .target_label = lbl_callee_exc, .py_line = cur_line});
            mp.mark(st_done, cur_line);
            return;
        }

        uint16_t bv = box_val(val), nm_v = const_pyobj(attr_name, "attr");
        uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_setattr), "fulmen_rt_setattr", {py_o, nm_v, bv}, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
    }

    static bool code_uses_frame_reflection(PyCodeObject* co) noexcept {
        if (!co || !co->co_names || !PyTuple_Check(co->co_names)) return false;
        bool has_dir_or_super = false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_names); ++i) {
            const char* s = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, i));
            if (!s) continue;
            if (!std::strcmp(s, "locals") || !std::strcmp(s, "globals") || !std::strcmp(s, "vars") ||
                !std::strcmp(s, "eval") || !std::strcmp(s, "exec") || !std::strcmp(s, "_getframe") ||
                !std::strcmp(s, "_caller") || !std::strcmp(s, "currentframe") || !std::strcmp(s, "stack") ||
                !std::strcmp(s, "f_back") || !std::strcmp(s, "f_locals") || !std::strcmp(s, "f_globals"))
                return true;
            if (!std::strcmp(s, "dir") || !std::strcmp(s, "super"))
                has_dir_or_super = true;
        }
        if (!has_dir_or_super) return false;
        bool prev_frame_zero_arg = false;
        bool uses_zero_arg = false;
        rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
            if (prev_frame_zero_arg && ins.base_op == CALL && ins.arg == 0) {
                uses_zero_arg = true;
                return false;
            }
            prev_frame_zero_arg = false;
            if (ins.base_op == LOAD_GLOBAL && (ins.arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                const char* s = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, ins.arg >> 1));
                if (s && (!std::strcmp(s, "dir") || !std::strcmp(s, "super")))
                    prev_frame_zero_arg = true;
            }
            return true;
        });
        return uses_zero_arg;
    }

    bool can_inline_callee(PyFunctionObject* fn, PyCodeObject* co, int depth) const noexcept {
        if (!fn || !co || depth >= 4 || fn->func_globals != root_fn->func_globals) return false;
        if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
        if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
        if (Py_SIZE(co) > 120 || code_uses_frame_reflection(co)) return false;
        return rt::for_each_bytecode(co, [](const rt::DecodedBc& ins) {
            const uint8_t b = ins.base_op;
            return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                     b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                     b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST ||
                     b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
        });
    }

    bool resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co, std::vector<BVal>& args) {
        const int exp = co->co_argcount;
        if (int(args.size()) == exp) return true;
        if (int(args.size()) > exp || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) return false;
        int ndef = int(PyTuple_GET_SIZE(fn->func_defaults)), min_a = exp - ndef;
        if (int(args.size()) < min_a) return false;
        for (int i = int(args.size()); i < exp; ++i)
            args.push_back(load_const_val(PyTuple_GET_ITEM(fn->func_defaults, i - min_a)));
        return true;
    }

    bool compile_frame(PyFunctionObject* fn, PyCodeObject* co, const std::vector<BVal>& init_args,
                       const std::vector<LocalHome>& root_homes, const std::unordered_set<std::string>& mut_attrs,
                       int depth, BVal& out_inline_ret);

    BVal eval_call(const BVal& fn_val, const BVal& self_val, std::vector<BVal>& pos_args, PyObject* kwnames,
                   const std::unordered_set<std::string>& mut_attrs, int depth, bool discard_result = false, int dest_pyslot = -1) {
        const bool has_self = (self_val.kind != BKind::NullMarker);
        std::vector<BVal> full_args;
        full_args.reserve(pos_args.size() + 1);
        if (has_self) full_args.push_back(self_val);
        for (const auto& a : pos_args) full_args.push_back(a);

        // 0. VectorcallMethod (`obj.method(a, b)` without allocating a bound PyMethodObject!)
        if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && pos_args.size() <= 7) {
            seen_side_effect = true;
            PyObject* mname = fn_val.known_const;
            // Fast path for `list.append(x)` when receiver is `PyObj`!
            if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyList_Type &&
                PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
                uint16_t lo = box_val(self_val), vo = box_val(pos_args[0]);
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_list_append),
                                          "fulmen_rt_list_append", {lo, vo}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                if (discard_result) return BVal::make_pad();
                if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, const_pyobj(Py_None, "None")); return BVal::make_pad(); }
                return BVal::make_obj(const_pyobj(Py_None, "None"), Py_None);
            }
            uint16_t self_o = box_val(self_val);
            std::array<uint16_t, 8> ba{};
            ba[0] = self_o;
            for (size_t i = 0; i < pos_args.size(); ++i) ba[i + 1] = box_val(pos_args[i]);
            uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
            for (size_t i = 0; i <= pos_args.size(); ++i) mp.st_i64(stg, int32_t(i * 8), ba[i], cur_line);
            int64_t tot = int64_t(1 + pos_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
            uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
            uint16_t nm_o = const_pyobj(mname, "meth_name");
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_vcmethod),
                                     "fulmen_rt_vcmethod", {nm_o, stg, mp.imm_i64(tot, cur_line), kw_o}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
            return finalize_call_obj(r, discard_result, dest_pyslot);
        }

        PyObject* kc = fn_val.known_const;
        if (!kwnames && kc) {
            // 1. Direct `math.*` libm intrinsics (`SqrtF64`, `AbsF64`, `sin`, `cos`, `exp`, `log`, `pow`, `hypot`, `atan2`)
            int arity = 0;
            LibmId lid = identify_libm(kc, arity);
            if (lid != LibmId::None && int(full_args.size()) == arity) {
                uint16_t a0 = to_f64(full_args[0]);
                if (lid == LibmId::Sqrt) {
                    uint16_t dom_err = mp.new_label();
                    mp.br_fcmp(CondCode::Lt, a0, mp.imm_f64(0.0, cur_line), dom_err, cur_line);
                    emit_cold_raise_void(reinterpret_cast<void*>(&fulmen_rt_raise_math_domain), "fulmen_rt_raise_math_domain", dom_err);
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
                        emit_cold_raise_void(reinterpret_cast<void*>(&fulmen_rt_raise_math_domain), "fulmen_rt_raise_math_domain", dom_err);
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
                    emit_cold_raise_void(reinterpret_cast<void*>(&fulmen_rt_raise_math_domain), "fulmen_rt_raise_math_domain", dom_err);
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
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&fulmen_rt_f64_to_int),
                                             "fulmen_rt_f64_to_int", {full_args[0].vreg}, cur_line);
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
                    uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false), lt = mp.new_vreg(false), d = mp.new_vreg(false);
                    mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line), .rhs = x, .target_label = lbl_bail_ovf, .py_line = cur_line});
                    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = lt, .lhs = x, .rhs = mp.imm_i64(0, cur_line), .py_line = cur_line});
                    mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = neg, .rhs = x, .fn_vreg = lt, .py_line = cur_line});
                    return BVal::make_i64(d);
                }
                if (full_args.size() == 1 && !std::strcmp(nm, "len")) {
                    if (full_args[0].kind == BKind::VirtTuple)
                        return BVal::make_i64(mp.imm_i64(full_args[0].agg_n, cur_line), true, full_args[0].agg_n);
                    if (full_args[0].kind == BKind::PyObj &&
                        (full_args[0].exact_tp == &PyList_Type || full_args[0].exact_tp == &PyTuple_Type ||
                         full_args[0].exact_tp == &PyBytes_Type || full_args[0].exact_tp == &PyByteArray_Type)) {
                        return BVal::make_i64(mp.ld_i64(full_args[0].vreg, 16, cur_line));
                    }
                }
                if (full_args.size() == 2 && (!std::strcmp(nm, "min") || !std::strcmp(nm, "max")) &&
                    full_args[0].kind == BKind::Scalar && full_args[1].kind == BKind::Scalar) {
                    const bool is_min = !std::strcmp(nm, "min");
                    CondCode cc = is_min ? CondCode::Lt : CondCode::Gt;
                    if (full_args[0].vt == ValType::Float64 || full_args[1].vt == ValType::Float64) {
                        uint16_t a = to_f64(full_args[0]), b = to_f64(full_args[1]), c = mp.new_vreg(false), d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::CmpF64, .cond = cc, .dst = c, .lhs = a, .rhs = b, .py_line = cur_line});
                        mp.emit({.op = MachOp::SelectF64, .dst = d, .lhs = a, .rhs = b, .fn_vreg = c, .py_line = cur_line});
                        return BVal::make_f64(d);
                    }
                    uint16_t a = full_args[0].vreg, b = full_args[1].vreg, c = mp.new_vreg(false), d = mp.new_vreg(false);
                    mp.emit({.op = MachOp::CmpI64, .cond = cc, .dst = c, .lhs = a, .rhs = b, .py_line = cur_line});
                    mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = a, .rhs = b, .fn_vreg = c, .py_line = cur_line});
                    return BVal::make_i64(d);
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
                            int sid = int(sroa_objs.size());
                            sroa_objs.push_back(VirtualObjState{tp, sch, {}, {}, false, kInvalidVReg});
                            BVal vself; vself.kind = BKind::VirtStruct; vself.sroa_id = sid; vself.exact_tp = tp;
                            std::vector<BVal> iargs; iargs.reserve(full_args.size() + 1);
                            iargs.push_back(vself);
                            for (const auto& a : full_args) iargs.push_back(a);
                            BVal dummy_ret;
                            if (resolve_inline_args(ifn, ico, iargs) &&
                                compile_frame(ifn, ico, iargs, {}, mut_attrs, depth + 1, dummy_ret)) {
                                bool all_init = !sroa_objs[size_t(sid)].escaped;
                                for (int i = 0; i < sroa_objs[size_t(sid)].schema.num_fields; ++i)
                                    all_init &= sroa_objs[size_t(sid)].init[size_t(i)];
                                if (all_init) {
                                    unit.intrinsics.push_back({cur_line, "sroa_virt_struct", tp->tp_name});
                                    return vself;
                                }
                            }
                            retry_without_sroa = prev_retry_sroa;
                            restore_ckpt(ck);
                        }
                    }
                }
            }

            // 4. Speculative Pure-Python Function / Bound-Method Inlining (up to depth 4)
            if (PyFunction_Check(kc)) {
                auto* cfn = reinterpret_cast<PyFunctionObject*>(kc);
                auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
                if (can_inline_callee(cfn, cco, depth + 1)) {
                    Checkpoint ck = save_ckpt();
                    std::vector<BVal> iargs = full_args;
                    BVal inl_ret;
                    if (resolve_inline_args(cfn, cco, iargs) &&
                        compile_frame(cfn, cco, iargs, {}, mut_attrs, depth + 1, inl_ret) &&
                        !retry_without_sroa) {
                        unit.intrinsics.push_back({cur_line, "inline_py_func", PyUnicode_AsUTF8(cco->co_qualname) ? PyUnicode_AsUTF8(cco->co_qualname) : "fn"});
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
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(cf->m_ml->ml_meth),
                                             cf->m_ml->ml_name, {ms, mp.imm_i64(0, cur_line)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::CallCFunctionNoArgs, ValType::PyObj);
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_noargs", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
                if (flags == METH_O && full_args.size() == 1) {
                    seen_side_effect = true;
                    keep_py_ref(kc);
                    uint16_t a0 = box_val(full_args[0]);
                    uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self") : mp.imm_i64(0, cur_line);
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(cf->m_ml->ml_meth),
                                             cf->m_ml->ml_name, {ms, a0}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::CallCFunctionO, ValType::PyObj);
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_o", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
                if ((flags == METH_FASTCALL || flags == (METH_FASTCALL | METH_KEYWORDS)) && full_args.size() <= 8) {
                    seen_side_effect = true;
                    keep_py_ref(kc);
                    uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self") : mp.imm_i64(0, cur_line);
                    std::array<uint16_t, 8> ba{};
                    for (size_t i = 0; i < full_args.size(); ++i) ba[i] = box_val(full_args[i]);
                    uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                    for (size_t i = 0; i < full_args.size(); ++i) mp.st_i64(stg, int32_t(i * 8), ba[i], cur_line);
                    uint16_t n_v = mp.imm_i64(int64_t(full_args.size()), cur_line);
                    uint16_t r = (flags == METH_FASTCALL)
                        ? emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(cf->m_ml->ml_meth),
                                      cf->m_ml->ml_name, {ms, stg, n_v}, cur_line)
                        : emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(cf->m_ml->ml_meth),
                                      cf->m_ml->ml_name, {ms, stg, n_v, mp.imm_i64(0, cur_line)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
                    unit.intrinsics.push_back({cur_line, "c_wheel_meth_fastcall", cf->m_ml->ml_name});
                    return finalize_call_obj(r, discard_result, dest_pyslot);
                }
            }

            vectorcallfunc vcf = PyVectorcall_Function(kc);
            if (vcf && !PyFunction_Check(kc) && full_args.size() <= 8) {
                seen_side_effect = true;
                uint16_t fn_o = const_pyobj(kc, "wheel_vc_callable");
                std::array<uint16_t, 8> ba{};
                for (size_t i = 0; i < full_args.size(); ++i) ba[i] = box_val(full_args[i]);
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (size_t i = 0; i < full_args.size(); ++i) mp.st_i64(stg, int32_t(i * 8), ba[i], cur_line);
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(vcf),
                                         "wheel_vectorcall", {fn_o, stg, mp.imm_i64(int64_t(full_args.size()), cur_line), mp.imm_i64(0, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
                unit.intrinsics.push_back({cur_line, "c_wheel_vectorcall", Py_TYPE(kc)->tp_name});
                return finalize_call_obj(r, discard_result, dest_pyslot);
            }
        }

        // 6. Universal Vectorcall Fallback (supports up to 8 args + keyword names!)
        if (full_args.size() <= 8) {
            seen_side_effect = true;
            uint16_t fn_o = box_val(fn_val);
            std::array<uint16_t, 8> ba{};
            for (size_t i = 0; i < full_args.size(); ++i) ba[i] = box_val(full_args[i]);
            uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
            for (size_t i = 0; i < full_args.size(); ++i) mp.st_i64(stg, int32_t(i * 8), ba[i], cur_line);
            int64_t pos_cnt = int64_t(full_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
            uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_vectorcall),
                                     "fulmen_rt_vectorcall", {fn_o, stg, mp.imm_i64(pos_cnt, cur_line), kw_o}, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
            return finalize_call_obj(r, discard_result, dest_pyslot);
        }
        return BVal::make_null();
    }

    uint16_t lbl_func_ret = 0;
    uint16_t v_ret_obj = kInvalidVReg;

    struct Checkpoint {
        size_t insts_n, cp_n, ssa_n, dump_n, intr_n, miss_n, refs_n, sroa_n;
        uint16_t nv, nl;
        int nps;
        bool un, se;
    };
    Checkpoint save_ckpt() const {
        return {mp.insts.size(), mp.const_pool.size(), unit.ssa_insts.size(), unit.ssa_dump.size(),
                unit.intrinsics.size(), unit.missed_opts.size(), unit.owned_py_refs.size(), sroa_objs.size(),
                mp.num_vregs, mp.num_labels, num_pyslots, used_py_nursery, seen_side_effect};
    }
    void restore_ckpt(const Checkpoint& c) {
        mp.insts.resize(c.insts_n);
        mp.const_pool.resize(c.cp_n);
        mp.num_vregs = c.nv;
        mp.vreg_is_float.resize(c.nv);
        mp.num_labels = c.nl;
        num_pyslots = c.nps;
        used_py_nursery = c.un;
        seen_side_effect = c.se;
        sroa_objs.resize(c.sroa_n);
        unit.ssa_insts.resize(c.ssa_n);
        unit.ssa_dump.resize(c.dump_n);
        unit.intrinsics.resize(c.intr_n);
        unit.missed_opts.resize(c.miss_n);
        while (unit.owned_py_refs.size() > c.refs_n) { Py_XDECREF(unit.owned_py_refs.back()); unit.owned_py_refs.pop_back(); }
    }

    void store_to_home(const LocalHome& h, const BVal& v) {
        if (h.kind == HomeKind::BorrowedObj) return; // Immutable borrowed parameter pinned by caller
        if (h.kind == HomeKind::Int64) mp.emit({.op = MachOp::MovReg, .dst = h.vreg, .lhs = to_i64(v), .py_line = cur_line});
        else if (h.kind == HomeKind::Float64) mp.emit({.op = MachOp::MovF64, .dst = h.vreg, .lhs = to_f64(v), .py_line = cur_line});
        else if (h.kind == HomeKind::Bool) mp.emit({.op = MachOp::MovReg, .dst = h.vreg, .lhs = to_truthy_i64(v), .py_line = cur_line});
        else if (h.kind == HomeKind::PySlot) store_pyslot(h.pyslot, box_val(v));
    }

    BVal load_from_home(const LocalHome& h) {
        if (h.kind == HomeKind::Int64) return BVal::make_i64(h.vreg);
        if (h.kind == HomeKind::Float64) return BVal::make_f64(h.vreg);
        if (h.kind == HomeKind::Bool) return BVal::make_bool(h.vreg);
        if (h.kind == HomeKind::BorrowedObj) return BVal::make_obj(h.vreg, h.known_const, h.exact_tp, h.elem_vt, h.sample_inst);
        return BVal::make_obj(load_pyslot(h.pyslot), nullptr, h.exact_tp, h.elem_vt, h.sample_inst);
    }

    struct JoinStackSlot {
        bool passthrough = false;
        BVal tmpl;
        LocalHome home;
    };
};

bool MixedSsaCompiler::compile_frame(
    PyFunctionObject* fn, PyCodeObject* co, const std::vector<BVal>& init_args,
    const std::vector<LocalHome>& root_homes, const std::unordered_set<std::string>& mut_attrs,
    int depth, BVal& out_inline_ret) {
    const int nlocals = co->co_nlocalsplus;
    if (nlocals > 64) return false;

    const BytecodeCfg cfg = analyze_bytecode_cfg(co);
    const std::vector<bool> flt_acc = prescan_float_accumulators(co);

    uint64_t any_join_live = 0;
    for (Py_ssize_t jpc : cfg.join_pcs)
        if (auto it = cfg.live_in.find(jpc); it != cfg.live_in.end()) any_join_live |= it->second;

    std::vector<LocalHome> homes(static_cast<size_t>(nlocals));
    if (depth == 0) {
        for (size_t i = 0; i < root_homes.size() && i < size_t(nlocals); ++i) homes[i] = root_homes[i];
        const std::vector<HomeKind> inferred_hk = infer_all_home_kinds(fn, co, flt_acc, root_homes);
        for (int k = int(root_homes.size()); k < nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            const HomeKind hk = inferred_hk[size_t(k)];
            homes[size_t(k)].kind = hk;
            if (hk == HomeKind::Int64 || hk == HomeKind::Bool) {
                homes[size_t(k)].vreg = mp.new_vreg(false);
                mp.emit({.op = MachOp::MovImm64, .dst = homes[size_t(k)].vreg, .imm64 = 0, .py_line = cur_line});
            } else if (hk == HomeKind::Float64) {
                homes[size_t(k)].vreg = mp.new_vreg(true);
                mp.emit({.op = MachOp::MovF64, .dst = homes[size_t(k)].vreg, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            } else if (hk == HomeKind::PySlot) {
                homes[size_t(k)].pyslot = alloc_pyslot();
            }
        }
    } else {
        for (int k = 0; k < nlocals; ++k) {
            if (!((any_join_live >> k) & 1ULL)) continue;
            if (k < int(init_args.size()) && init_args[size_t(k)].kind == BKind::VirtStruct) continue;
            if (k < int(init_args.size()) && !((cfg.all_defs >> k) & 1ULL)) {
                const BVal& ia = init_args[size_t(k)];
                if (ia.kind == BKind::Scalar) {
                    homes[size_t(k)].kind = (ia.vt == ValType::Float64) ? HomeKind::Float64 : (ia.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                    homes[size_t(k)].vreg = mp.new_vreg(ia.vt == ValType::Float64);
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
            homes[size_t(k)].kind = HomeKind::PySlot;
            homes[size_t(k)].pyslot = alloc_pyslot();
        }
    }

    std::vector<BVal> cur_locals(static_cast<size_t>(nlocals));
    std::vector<bool> local_valid(size_t(nlocals), false);
    std::vector<bool> pyslot_synced(size_t(nlocals), false);
    for (size_t i = 0; i < init_args.size() && i < size_t(nlocals); ++i) {
        cur_locals[i] = init_args[i];
        local_valid[i] = true;
        if (depth > 0 && homes[i].kind != HomeKind::None) store_to_home(homes[i], init_args[i]);
        if (homes[i].kind == HomeKind::PySlot) pyslot_synced[i] = true;
    }

    std::unordered_map<Py_ssize_t, uint16_t> pc_lbl;
    std::unordered_map<Py_ssize_t, std::vector<JoinStackSlot>> join_stacks;
    std::unordered_map<Py_ssize_t, uint16_t> loop_mark_vreg;
    std::unordered_map<Py_ssize_t, uint16_t> loop_body_lbl;
    for (Py_ssize_t jpc : cfg.join_pcs) pc_lbl[jpc] = mp.new_label();

    std::vector<rt::DecodedBc> dec_code;
    std::unordered_set<PyObject*> mutated_globals;
    bool frame_has_side_effects = false;
    rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == STORE_ATTR || b == STORE_SUBSCR || b == STORE_SLICE || b == STORE_GLOBAL ||
            b == LIST_APPEND || b == SET_ADD || b == MAP_ADD || b == CALL || b == CALL_KW)
            frame_has_side_effects = true;
        if (b == STORE_GLOBAL && ins.arg >= 0 && ins.arg < PyTuple_GET_SIZE(co->co_names))
            mutated_globals.insert(PyTuple_GET_ITEM(co->co_names, ins.arg));
        dec_code.push_back(ins);
        return true;
    });

    uint16_t inline_done_lbl = (depth > 0) ? mp.new_label() : kInvalidVReg;
    BVal single_inline_ret{};
    int inline_ret_count = 0;

    std::vector<BVal> stk;
    stk.reserve(size_t(co->co_stacksize + 6));
    bool dead = false;

    auto sync_to_join = [&](Py_ssize_t tpc) -> bool {
        uint64_t lmask = 0;
        if (auto it = cfg.live_in.find(tpc); it != cfg.live_in.end()) lmask = it->second;
        for (int k = 0; k < nlocals; ++k) {
            if (((lmask >> k) & 1ULL) && local_valid[size_t(k)] && homes[size_t(k)].kind != HomeKind::None)
                store_to_home(homes[size_t(k)], cur_locals[size_t(k)]);
        }
        auto jit = join_stacks.find(tpc);
        if (jit == join_stacks.end()) {
            std::vector<JoinStackSlot> js(stk.size());
            for (size_t d = 0; d < stk.size(); ++d) {
                const BVal& sv = stk[d];
                if (sv.kind == BKind::RangeIter || sv.kind == BKind::ListIter || sv.kind == BKind::GenIter ||
                    sv.kind == BKind::IterPad || sv.kind == BKind::NullMarker || sv.kind == BKind::MethodTarget) {
                    js[d].passthrough = true;
                    js[d].tmpl = sv;
                } else if (!force_box_joins && sv.kind == BKind::Scalar) {
                    js[d].home.kind = (sv.vt == ValType::Float64) ? HomeKind::Float64 : (sv.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                    js[d].home.vreg = mp.new_vreg(sv.vt == ValType::Float64);
                    store_to_home(js[d].home, sv);
                } else {
                    js[d].home.kind = HomeKind::PySlot;
                    js[d].home.pyslot = alloc_pyslot();
                    store_to_home(js[d].home, sv);
                }
            }
            join_stacks.emplace(tpc, std::move(js));
            return true;
        }
        auto& js = jit->second;
        if (js.size() != stk.size()) return false;
        for (size_t d = 0; d < stk.size(); ++d) {
            if (js[d].passthrough) continue;
            if (js[d].home.kind != HomeKind::PySlot && stk[d].kind != BKind::Scalar) {
                retry_with_boxed_joins = true;
                return false;
            }
            if (js[d].home.kind == HomeKind::Int64 && stk[d].kind == BKind::Scalar && stk[d].vt == ValType::Float64) {
                retry_with_boxed_joins = true;
                return false;
            }
            store_to_home(js[d].home, stk[d]);
        }
        return true;
    };

    auto pop1 = [&]() -> BVal { BVal v = stk.back(); stk.pop_back(); return v; };
    auto write_local = [&](int slot, const BVal& v) {
        cur_locals[size_t(slot)] = v;
        local_valid[size_t(slot)] = true;
    };
    auto emit_raise_unbound_slot = [&](int slot) {
        PyObject* vname = (co->co_localsplusnames && slot >= 0 && slot < PyTuple_GET_SIZE(co->co_localsplusnames))
                              ? PyTuple_GET_ITEM(co->co_localsplusnames, slot)
                              : co->co_name;
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_raise_unbound),
                    "fulmen_rt_raise_unbound", {const_pyobj(vname, "varname")}, cur_line, true);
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
                stk.push_back(BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
                return true;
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
        // Protect mutable PySlot value if local might be overwritten before stack pop
        if (v.kind == BKind::PyObj && homes[size_t(slot)].kind == HomeKind::PySlot) {
            v.vreg = keep_in_nursery(emit_inline_incref(v.vreg));
        }
        stk.push_back(v);
        return true;
    };

    for (size_t ins_idx = 0; ins_idx < dec_code.size(); ++ins_idx) {
        const auto& ins = dec_code[ins_idx];
        const Py_ssize_t pc = ins.pc, npc = ins.npc;
        const uint8_t raw_op = ins.raw_op, b = ins.base_op;
        const int a = ins.arg;
        cur_line = ins.py_line;

        if (cfg.join_pcs.count(pc)) {
            if (!dead && !sync_to_join(pc)) return false;
            mp.mark(pc_lbl[pc], cur_line);
            auto jit = join_stacks.find(pc);
            if (jit == join_stacks.end()) return false;
            stk.clear();
            for (const auto& js : jit->second)
                stk.push_back(js.passthrough ? js.tmpl : load_from_home(js.home));
            uint64_t lmask = cfg.live_in.count(pc) ? cfg.live_in.at(pc) : 0ULL;
            for (int k = 0; k < nlocals; ++k) {
                if ((lmask >> k) & 1ULL) {
                    if (homes[size_t(k)].kind == HomeKind::None) return false;
                    cur_locals[size_t(k)] = load_from_home(homes[size_t(k)]);
                    local_valid[size_t(k)] = true;
                    pyslot_synced[size_t(k)] = (homes[size_t(k)].kind == HomeKind::PySlot);
                } else {
                    local_valid[size_t(k)] = false;
                    pyslot_synced[size_t(k)] = false;
                }
            }
            if (cfg.loop_headers.count(pc)) {
                uint16_t mv = mp.new_vreg(false);
                uint16_t lb = mp.new_label();
                mp.mark(lb, cur_line);
                loop_mark_vreg[pc] = mv;
                loop_body_lbl[pc] = lb;
                if (frame_has_side_effects) seen_side_effect = true;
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
                stk.push_back(stk[stk.size() - size_t(a)]);
                break;
            case SWAP:
                if (a < 2 || int(stk.size()) < a) return false;
                std::swap(stk.back(), stk[stk.size() - size_t(a)]);
                break;
            case PUSH_NULL:
                stk.push_back(BVal::make_null());
                break;
            case LOAD_SMALL_INT:
                stk.push_back(BVal::make_i64(mp.imm_i64(a, cur_line), true, a));
                break;
            case LOAD_CONST:
                stk.push_back(load_const_val(PyTuple_GET_ITEM(co->co_consts, a)));
                break;
            case LOAD_COMMON_CONSTANT: {
                PyObject* cc = rt::get_common_const(a);
                if (!cc) return false;
                stk.push_back(load_const_val(cc));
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
                stk.push_back(sv);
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
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_load_deref),
                                         "fulmen_rt_load_deref", {v_ctx, mp.imm_i64(cidx, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(r)));
                break;
            }
            case LOAD_GLOBAL: {
                PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                PyObject* hit = nullptr;
                bool in_globals = false;
                if (!mutated_globals.count(nm)) {
                    hit = PyDict_GetItemWithError(fn->func_globals, nm);
                    PyErr_Clear();
                    if (hit) in_globals = true;
                    else if (fn->func_builtins && PyDict_Check(fn->func_builtins)) {
                        hit = PyDict_GetItemWithError(fn->func_builtins, nm);
                        PyErr_Clear();
                    }
                }
                // Never constant-fold a module global currently initialized to `None` (lazy singleton caches).
                if (hit && !(in_globals && hit == Py_None)) {
                    stk.push_back(load_const_val(hit));
                } else {
                    uint16_t gv = const_pyobj(fn->func_globals, "globals");
                    uint16_t bv = fn->func_builtins ? const_pyobj(fn->func_builtins, "builtins") : mp.imm_i64(0, cur_line);
                    uint16_t nv = const_pyobj(nm, "gname");
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_load_global),
                                             "fulmen_rt_load_global", {gv, bv, nv}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    stk.push_back(BVal::make_obj(keep_in_nursery(r)));
                }
                if (a & 1) stk.push_back(BVal::make_null());
                break;
            }
            case STORE_GLOBAL: {
                if (stk.empty()) return false;
                seen_side_effect = true;
                uint16_t vo = box_val(pop1());
                uint16_t gv = const_pyobj(fn->func_globals, "globals");
                uint16_t nv = const_pyobj(PyTuple_GET_ITEM(co->co_names, a), "gname");
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_store_global),
                                          "fulmen_rt_store_global", {gv, nv, vo}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                break;
            }
            case LOAD_ATTR: {
                if (stk.empty()) return false;
                BVal obj = pop1();
                PyObject* anm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                if (obj.known_const && PyModule_Check(obj.known_const)) {
                    PyObject* md = PyModule_GetDict(obj.known_const);
                    if (md && PyDict_CheckExact(md)) {
                        PyObject* mv = PyDict_GetItemWithError(md, anm);
                        PyErr_Clear();
                        if (mv) {
                            unit.watched_dicts.push_back(md);
                            stk.push_back(load_const_val(mv));
                            if (a & 1) stk.push_back(BVal::make_null());
                            break;
                        }
                    }
                }
                if (a & 1) {
                    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0) {
                        PyObject* mfn = _PyType_Lookup(sroa_objs[size_t(obj.sroa_id)].cls, anm);
                        if (mfn && PyFunction_Check(mfn)) {
                            stk.push_back(BVal::make_obj(const_pyobj(mfn, "sroa_meth"), mfn));
                            stk.push_back(obj);
                            break;
                        }
                    }
                    BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
                    stk.push_back(mt);
                    stk.push_back(obj);
                } else {
                    stk.push_back(eval_load_attr(obj, anm, raw_op, ins.cache_ptr));
                }
                break;
            }
            case STORE_ATTR: {
                if (stk.size() < 2) return false;
                BVal obj = pop1(), val = pop1();
                eval_store_attr(obj, PyTuple_GET_ITEM(co->co_names, a), val, raw_op, ins.cache_ptr);
                break;
            }
            case LOAD_SUPER_ATTR: {
                if (stk.size() < 3) return false;
                BVal self_v = pop1(), cls_v = pop1(), sup_v = pop1();
                PyObject* anm = PyTuple_GET_ITEM(co->co_names, a >> 2);
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_super_attr),
                                         "fulmen_rt_super_attr", {box_val(sup_v), box_val(cls_v), box_val(self_v), const_pyobj(anm, "sattr")}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(r)));
                if (a & 1) stk.push_back(BVal::make_null());
                break;
            }
            case BINARY_SLICE: {
                if (stk.size() < 3) return false;
                BVal stop = pop1(), start = pop1(), cont = pop1();
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_binary_slice),
                                         "fulmen_rt_binary_slice", {box_val(cont), box_val(start), box_val(stop)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(r), nullptr, cont.exact_tp == &PyList_Type ? &PyList_Type : nullptr));
                break;
            }
            case STORE_SLICE: {
                if (stk.size() < 4) return false;
                seen_side_effect = true;
                BVal stop = pop1(), start = pop1(), cont = pop1(), val = pop1();
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_store_slice),
                                          "fulmen_rt_store_slice", {box_val(cont), box_val(start), box_val(stop), box_val(val)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                break;
            }
            case BUILD_SLICE: {
                if ((a != 2 && a != 3) || int(stk.size()) < a) return false;
                uint16_t step_o = (a == 3) ? box_val(pop1()) : mp.imm_i64(0, cur_line);
                uint16_t stop_o = box_val(pop1()), start_o = box_val(pop1());
                uint16_t sl = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_build_slice),
                                          "fulmen_rt_build_slice", {start_o, stop_o, step_o}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = sl, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(sl)));
                break;
            }
            case BUILD_SET: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                std::array<uint16_t, 8> items{};
                for (int i = a - 1; i >= 0; --i) items[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a; ++i) mp.st_i64(stg, i * 8, items[size_t(i)], cur_line);
                uint16_t st = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_build_set),
                                          "fulmen_rt_build_set", {stg, mp.imm_i64(a, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = st, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(st), nullptr, &PySet_Type));
                break;
            }
            case SET_ADD: {
                if (a < 1 || int(stk.size()) < a + 1) return false;
                seen_side_effect = true;
                BVal item = pop1();
                const BVal& st = stk[stk.size() - size_t(a)];
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_set_add),
                                          "fulmen_rt_set_add", {box_val(st), box_val(item)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                break;
            }
            case MAP_ADD: {
                if (a < 1 || int(stk.size()) < a + 2) return false;
                seen_side_effect = true;
                BVal val = pop1(), key = pop1();
                const BVal& mp_d = stk[stk.size() - size_t(a)];
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_map_add),
                                          "fulmen_rt_map_add", {box_val(mp_d), box_val(key), box_val(val)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                break;
            }
            case STORE_SUBSCR: {
                if (stk.size() < 3) return false;
                seen_side_effect = true;
                BVal sub = pop1(), cont = pop1(), val = pop1();
                if (cont.kind == BKind::PyObj && cont.exact_tp == &PyList_Type &&
                    sub.kind == BKind::Scalar && sub.vt == ValType::Int64 &&
                    val.kind == BKind::Scalar && val.vt == ValType::Float64) {
                    uint16_t slow_s = mp.new_label(), fallback_s = mp.new_label(), s_done = mp.new_label();
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(cont.vreg, 8, cur_line), mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type"), cur_line), fallback_s, cur_line);
                    uint16_t sz = mp.ld_i64(cont.vreg, 16, cur_line), idx = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = idx, .lhs = sub.vreg, .py_line = cur_line});
                    uint16_t nn = mp.new_label();
                    mp.br_cmp_imm(CondCode::Ge, idx, 0, nn, cur_line);
                    mp.emit({.op = MachOp::MovReg, .dst = idx, .lhs = mp.bin_i64(MachOp::AddI64, idx, sz, cur_line), .py_line = cur_line});
                    mp.mark(nn, cur_line);
                    mp.br_cmp_imm(CondCode::Lt, idx, 0, fallback_s, cur_line);
                    mp.br_cmp(CondCode::Ge, idx, sz, fallback_s, cur_line);
                    uint16_t items = mp.ld_i64(cont.vreg, 24, cur_line);
                    uint16_t cur_it = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, idx, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(cur_it, 8, cur_line), mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), cur_line), slow_s, cur_line);
                    emit_branch_if_refcnt_not_one(cur_it, slow_s);
                    mp.st_f64(cur_it, 16, val.vreg, cur_line);
                    emit_ssa_rec(SsaOp::StoreArrayF64, ValType::Unknown);
                    mp.jmp(s_done, cur_line);

                    mp.mark(slow_s, cur_line);
                    uint16_t fb = mp.new_vreg(false);
                    mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = val.vreg, .py_line = cur_line});
                    uint16_t ok1 = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_list_store_f64_slow), "fulmen_rt_list_store_f64_slow", {cont.vreg, idx, fb}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = ok1, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.jmp(s_done, cur_line);

                    mp.mark(fallback_s, cur_line);
                    uint16_t ok2 = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_store_subscr), "fulmen_rt_store_subscr", {cont.vreg, box_val(sub), box_val(val)}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = ok2, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.mark(s_done, cur_line);
                    break;
                }
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_store_subscr),
                                          "fulmen_rt_store_subscr", {box_val(cont), box_val(sub), box_val(val)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                break;
            }
            case UNARY_NEGATIVE: {
                if (stk.empty()) return false;
                BVal x = pop1();
                if (x.kind == BKind::Scalar) {
                    if (x.vt == ValType::Float64) {
                        uint16_t d = mp.new_vreg(true);
                        mp.emit({.op = MachOp::NegF64, .dst = d, .lhs = x.vreg, .py_line = cur_line});
                        stk.push_back(BVal::make_f64(d, x.has_cf, -x.cf));
                    } else {
                        uint16_t d = mp.new_vreg(false);
                        mp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = mp.imm_i64(0, cur_line), .rhs = x.vreg, .target_label = lbl_bail_ovf, .py_line = cur_line});
                        stk.push_back(BVal::make_i64(d));
                    }
                } else {
                    stk.push_back(eval_binary_op(10, BVal::make_i64(mp.imm_i64(0, cur_line), true, 0), x));
                }
                break;
            }
            case UNARY_NOT: {
                if (stk.empty()) return false;
                uint16_t t = to_truthy_i64(pop1());
                stk.push_back(BVal::make_bool(mp.bin_i64(MachOp::XorI64, t, mp.imm_i64(1, cur_line), cur_line)));
                break;
            }
            case UNARY_INVERT: {
                if (stk.empty()) return false;
                BVal x = pop1();
                if (x.kind == BKind::Scalar && (x.vt == ValType::Int64 || x.vt == ValType::Bool)) {
                    stk.push_back(BVal::make_i64(mp.bin_i64(MachOp::XorI64, x.vreg, mp.imm_i64(-1, cur_line), cur_line)));
                } else {
                    uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&PyNumber_Invert), "PyNumber_Invert", {box_val(x)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = lbl_callee_exc, .py_line = cur_line});
                    stk.push_back(BVal::make_obj(keep_in_nursery(r)));
                }
                break;
            }
            case TO_BOOL: {
                if (stk.empty()) return false;
                stk.push_back(BVal::make_bool(to_truthy_i64(pop1())));
                break;
            }
            case BINARY_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                stk.push_back(eval_binary_op(a, l, r));
                break;
            }
            case COMPARE_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                stk.push_back(eval_compare_op(a, l, r));
                break;
            }
            case IS_OP: {
                if (stk.size() < 2) return false;
                BVal r = pop1(), l = pop1();
                uint16_t d = mp.new_vreg(false);
                mp.emit({.op = MachOp::CmpI64, .cond = a ? CondCode::Ne : CondCode::Eq, .dst = d, .lhs = box_val(l), .rhs = box_val(r), .py_line = cur_line});
                stk.push_back(BVal::make_bool(d));
                break;
            }
            case CONTAINS_OP: {
                if (stk.size() < 2) return false;
                BVal seq = pop1(), item = pop1();
                uint16_t r = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_contains),
                                         "fulmen_rt_contains", {box_val(seq), box_val(item), mp.imm_i64(a ? 1 : 0, cur_line)}, cur_line);
                mp.br_cmp_imm(CondCode::Lt, r, 0, lbl_callee_exc, cur_line);
                stk.push_back(BVal::make_bool(r));
                break;
            }
            case BUILD_TUPLE: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                if (a == 0) {
                    PyObject* et = PyTuple_New(0);
                    stk.push_back(BVal::make_obj(const_pyobj(et, "empty_tuple"), et, &PyTuple_Type));
                    Py_DECREF(et);
                    break;
                }
                BVal vt; vt.kind = BKind::VirtTuple; vt.agg_n = uint8_t(a);
                for (int i = a - 1; i >= 0; --i) {
                    BVal el = pop1();
                    if (el.kind == BKind::Scalar) { vt.agg_v[size_t(i)] = el.vreg; vt.agg_vt[size_t(i)] = el.vt; }
                    else { vt.agg_v[size_t(i)] = box_val(el); vt.agg_vt[size_t(i)] = ValType::PyObj; }
                }
                stk.push_back(vt);
                break;
            }
            case BUILD_LIST: {
                if (a < 0 || a > 8 || int(stk.size()) < a) return false;
                std::array<uint16_t, 8> items{};
                for (int i = a - 1; i >= 0; --i) items[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a; ++i) mp.st_i64(stg, i * 8, items[size_t(i)], cur_line);
                uint16_t l = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_build_list),
                                         "fulmen_rt_build_list", {stg, mp.imm_i64(a, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = l, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(l), nullptr, &PyList_Type));
                break;
            }
            case BUILD_MAP: {
                if (a < 0 || a > 4 || int(stk.size()) < a * 2) return false;
                std::array<uint16_t, 8> kv{};
                for (int i = a * 2 - 1; i >= 0; --i) kv[size_t(i)] = box_val(pop1());
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                for (int i = 0; i < a * 2; ++i) mp.st_i64(stg, i * 8, kv[size_t(i)], cur_line);
                uint16_t m = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_build_map),
                                         "fulmen_rt_build_map", {stg, mp.imm_i64(a, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = m, .target_label = lbl_callee_exc, .py_line = cur_line});
                stk.push_back(BVal::make_obj(keep_in_nursery(m), nullptr, &PyDict_Type));
                break;
            }
            case LIST_APPEND: {
                if (a < 1 || int(stk.size()) < a + 1) return false;
                seen_side_effect = true;
                BVal item = pop1();
                const BVal& lst = stk[stk.size() - size_t(a)];
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_list_append),
                                          "fulmen_rt_list_append", {box_val(lst), box_val(item)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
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
                        stk.push_back(el);
                    }
                    break;
                }
                seen_side_effect = true;
                uint16_t so = box_val(seq);
                uint16_t stg = mp.slot_addr(vc_slot, 0, cur_line);
                uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_unpack_seq),
                                          "fulmen_rt_unpack_seq", {so, stg, mp.imm_i64(a, cur_line)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
                std::array<uint16_t, 8> raw{};
                for (int i = 0; i < a; ++i) raw[size_t(i)] = mp.ld_i64(stg, i * 8, cur_line);
                for (int i = a - 1; i >= 0; --i) {
                    uint16_t el_o = keep_in_nursery(raw[size_t(i)]);
                    if (seq.elem_vt == ValType::Float64) stk.push_back(BVal::make_f64(emit_unbox_f64(mp, el_o, ok_slot, lbl_bail_type, cur_line, true)));
                    else if (seq.elem_vt == ValType::Int64) stk.push_back(BVal::make_i64(emit_unbox_i64(mp, el_o, ok_slot, lbl_bail_type, cur_line)));
                    else stk.push_back(BVal::make_obj(el_o));
                }
                break;
            }
            case GET_ITER: {
                if (stk.empty()) return false;
                BVal seq = pop1();
                if (seq.kind == BKind::RangeIter) { stk.push_back(seq); stk.push_back(BVal::make_pad()); break; }
                if (seq.kind == BKind::PyObj && seq.exact_tp == &PyList_Type) {
                    int ls = alloc_pyslot(); store_pyslot(ls, seq.vreg);
                    uint16_t idx_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovImm64, .dst = idx_v, .imm64 = 0, .py_line = cur_line});
                    BVal lit; lit.kind = BKind::ListIter; lit.vreg = idx_v; lit.pyslot = ls; lit.elem_vt = seq.elem_vt;
                    stk.push_back(lit); stk.push_back(BVal::make_pad());
                    break;
                }
                seen_side_effect = true;
                uint16_t it_o = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_get_iter), "fulmen_rt_get_iter", {box_val(seq)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = it_o, .target_label = lbl_callee_exc, .py_line = cur_line});
                int is = alloc_pyslot(); store_pyslot(is, it_o);
                emit_inline_decref(it_o);
                BVal git; git.kind = BKind::GenIter; git.pyslot = is;
                stk.push_back(git); stk.push_back(BVal::make_pad());
                break;
            }
            case FOR_ITER: {
                if (stk.size() < 2) return false;
                const BVal it = stk[stk.size() - 2];
                const Py_ssize_t tpc = npc + a;
                stk.push_back(BVal::make_pad());
                if (!sync_to_join(tpc)) return false;
                stk.pop_back();
                if (it.kind == BKind::RangeIter) {
                    mp.br_cmp(it.pos_step ? CondCode::Ge : CondCode::Le, it.vreg, it.aux_v1, pc_lbl[tpc], cur_line);
                    uint16_t cur_val = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = cur_val, .lhs = it.vreg, .py_line = cur_line});
                    mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = mp.bin_i64(MachOp::AddI64, it.vreg, it.aux_v2, cur_line), .py_line = cur_line});
                    stk.push_back(BVal::make_i64(cur_val));
                } else if (it.kind == BKind::ListIter) {
                    uint16_t lo = load_pyslot(it.pyslot);
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(lo, 8, cur_line), mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type"), cur_line), lbl_bail_type, cur_line);
                    uint16_t sz = mp.ld_i64(lo, 16, cur_line);
                    mp.br_cmp(CondCode::Ge, it.vreg, sz, pc_lbl[tpc], cur_line);
                    uint16_t items = mp.ld_i64(lo, 24, cur_line);
                    uint16_t raw = mp.ld_i64(mp.bin_i64(MachOp::AddI64, items, mp.bin_i64(MachOp::ShlI64, it.vreg, mp.imm_i64(3, cur_line), cur_line), cur_line), 0, cur_line);
                    mp.emit({.op = MachOp::MovReg, .dst = it.vreg, .lhs = mp.add_imm(it.vreg, 1, cur_line), .py_line = cur_line});
                    if (it.elem_vt == ValType::Float64) stk.push_back(BVal::make_f64(emit_unbox_f64(mp, raw, ok_slot, lbl_bail_type, cur_line, true)));
                    else if (it.elem_vt == ValType::Int64) stk.push_back(BVal::make_i64(emit_unbox_i64(mp, raw, ok_slot, lbl_bail_type, cur_line)));
                    else stk.push_back(BVal::make_obj(keep_in_nursery(emit_inline_incref(raw))));
                } else if (it.kind == BKind::GenIter) {
                    seen_side_effect = true;
                    uint16_t nx = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_iter_next), "fulmen_rt_iter_next", {load_pyslot(it.pyslot)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = nx, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mp.br_cmp_imm(CondCode::Eq, nx, 1, pc_lbl[tpc], cur_line);
                    stk.push_back(BVal::make_obj(keep_in_nursery(nx)));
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
                std::vector<BVal> pargs(static_cast<size_t>(a));
                for (int i = a - 1; i >= 0; --i) pargs[size_t(i)] = pop1();
                BVal self_v = pop1(), fn_v = pop1();
                const uint8_t next_b = (ins_idx + 1 < dec_code.size()) ? dec_code[ins_idx + 1].base_op : 0;
                if (!kwn && self_v.kind == BKind::NullMarker && fn_v.known_const == reinterpret_cast<PyObject*>(&PyRange_Type) &&
                    next_b == GET_ITER && !cfg.join_pcs.count(npc) &&
                    (a == 1 || a == 2 || (a == 3 && pargs[2].has_ci && pargs[2].ci != 0))) {
                    uint16_t start_i = (a == 1) ? mp.imm_i64(0, cur_line) : to_i64(pargs[0]);
                    uint16_t stop_i  = (a == 1) ? to_i64(pargs[0]) : to_i64(pargs[1]);
                    int64_t step_c   = (a == 3) ? pargs[2].ci : 1;
                    uint16_t cur_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MovReg, .dst = cur_v, .lhs = start_i, .py_line = cur_line});
                    BVal ri; ri.kind = BKind::RangeIter; ri.vreg = cur_v; ri.aux_v1 = stop_i;
                    ri.aux_v2 = mp.imm_i64(step_c, cur_line); ri.pos_step = (step_c > 0);
                    stk.push_back(ri);
                    break;
                }
                const bool discard_res = (next_b == POP_TOP && !cfg.join_pcs.count(npc));
                BVal cv = eval_call(fn_v, self_v, pargs, kwn, mut_attrs, depth, discard_res);
                if (cv.kind == BKind::NullMarker) return false;
                stk.push_back(cv);
                break;
            }
            case CALL_INTRINSIC_1: {
                if (stk.empty()) return false;
                if (a == 5) break; // INTRINSIC_UNARY_POSITIVE (+x)
                if (a == 6) {      // INTRINSIC_LIST_TO_TUPLE
                    BVal l = pop1();
                    uint16_t t = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&PySequence_Tuple), "PySequence_Tuple", {box_val(l)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = t, .target_label = lbl_callee_exc, .py_line = cur_line});
                    stk.push_back(BVal::make_obj(keep_in_nursery(t), nullptr, &PyTuple_Type));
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
                         .lhs = cond_v, .target_label = pc_lbl[tpc], .py_line = cur_line});
                break;
            }
            case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE: {
                if (stk.empty()) return false;
                BVal cv = pop1();
                const Py_ssize_t tpc = npc + a;
                if (cv.kind == BKind::Scalar || cv.kind == BKind::VirtTuple || cv.kind == BKind::VirtStruct) {
                    if (b == POP_JUMP_IF_NOT_NONE) {
                        if (!sync_to_join(tpc)) return false;
                        mp.jmp(pc_lbl[tpc], cur_line);
                        dead = true;
                    }
                    break;
                }
                uint16_t py = box_val(cv), none_v = const_pyobj(Py_None, "None");
                if (!sync_to_join(tpc)) return false;
                mp.br_cmp((b == POP_JUMP_IF_NONE) ? CondCode::Eq : CondCode::Ne, py, none_v, pc_lbl[tpc], cur_line);
                break;
            }
            case JUMP_FORWARD: {
                const Py_ssize_t tpc = npc + a;
                if (!sync_to_join(tpc)) return false;
                mp.jmp(pc_lbl[tpc], cur_line);
                dead = true;
                break;
            }
            case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT: {
                const Py_ssize_t tpc = npc - a;
                if (!sync_to_join(tpc)) return false;
                if (used_py_nursery && loop_mark_vreg.count(tpc)) {
                    uint16_t mv = loop_mark_vreg[tpc];
                    if (loop_body_lbl.count(tpc)) {
                        MachInst enter_mi{.op = MachOp::CallConstPtrI64, .num_call_args = 0, .dst = mv,
                                          .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ref_enter), "fulmen_rt_ref_enter"),
                                          .py_line = cur_line};
                        mp.insert_before_label(loop_body_lbl[tpc], {enter_mi});
                        loop_body_lbl.erase(tpc);
                    }
                    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_ref_leave), "fulmen_rt_ref_leave", {mv}, cur_line);
                }
                mp.jmp(pc_lbl[tpc], cur_line);
                dead = true;
                break;
            }
            case RAISE_VARARGS: {
                if (a > 1 || int(stk.size()) < a) return false;
                uint16_t exc = (a == 1) ? box_val(pop1()) : mp.imm_i64(0, cur_line);
                emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_raise_exc), "fulmen_rt_raise_exc", {exc}, cur_line, true);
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
                    if (++inline_ret_count > 1) return false;
                    single_inline_ret = rv;
                    mp.jmp(inline_done_lbl, cur_line);
                }
                dead = true;
                break;
            }
            default:
                unit.missed_opts.push_back({cur_line, uint32_t(pc * 2), "mixed_ssa", "UNSUPPORTED_OPCODE", std::to_string(b)});
                return false;
        }
    }

    if (retry_without_sroa) return false;
    if (depth > 0) {
        mp.mark(inline_done_lbl, cur_line);
        if (inline_ret_count == 0) return false;
        out_inline_ret = single_inline_ret;
    }
    return true;
}

} // namespace detail

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs, uint64_t current_watcher_epoch,
    fulmen::substrate::TargetArch target_arch, bool materialize_exec, bool allow_type_hints) {
    using namespace detail;
    using namespace fulmen::substrate;

    auto unit = std::make_shared<CompiledPyUnit>();
    static std::atomic<uint32_t> g_next_id{1};
    unit->code_id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    if (code_obj->co_qualname && PyUnicode_Check(code_obj->co_qualname))
        if (const char* q = PyUnicode_AsUTF8(code_obj->co_qualname)) unit->qualname = q;
    unit->expected_nargs = int(nargs);
    unit->compile_watcher_epoch = current_watcher_epoch;
    unit->compiled_globals = func_obj ? func_obj->func_globals : nullptr;

    if (!func_obj || !code_obj || nargs < 0 || nargs > 8 || code_obj->co_nlocalsplus > 64) {
        unit->artifact.error = "UNSUPPORTED_SIGNATURE";
        return unit;
    }

    const std::vector<ParamHint> hints = allow_type_hints
        ? extract_param_hints(func_obj, code_obj)
        : std::vector<ParamHint>(size_t(code_obj->co_argcount));

    std::unordered_set<std::string> mut_attrs;
    std::vector<bool> mut_params(static_cast<size_t>(nargs), false);
    bool has_self_rec = false;
    scan_mutations(func_obj, 0, mut_attrs, mut_params, has_self_rec);

    // Pass 1: L1-Tiled Google Highway Strip-Mined Loop (`8 KiB` / 1024-double tiles)
    if (try_compile_tiled_loop(func_obj, code_obj, hints, sample_args, nargs, target_arch, materialize_exec, *unit)) {
        for (const auto& h : hints) if (h.kind != HintKind::None) unit->used_type_hints = true;
        return unit;
    }

    // Pass 2: Dual-Entry Unboxed Self-Recursion (`CallSelfI64` / `CallSelfF64`)
    if (has_self_rec && try_compile_unboxed_recursion(func_obj, code_obj, hints, sample_args, nargs, target_arch, materialize_exec, *unit)) {
        return unit;
    }

    // Pass 3: Universal Mixed-Mode Speculative Bytecode-to-Unified64 Compiler
    bool box_joins = false;
    bool en_sroa = true;
    for (int attempt = 0; attempt < 3; ++attempt) {
        auto fresh = std::make_shared<CompiledPyUnit>();
        fresh->code_id = unit->code_id;
        fresh->qualname = unit->qualname;
        fresh->expected_nargs = unit->expected_nargs;
        fresh->compile_watcher_epoch = unit->compile_watcher_epoch;
        fresh->compiled_globals = unit->compiled_globals;

        MixedSsaCompiler comp(func_obj, code_obj, *fresh, box_joins, en_sroa);
        comp.cur_line = uint32_t(code_obj->co_firstlineno);
        comp.mp.num_params = 4;
        comp.v_args = comp.mp.new_vreg(false);
        comp.v_nargs = comp.mp.new_vreg(false);
        comp.v_ctx = comp.mp.new_vreg(false);
        comp.v_bail = comp.mp.new_vreg(false);
        comp.v_ref_mark = comp.mp.new_vreg(false);
        comp.v_ret_obj = comp.mp.new_vreg(false);

        comp.lbl_func_ret = comp.mp.new_label();
        uint16_t lbl_entry_bail = comp.mp.new_label();
        comp.lbl_bail_type = comp.mp.new_label();
        comp.lbl_bail_ovf = comp.mp.new_label();
        comp.lbl_raise_div0 = comp.mp.new_label();
        comp.lbl_callee_exc = comp.mp.new_label();

        const BytecodeCfg root_cfg = analyze_bytecode_cfg(code_obj);
        uint64_t root_join_live = 0;
        for (Py_ssize_t jpc : root_cfg.join_pcs)
            if (auto it = root_cfg.live_in.find(jpc); it != root_cfg.live_in.end()) root_join_live |= it->second;
        uint64_t must_pyslot_mask = 0;
        rt::for_each_bytecode(code_obj, [&](const rt::DecodedBc& ins) {
            if ((ins.base_op == LOAD_FAST_CHECK || ins.base_op == LOAD_FAST_AND_CLEAR) && ins.arg >= 0 && ins.arg < 64)
                must_pyslot_mask |= (1ULL << ins.arg);
            return true;
        });

        std::vector<BVal> init_args(static_cast<size_t>(nargs));
        std::vector<LocalHome> root_homes(static_cast<size_t>(nargs));
        fresh->param_types.resize(size_t(nargs), ValType::PyObj);

        // Parameter unboxing & optimistic guards BEFORE nursery setup so fast type-guard bailouts cost ~1ns!
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            uint16_t raw_a = comp.mp.ld_i64(comp.v_args, int32_t(i * 8), comp.cur_line);
            ParamHint ph = (i < Py_ssize_t(hints.size())) ? hints[size_t(i)] : ParamHint{};
            PyObject* sa = sample_args ? sample_args[i] : nullptr;

            auto guard_tp = [&](PyTypeObject* tp, const char* nm) {
                comp.keep_py_ref(reinterpret_cast<PyObject*>(tp));
                comp.mp.br_cmp(CondCode::Ne, comp.mp.ld_i64(raw_a, 8, comp.cur_line),
                               comp.mp.ld_cp(comp.mp.add_const_u64(reinterpret_cast<uint64_t>(tp), nm), comp.cur_line),
                               lbl_entry_bail, comp.cur_line);
            };

            bool handled = false;
            if (ph.kind == HintKind::Float64 && (!sa || PyFloat_CheckExact(sa) || (PyLong_CheckExact(sa) && !PyBool_Check(sa)))) {
                uint16_t fv = emit_unbox_f64(comp.mp, raw_a, comp.ok_slot, lbl_entry_bail, comp.cur_line, true);
                init_args[size_t(i)] = BVal::make_f64(fv);
                fresh->param_types[size_t(i)] = ValType::Float64;
                fresh->used_type_hints = true;
                comp.emit_ssa_rec(SsaOp::ParamFloat64, ValType::Float64);
                handled = true;
            } else if (ph.kind == HintKind::Int64 && (!sa || (PyLong_CheckExact(sa) && !PyBool_Check(sa)))) {
                uint16_t iv = emit_unbox_i64(comp.mp, raw_a, comp.ok_slot, lbl_entry_bail, comp.cur_line);
                init_args[size_t(i)] = BVal::make_i64(iv);
                fresh->param_types[size_t(i)] = ValType::Int64;
                fresh->used_type_hints = true;
                comp.emit_ssa_rec(SsaOp::ParamInt64, ValType::Int64);
                handled = true;
            } else if (ph.kind == HintKind::Bool && (!sa || PyBool_Check(sa))) {
                guard_tp(&PyBool_Type, "PyBool_Type");
                uint16_t bv = comp.mp.new_vreg(false);
                comp.mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = bv, .lhs = raw_a, .rhs = comp.const_pyobj(Py_True, "Py_True"), .py_line = comp.cur_line});
                init_args[size_t(i)] = BVal::make_bool(bv);
                fresh->param_types[size_t(i)] = ValType::Bool;
                fresh->used_type_hints = true;
                comp.emit_ssa_rec(SsaOp::ParamBool, ValType::Bool);
                handled = true;
            } else if ((ph.kind == HintKind::ListF64 || ph.kind == HintKind::ListI64) && (!sa || PyList_CheckExact(sa))) {
                guard_tp(&PyList_Type, "PyList_Type");
                ValType evt = (ph.kind == HintKind::ListF64) ? ValType::Float64 : ValType::Int64;
                init_args[size_t(i)] = BVal::make_obj(raw_a, nullptr, &PyList_Type, evt);
                fresh->used_type_hints = true;
                comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                handled = true;
            } else if (ph.kind == HintKind::ExactClass && ph.cls && (!sa || Py_TYPE(sa) == ph.cls)) {
                guard_tp(ph.cls, ph.cls->tp_name);
                init_args[size_t(i)] = BVal::make_obj(raw_a, nullptr, ph.cls, ValType::Unknown, sa);
                fresh->used_type_hints = true;
                comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                handled = true;
            }

            if (!handled) {
                if (allow_type_hints && sa && PyBool_Check(sa)) {
                    guard_tp(&PyBool_Type, "PyBool_Type");
                    uint16_t bv = comp.mp.new_vreg(false);
                    comp.mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = bv, .lhs = raw_a, .rhs = comp.const_pyobj(Py_True, "Py_True"), .py_line = comp.cur_line});
                    init_args[size_t(i)] = BVal::make_bool(bv);
                    fresh->param_types[size_t(i)] = ValType::Bool;
                    comp.emit_ssa_rec(SsaOp::ParamBool, ValType::Bool);
                } else if (allow_type_hints && sa && PyLong_CheckExact(sa)) {
                    uint16_t iv = emit_unbox_i64(comp.mp, raw_a, comp.ok_slot, lbl_entry_bail, comp.cur_line);
                    init_args[size_t(i)] = BVal::make_i64(iv);
                    fresh->param_types[size_t(i)] = ValType::Int64;
                    comp.emit_ssa_rec(SsaOp::ParamInt64, ValType::Int64);
                } else if (allow_type_hints && sa && PyFloat_CheckExact(sa)) {
                    uint16_t fv = emit_unbox_f64(comp.mp, raw_a, comp.ok_slot, lbl_entry_bail, comp.cur_line, true);
                    init_args[size_t(i)] = BVal::make_f64(fv);
                    fresh->param_types[size_t(i)] = ValType::Float64;
                    comp.emit_ssa_rec(SsaOp::ParamFloat64, ValType::Float64);
                } else if (allow_type_hints && sa && PyList_CheckExact(sa)) {
                    guard_tp(&PyList_Type, "PyList_Type");
                    ValType evt = ValType::Unknown;
                    if (!mut_params[size_t(i)] && Py_SIZE(sa) > 0) {
                        bool af = true, ai = true;
                        Py_ssize_t lim = std::min<Py_ssize_t>(Py_SIZE(sa), 8);
                        for (Py_ssize_t k = 0; k < lim; ++k) {
                            PyObject* el = PyList_GET_ITEM(sa, k);
                            af &= PyFloat_CheckExact(el);
                            ai &= (PyLong_CheckExact(el) && !PyBool_Check(el));
                        }
                        if (af) evt = ValType::Float64;
                        else if (ai) evt = ValType::Int64;
                    }
                    init_args[size_t(i)] = BVal::make_obj(raw_a, nullptr, &PyList_Type, evt);
                    comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                } else if (allow_type_hints && sa && (Py_TYPE(sa)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    guard_tp(Py_TYPE(sa), Py_TYPE(sa)->tp_name);
                    init_args[size_t(i)] = BVal::make_obj(raw_a, nullptr, Py_TYPE(sa), ValType::Unknown, sa);
                    comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                } else {
                    init_args[size_t(i)] = BVal::make_obj(raw_a);
                    comp.emit_ssa_rec(SsaOp::ParamPyObj, ValType::PyObj);
                }
            }
        }

        // Label-anchored hook after entry guards so nursery/pyslot prologue inserts without index arithmetic!
        comp.lbl_prologue_hook = comp.mp.new_label();
        comp.mp.mark(comp.lbl_prologue_hook, comp.cur_line);
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            if (!((root_join_live >> i) & 1ULL)) continue;
            const BVal& ia = init_args[size_t(i)];
            const bool force_ps = ((must_pyslot_mask >> i) & 1ULL) != 0;
            if (!force_ps && ia.kind == BKind::Scalar) {
                root_homes[size_t(i)].kind = (ia.vt == ValType::Float64) ? HomeKind::Float64 : (ia.vt == ValType::Bool ? HomeKind::Bool : HomeKind::Int64);
                root_homes[size_t(i)].vreg = comp.mp.new_vreg(ia.vt == ValType::Float64);
                comp.store_to_home(root_homes[size_t(i)], ia);
            } else if (!force_ps && !((root_cfg.all_defs >> i) & 1ULL)) {
                root_homes[size_t(i)].kind = HomeKind::BorrowedObj;
                root_homes[size_t(i)].vreg = ia.vreg;
                root_homes[size_t(i)].known_const = ia.known_const;
                root_homes[size_t(i)].exact_tp = ia.exact_tp;
                root_homes[size_t(i)].sample_inst = ia.sample_inst;
                root_homes[size_t(i)].elem_vt = ia.elem_vt;
            } else {
                root_homes[size_t(i)].kind = HomeKind::PySlot;
                root_homes[size_t(i)].pyslot = comp.alloc_pyslot();
                root_homes[size_t(i)].exact_tp = ia.exact_tp;
                root_homes[size_t(i)].sample_inst = ia.sample_inst;
                root_homes[size_t(i)].elem_vt = ia.elem_vt;
                comp.store_to_home(root_homes[size_t(i)], ia);
            }
        }

        BVal unused_ret;
        if (!comp.compile_frame(func_obj, code_obj, init_args, root_homes, mut_attrs, 0, unused_ret)) {
            if (comp.retry_without_sroa && en_sroa) { en_sroa = false; continue; }
            if (comp.retry_with_boxed_joins && !box_joins) { box_joins = true; continue; }
            fresh->artifact.error = "UNSUPPORTED_BYTECODE";
            return fresh;
        }

        const bool need_py_frame = comp.used_py_nursery || comp.num_pyslots > 0;
        if (need_py_frame) {
            std::vector<MachInst> pro;
            if (comp.used_py_nursery) {
                pro.push_back(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 0, .dst = comp.v_ref_mark,
                                       .const_idx = comp.mp.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ref_enter), "fulmen_rt_ref_enter"),
                                       .py_line = uint32_t(code_obj->co_firstlineno)});
            }
            if (comp.num_pyslots > 0) {
                uint16_t z = comp.mp.new_vreg(false), sa = comp.mp.new_vreg(false);
                pro.push_back(MachInst{.op = MachOp::MovImm64, .dst = z, .imm64 = 0, .py_line = uint32_t(code_obj->co_firstlineno)});
                pro.push_back(comp.mp.make_slot_addr_inst(sa, comp.pyslot_arr, 0, uint32_t(code_obj->co_firstlineno)));
                for (int s = 0; s < comp.num_pyslots; ++s)
                    pro.push_back(MachInst{.op = MachOp::StoreI64, .lhs = sa, .rhs = z, .imm32 = s * 8, .py_line = uint32_t(code_obj->co_firstlineno)});
            }
            comp.mp.insert_before_label(comp.lbl_prologue_hook, pro);
        }

        auto emit_cleanup = [&](bool cold) {
            if (comp.num_pyslots > 0) {
                uint16_t sa = comp.mp.slot_addr(comp.pyslot_arr, 0, comp.cur_line);
                emit_c_call(comp.mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_clear_pyslots),
                            "fulmen_rt_clear_pyslots", {sa, comp.mp.imm_i64(comp.num_pyslots, comp.cur_line)}, comp.cur_line, cold);
            }
            if (comp.used_py_nursery) {
                emit_c_call(comp.mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_ref_leave),
                            "fulmen_rt_ref_leave", {comp.v_ref_mark}, comp.cur_line, cold);
            }
        };

        // Normal return epilogue (`v_ret_obj` already holds +1 owned reference from `box_owned_ret`)
        comp.mp.mark(comp.lbl_func_ret, comp.cur_line);
        emit_cleanup(false);
        comp.mp.emit({.op = MachOp::RetI64, .lhs = comp.v_ret_obj, .py_line = comp.cur_line});

        // Cold bailout & exception epilogues
        auto emit_bail_epilogue = [&](uint16_t lbl, BailoutReason r, bool clean_frame) {
            comp.mp.mark(lbl, comp.cur_line);
            if (clean_frame) emit_cleanup(true);
            int64_t code = (r == BailoutReason::None) ? 0 : ((int64_t(code_obj->co_firstlineno) << 8) | int64_t(r));
            comp.mp.st_i64(comp.v_bail, 0, comp.mp.imm_i64(code, comp.cur_line), comp.cur_line);
            comp.mp.emit({.op = MachOp::RetI64, .lhs = comp.mp.imm_i64(0, comp.cur_line), .py_line = comp.cur_line});
        };
        comp.mp.mark(comp.lbl_raise_div0, comp.cur_line);
        emit_c_call(comp.mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_raise_div0),
                    "fulmen_rt_raise_div0", {}, comp.cur_line, true);
        comp.mp.jmp(comp.lbl_callee_exc, comp.cur_line);

        emit_bail_epilogue(lbl_entry_bail, BailoutReason::TypeGuardMismatch, false);
        emit_bail_epilogue(comp.lbl_bail_type, BailoutReason::TypeGuardMismatch, need_py_frame);
        emit_bail_epilogue(comp.lbl_bail_ovf, BailoutReason::Int64Overflow, need_py_frame);
        emit_bail_epilogue(comp.lbl_callee_exc, BailoutReason::None, need_py_frame);

        fresh->artifact = compile_mach_program(comp.mp, target_arch, true);
        fresh->const_pool = comp.mp.const_pool;
        if (fresh->artifact.ok() && materialize_exec && target_arch == host_arch())
            fresh->exec_handle = materialize_executable(fresh->artifact, fresh->qualname);
        return fresh;
    }
    return unit;
}

bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept {
    (void)explicit_jit;
    out_has_loop = false;
    if (!co || detail::MixedSsaCompiler::code_uses_frame_reflection(co)) return false;
    bool work = false;
    const bool ok = rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            out_has_loop = true;
            work = true;
        } else if (b == BINARY_OP || b == BINARY_SLICE || b == STORE_SLICE || b == COMPARE_OP || b == CONTAINS_OP ||
                   b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT || b == CALL || b == CALL_KW ||
                   b == LOAD_ATTR || b == STORE_ATTR || b == LOAD_SUPER_ATTR || b == STORE_SUBSCR) {
            work = true;
        } else if (b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                   b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST ||
                   b == STORE_DEREF || b == DELETE_DEREF) {
            return false;
        }
        return true;
    });
    return ok && work;
}

bool verify_cpython_ic_contract(std::string& out_detail) noexcept {
    return rt::verify_cpython_ic_contract(out_detail);
}

} // namespace fulmen::pyjit
