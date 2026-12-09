// SPDX-License-Identifier: MIT
#include "flat_ssa/compiler.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>

#include "ic_recipe.hpp"
#include "swar_object.hpp"

namespace v16::detail {

namespace {

uint16_t emit_ld_ext(MixedSsaCompiler& c, MachOp op, uint16_t lhs, int32_t off) {
    uint16_t dst = c.mp.new_vreg(false);
    c.mp.emit({.op = op, .dst = dst, .lhs = lhs, .imm32 = off, .py_line = c.cur_line});
    return dst;
}

PyTypeObject* resolve_guard_tp(MixedSsaState& st, PyTypeObject* tp, uint32_t exp_ver) {
    PyTypeObject* g = tp ? tp : (st.root_fn ? find_type_by_ver(st.root_fn->func_globals, exp_ver)
                                            : nullptr);
    if (!g && exp_ver != 0u)
        for (PyObject* wd : st.unit.watched_dicts)
            if ((g = find_type_by_ver(wd, exp_ver)) != nullptr) break;
    if (g && (g->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        if (!WatcherGraph::instance().watch_before_read_type(g)) return nullptr;
        st.keep_py_ref(reinterpret_cast<PyObject*>(g));
    }
    return g;
}

enum class GuardMode : uint8_t { TpVerOnly = 0, InlineValues = 1, SwarActive = 2 };

struct ShapeCseEntry {
    uint16_t obj_vreg = kInvalidVReg, ok_vreg = kInvalidVReg, lbl_ceil = 0;
    GuardMode mode = GuardMode::TpVerOnly; uint32_t exp_ver = 0, shape_id = 0; int32_t psym = 0;
};

int32_t resolve_pyslot_sym(const MachProgram& mp, uint16_t py_o) noexcept {
    const size_t n = mp.insts.size(), lo = (n > 16u) ? (n - 16u) : 0u;
    for (size_t i = n; i > lo; --i) {
        const MachInst& ld = mp.insts[i - 1u];
        if (ld.dst != py_o) continue;
        if (ld.op != MachOp::LoadI64 || ld.imm32 != 0) return 0;
        for (size_t j = i - 1u; j > lo; --j) {
            const MachInst& sa = mp.insts[j - 1u];
            if (sa.dst == ld.lhs)
                return (sa.op == MachOp::StackSlotAddr && sa.imm32 <= FrameSlot::kGrowableArray)
                    ? sa.imm32 : 0;
        }
        return 0;
    }
    return 0;
}

bool is_pure_cse_call(const MachProgram& mp, const MachInst& ins) noexcept {
    if (ins.op == MachOp::CallConstPtrBoxF64) return true;
    if (ins.const_idx >= mp.const_pool.size()) return false;
    const uint64_t fn = mp.const_pool[ins.const_idx].raw_bits;
    if (ins.op == MachOp::CallConstPtrF64) {
        for (uint8_t k = 1; k <= 12; ++k)
            if (fn == reinterpret_cast<uint64_t>(libm_fn_ptr(LibmId(k)))) return true;
        return false;
    }
    return ins.op == MachOp::CallConstPtrI64 &&
           (fn == reinterpret_cast<uint64_t>(&v16_rt_box_i64) ||
            fn == reinterpret_cast<uint64_t>(&v16_rt_incref) ||
            fn == reinterpret_cast<uint64_t>(&v16_rt_exc_save) ||
            fn == reinterpret_cast<uint64_t>(&v16_rt_exc_restore));
}

struct ShapeGuardCse {
    struct Snap {
        const MixedSsaCompiler* owner = nullptr;
        const void* mut_ptr = nullptr;
        size_t wf_n = 0, tracked_end = 0, anchor_idx = 0;
        MachOp anchor_op = MachOp::MovImm64;
        uint16_t anchor_dst = kInvalidVReg, op_lbl_floor = 0;
        bool has_anchor = false;
    } s{};
    uint8_t count = 0, evict_pos = 0;
    std::array<ShapeCseEntry, 8> slots{};

    void snap_cursor(const MixedSsaCompiler& c, uint16_t cap = 0xFFFFu) noexcept {
        const size_t n = c.mp.insts.size();
        const MachInst last = n ? c.mp.insts[n - 1u] : MachInst{};
        s = {&c, c.active_mut_attrs, c.unit.watched_funcs.size(), n, n ? (n - 1u) : 0u,
             last.op, last.dst, (cap < c.mp.num_labels) ? cap : c.mp.num_labels, n != 0u};
    }
    void reset(const MixedSsaCompiler& c, uint16_t cap = 0xFFFFu) noexcept {
        count = evict_pos = 0; snap_cursor(c, cap);
    }
    template <typename Pred>
    void drop_if(Pred&& pred) noexcept {
        uint8_t w = 0;
        for (uint8_t i = 0; i < count; ++i) if (!pred(slots[i])) slots[w++] = slots[i];
        if (evict_pos >= (count = w)) evict_pos = 0;
    }
    void sync(MixedSsaCompiler& c, uint16_t cap = 0xFFFFu) noexcept {
        if (s.owner != &c || s.mut_ptr != c.active_mut_attrs ||
            s.wf_n != c.unit.watched_funcs.size() || c.mp.insts.size() < s.tracked_end ||
            (s.has_anchor && (s.anchor_idx >= c.mp.insts.size() ||
                              c.mp.insts[s.anchor_idx].op != s.anchor_op ||
                              c.mp.insts[s.anchor_idx].dst != s.anchor_dst)))
            return reset(c, cap);
        if (count == 0) return snap_cursor(c, cap);
        uint16_t sa_vr = kInvalidVReg; int32_t sa_sym = 0;
        for (size_t i = s.tracked_end; i < c.mp.insts.size(); ++i) {
            const MachInst ins = c.mp.insts[i];
            if (ins.op == MachOp::StackSlotAddr) { sa_vr = ins.dst; sa_sym = ins.imm32; }
            if (ins.dst != kInvalidVReg)
                drop_if([d = ins.dst](const auto& e) { return e.obj_vreg == d || e.ok_vreg == d; });
            if (ins.op == MachOp::StoreI64 && ins.imm32 == 0) {
                const int32_t sym = (ins.lhs == sa_vr) ? sa_sym : 0;
                drop_if([sym](const auto& e) { return e.psym < 0 && (!sym || e.psym == sym); });
            }
            if (ins.op == MachOp::Label || ins.op == MachOp::Jump)
                drop_if([t = ins.target_label](const auto& e) { return t < e.lbl_ceil; });
            if (count == 0 || ins.op == MachOp::RetI64 || ins.op == MachOp::RetF64)
                return reset(c, cap);
            if ((K_MACH_OP_TABLE[uint8_t(ins.op)].flags & mach_op_flags::CALL_WITH_ARGS) != 0u &&
                !is_pure_cse_call(c.mp, ins)) {
                if (ins.is_cold_call == 0) return reset(c, cap);
                std::array<MachInst, 8> z{};
                for (uint8_t k = 0; k < count; ++k)
                    z[k] = {.op = MachOp::MovImm64, .dst = slots[k].ok_vreg};
                (void)c.mp.insts.insert_at(i + 1u, {z.data(), count});
                i += count;
            }
        }
        snap_cursor(c, cap);
    }
};

thread_local ShapeGuardCse g_shape_cse;

void emit_swar_active_gate(MixedSsaCompiler& c, uint16_t py_o,
                           const swar::SwarShapeDescriptor& sh, uint16_t fail_lbl) {
    c.br_nz(c.mp.ld_i64(py_o, abi::MANAGED_DICT_OFF, c.cur_line), fail_lbl);
    uint16_t hdr = c.mp.and_imm(c.mp.ld_i64(py_o, abi::PYOBJECT_SIZE, c.cur_line),
                                ic::SWAR_HDR_DCT8_MASK, c.cur_line);
    c.mp.br_cmp(CondCode::Ne, hdr, c.mp.imm_i64(int64_t(ic::expected_swar_header_masked(sh)),
                                                c.cur_line), fail_lbl, c.cur_line);
}

void emit_cse_shape_guard(MixedSsaCompiler& c, uint16_t py_o, PyTypeObject* guard_tp, uint32_t ver,
                          GuardMode mode, const swar::SwarShapeDescriptor* sh, uint16_t fail_lbl) {
    const uint32_t sh_id = (mode == GuardMode::SwarActive && sh) ? sh->shape_id : 0u;
    const int32_t psym = resolve_pyslot_sym(c.mp, py_o);
    int upd = -1;
    for (uint8_t i = 0; i < g_shape_cse.count; ++i) {
        const auto& e = g_shape_cse.slots[i];
        if ((e.obj_vreg != py_o && !(psym < 0 && e.psym == psym)) || e.exp_ver != ver) continue;
        if (mode == GuardMode::TpVerOnly || (e.mode == mode && e.shape_id == sh_id))
            return c.br_z(e.ok_vreg, fail_lbl);
        upd = int(i);
    }
    uint16_t ok_v = c.mp.new_vreg(false); c.mov_imm(ok_v, 1);
    uint16_t otp = c.emit_guard_tp_ver(py_o, ver, fail_lbl);
    if (mode == GuardMode::InlineValues) c.emit_inline_values_guard(py_o, otp, guard_tp, fail_lbl);
    else if (mode == GuardMode::SwarActive && sh) emit_swar_active_gate(c, py_o, *sh, fail_lbl);
    ShapeCseEntry ne{py_o, ok_v, g_shape_cse.s.op_lbl_floor, mode, ver, sh_id, psym};
    if (upd >= 0) g_shape_cse.slots[size_t(upd)] = ne;
    else if (g_shape_cse.count < 8u) g_shape_cse.slots[g_shape_cse.count++] = ne;
    else {
        g_shape_cse.slots[g_shape_cse.evict_pos] = ne;
        g_shape_cse.evict_pos = uint8_t((g_shape_cse.evict_pos + 1u) & 7u);
    }
}

uint16_t emit_swar_slot_tag(MixedSsaCompiler& c, uint16_t py_o, uint16_t idx, uint16_t& tags) {
    tags = c.mp.ld_i64(py_o, abi::PYOBJECT_SIZE + 8, c.cur_line);
    return c.mp.and_imm(idx ? c.mp.sh_imm(ShiftKind::ShrU, tags, int32_t(2u * idx), c.cur_line)
                            : tags, 3, c.cur_line);
}

struct PreppedAttr {
    uint16_t py_o = kInvalidVReg; rt::IcAttrHint ic{}; uint32_t exp_ver = 0;
    PyTypeObject* guard_tp = nullptr; ic::IcRecipe rec{};
};

PreppedAttr prep_attr_op(MixedSsaCompiler& c, const BVal& obj, PyObject* anm, uint8_t raw_op,
                         const v16::core::CoreCodeUnit* cp, bool for_store) {
    PreppedAttr p{c.box_val(obj), rt::read_ic_attr(raw_op, cp), 0u, nullptr, {}};
    g_shape_cse.sync(c);
    p.exp_ver = p.ic.valid ? p.ic.tp_ver : (obj.exact_tp ? obj.exact_tp->tp_version_tag : 0u);
    p.guard_tp = resolve_guard_tp(c, obj.exact_tp, p.exp_ver);
    if (p.guard_tp)
        p.rec = for_store ? ic::build_setattr_recipe(p.guard_tp, anm)
                          : ic::build_getattr_recipe(p.guard_tp, anm);
    if (p.rec.valid()) p.exp_ver = p.rec.guarded_ver;
    return p;
}

} // namespace

void MixedSsaCompiler::emit_method_unshadowed_guard(uint16_t self_o, uint16_t otp,
                                                    PyTypeObject* guard_cls, PyObject* mname,
                                                    uint16_t slow_lbl) {
    g_shape_cse.reset(*this);
    if (guard_cls) {
        const ic::IcRecipe mr = ic::build_method_recipe(guard_cls, mname);
        if (!mr.valid()) { mp.jmp(slow_lbl, cur_line); return; }
        if (mr.shadow_mode == ic::IcMethodShadowMode::NoInstanceDict) return;
        if (mr.shadow_mode == ic::IcMethodShadowMode::SwarNegCache && mr.swar_shape) {
            emit_swar_active_gate(*this, self_o, *mr.swar_shape, slow_lbl);
            if (mr.shadow_match_idx >= 0) {
                uint16_t tags = 0;
                br_nz(emit_swar_slot_tag(*this, self_o, uint16_t(mr.shadow_match_idx), tags),
                      slow_lbl);
            }
            return;
        }
#if !defined(Py_GIL_DISABLED)
        if (mr.shadow_mode == ic::IcMethodShadowMode::InlineNegCache) {
            emit_inline_values_guard(self_o, otp, guard_cls, slow_lbl);
            uint16_t cur_dk = mp.ld_i64(otp, abi::PYHEAPTYPE_CACHED_KEYS_OFF, cur_line);
            mp.br_cmp(CondCode::Ne, cur_dk, ld_cp_ptr(mr.shadow_dk_ptr, "ht_cached_keys"),
                      slow_lbl, cur_line);
            if (mr.shadow_match_idx >= 0)
                br_nz(mp.ld_i64(self_o, mr.shadow_val_off, cur_line), slow_lbl);
            else if (mr.shadow_dk_ver != 0u)
                mp.br_cmp_imm(CondCode::Ne,
                              emit_ld_ext(*this, MachOp::LoadU32, cur_dk, mr.shadow_dk_ver_off),
                              int32_t(mr.shadow_dk_ver), slow_lbl, cur_line);
            else
                mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(cur_dk, mr.shadow_nentries_off, cur_line),
                              int32_t(mr.shadow_nentries), slow_lbl, cur_line);
            return;
        }
#endif
    } else {
        mp.br_cmp(CondCode::Ne, mp.ld_i64(otp, abi::PYTYPE_GETATTRO_OFF, cur_line),
                  ld_cp_ptr(reinterpret_cast<const void*>(&PyObject_GenericGetAttr),
                            "PyObject_GenericGetAttr"), slow_lbl, cur_line);
    }
    br_z(call_rt(&v16_rt_method_unshadowed, "v16_rt_method_unshadowed",
                 {self_o, const_pyobj(mname, "mname")}), slow_lbl);
}

AttrPicSite* MixedSsaCompiler::alloc_attr_pic(PyObject* attr_name, PyTypeObject* seed_tp) {
    auto pic = std::make_unique<AttrPicSite>();
    pic->attr_name = keep_py_ref(attr_name);
    if (seed_tp && seed_tp->tp_version_tag != 0u) {
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
        (void)ic::populate_attr_pic_entry(*pic, 0, seed_tp, false);
    }
    unit.attr_pics.push_back(std::move(pic));
    return unit.attr_pics.back().get();
}

MethPicSite* MixedSsaCompiler::alloc_meth_pic(PyObject* meth_name, PyTypeObject* seed_tp,
                                              PyFunctionObject* seed_fn, uint32_t seed_ver) {
    auto pic = std::make_unique<MethPicSite>();
    pic->meth_name = keep_py_ref(meth_name);
    if (seed_tp && seed_fn && seed_ver != 0u &&
        (seed_tp->tp_getattro == PyObject_GenericGetAttr || swar::has_swar_getattro(seed_tp))) {
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
        keep_py_ref(reinterpret_cast<PyObject*>(seed_fn));
        (void)ic::populate_meth_pic_entry(*pic, 0, seed_tp, seed_fn);
    }
    unit.meth_pics.push_back(std::move(pic));
    return unit.meth_pics.back().get();
}

void MixedSsaCompiler::emit_attr_store_guard(uint16_t py_o, PyTypeObject* tp, uint32_t exp_ver,
                                             bool is_slot, uint16_t fail_lbl) {
    g_shape_cse.sync(*this, fail_lbl);
    emit_cse_shape_guard(*this, py_o, tp, exp_ver,
                         is_slot ? GuardMode::TpVerOnly : GuardMode::InlineValues, nullptr,
                         fail_lbl);
}

bool MixedSsaCompiler::eval_load_attr_bc(const BVal& obj, PyObject* anm, bool is_meth,
                                         uint8_t raw_op, const v16::core::CoreCodeUnit* cp,
                                         int depth, ArenaVec<BVal>& stk) {
    if (obj.known_const && PyModule_Check(obj.known_const)) {
        PyObject* md = PyModule_GetDict(obj.known_const);
        PyObject* mv = nullptr;
        if (md && PyDict_CheckExact(md) &&
            WatcherGraph::instance().watched_dict_lookup(md, anm, mv) && mv) {
            unit.watched_dict_keys.push_back({md, anm, mv});
            const BVal cv = load_const_val(mv);
            Py_DECREF(mv);
            return stk.push_back(cv) && (!is_meth || stk.push_back(BVal::make_null()));
        }
        Py_XDECREF(mv);
    }
    if (!is_meth) return stk.push_back(eval_load_attr(obj, anm, raw_op, cp));
    auto push_mt = [&](PyFunctionObject* fn, uint32_t ver) {
        BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
        mt.meth_fn = fn; mt.meth_tp_ver = ver;
        return stk.push_back(mt) && stk.push_back(obj);
    };
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        const auto& st = sroa_objs[size_t(obj.sroa_id)];
        if (st.cls->tp_getattro == PyObject_GenericGetAttr && st.schema.index_of(anm) < 0)
            if (PyObject* mfn = _PyType_Lookup(st.cls, anm); mfn && PyFunction_Check(mfn))
                return stk.push_back(BVal::make_obj(const_pyobj(mfn, "sroa_meth"), mfn)) &&
                       stk.push_back(obj);
    }
    if (obj.kind == BKind::PyObj && obj.exact_tp &&
        (obj.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        const ic::IcRecipe mr = ic::build_method_recipe(obj.exact_tp, anm);
        auto* mco = mr.method_fn ? reinterpret_cast<PyCodeObject*>(mr.method_fn->func_code)
                                 : nullptr;
        if (mr.valid() && mr.method_fn && can_inline_callee(mr.method_fn, mco, depth + 1))
            return push_mt(mr.method_fn, mr.guarded_ver);
    }
    rt::IcMethHint mh = (obj.kind == BKind::PyObj) ? rt::read_ic_method(raw_op, cp)
                                                   : rt::IcMethHint{};
    return push_mt(mh.valid ? mh.fn : nullptr, mh.valid ? mh.tp_ver : 0u);
}

BVal MixedSsaCompiler::eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op,
                                      const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (const size_t* pit = anm.empty() ? nullptr : promoted_self_map.find(anm)) {
            const auto& pf = promoted_self_fields[*pit];
            ++unit.fast_ops;
            return (pf.vt == ValType::Float64) ? BVal::make_f64(pf.vreg)
                 : (pf.vt == ValType::Bool)    ? BVal::make_bool(pf.vreg) : BVal::make_i64(pf.vreg);
        }
        if (const BVal* hit = anm.empty() ? nullptr : hoisted_self_attrs.find(anm))
            return ++unit.fast_ops, *hit;
    }
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        const auto& st = sroa_objs[size_t(obj.sroa_id)];
        if (int fidx = st.schema.index_of(attr_name); fidx >= 0 && st.init[size_t(fidx)])
            return st.fields[size_t(fidx)];
    }
    PyTypeObject* tp = obj.exact_tp;
    if (tp && active_mut_attrs && PyUnicode_Check(attr_name) &&
        !ic::build_getattr_recipe(tp, attr_name).valid()) {
        const std::string_view sv = rt::py_unicode_sv(attr_name);
        if (!sv.empty() && !active_mut_attrs->contains(sv)) {
            PyObject* cv = _PyType_Lookup(tp, attr_name);
            if (cv && (PyFloat_CheckExact(cv) || is_exact_py_int(cv)) && can_bail() &&
                tp->tp_getattro == PyObject_GenericGetAttr &&
                !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
                emit_guard_type(box_val(obj), tp, lbl_bail_type);
                return load_const_val(cv);
            }
        }
    }

    const auto [py_o, ic, exp_ver, guard_tp, rec] =
        prep_attr_op(*this, obj, attr_name, raw_op, cache_ptr, false);
    AttrPicSite* pic = alloc_attr_pic(attr_name, guard_tp);
    const int fb_slot = alloc_pyslot();
    ++unit.fast_ops;
    auto call_pic_getattr = [&](uint16_t pv, bool cold) {
        return call_rt_nz(&v16_rt_pic_getattr, "v16_rt_pic_getattr",
                          {py_o, pv, mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line)}, cold);
    };
    const AttrHint ah = guard_tp ? infer_class_attr_hint(guard_tp, attr_name) : AttrHint{};
    PyTypeObject* attr_tp = ah.cls;
    PyTypeObject* attr_etp = nullptr;
    ValType attr_evt = ValType::Unknown;
    uint8_t attr_epid = 0;
    auto classify_live_obj = [&](PyObject* fv) {
        if (fv && fv != Py_None) {
            const auto* dp = reinterpret_cast<const void* const*>(
                reinterpret_cast<const char*>(fv) + abi::PYARRAY_DESCR_OFF);
            if (rt::get_array_type() && Py_TYPE(fv) == rt::get_array_type() &&
                *dp == rt::get_array_double_descr()) {
                attr_tp = rt::get_array_type(); attr_evt = ValType::Float64;
            } else if (PyList_CheckExact(fv) && Py_SIZE(fv) > 0) {
                attr_tp = &PyList_Type;
                classify_list_elems(fv, true, attr_evt, attr_etp, attr_epid);
                if (attr_evt == ValType::Unknown) attr_evt = sample_list_elem_vt(fv);
            } else if (PyBytes_CheckExact(fv)) attr_tp = &PyBytes_Type;
            else if (PyByteArray_CheckExact(fv)) attr_tp = &PyByteArray_Type;
            else if (PyUnicode_CheckExact(fv)) attr_tp = &PyUnicode_Type;
            else if (PyDict_CheckExact(fv)) attr_tp = &PyDict_Type;
            else if (!attr_tp && (Py_TYPE(fv)->tp_flags & Py_TPFLAGS_HEAPTYPE))
                attr_tp = Py_TYPE(fv);
        }
        if (attr_tp && (attr_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
            !WatcherGraph::instance().watch_before_read_type(attr_tp))
            attr_tp = nullptr;
    };
    auto make_attr_obj = [&](uint16_t v, PyTypeObject* rtp, ValType evt) {
        BVal b = make_borrowed_obj(v, rtp, evt);
        if (rtp == &PyList_Type) { b.elem_tp = attr_etp; b.elem_poly_id = attr_epid; }
        return b;
    };

#if !defined(Py_GIL_DISABLED)
    if (exp_ver != 0u && rec.valid() && rec.storage == ic::IcAttrStorage::SwarSlot &&
        rec.swar_shape) {
        constexpr uint8_t kMInt = 1u << uint8_t(abi::SwarTag::Int64);
        constexpr uint8_t kMFlt = 1u << uint8_t(abi::SwarTag::Float64);
        constexpr uint8_t kMObj = 1u << uint8_t(abi::SwarTag::PyObj);
        const uint8_t obs_m = (rec.slot_idx < abi::SWAR_MAX_SLOTS)
            ? rec.swar_shape->observed_tag_mask[rec.slot_idx].load(std::memory_order_relaxed) : 0u;
        ValType swar_vt = ah.vt;
        PyObject* live_sw = nullptr;
        if (guard_tp && obj.sample_inst && Py_TYPE(obj.sample_inst) == guard_tp) {
            const auto si = swar::inspect_object(obj.sample_inst);
            if (si.is_swar_instance && si.inline_active && !si.has_managed_dict) {
                const auto ltag = abi::swar_get_tag(si.slot_tags, rec.slot_idx);
                if (swar_vt == ValType::PyObj && ltag == abi::SwarTag::Float64)
                    swar_vt = ValType::Float64;
                else if (swar_vt == ValType::PyObj && ltag == abi::SwarTag::Int64)
                    swar_vt = ValType::Int64;
                else if (ltag == abi::SwarTag::PyObj) {
                    live_sw = *reinterpret_cast<PyObject* const*>(
                        reinterpret_cast<const char*>(obj.sample_inst) + rec.byte_off);
                    if (swar_vt == ValType::PyObj && live_sw && PyBool_Check(live_sw))
                        swar_vt = ValType::Bool;
                }
            }
        }
        classify_live_obj(live_sw);
        if (swar_vt == ValType::PyObj && !attr_tp) {
            if ((obs_m & kMFlt) && !(obs_m & kMInt)) swar_vt = ValType::Float64;
            else if (obs_m & kMInt) swar_vt = ValType::Int64;
        }
        const bool swar_null = ah.nullable || ((obs_m & kMObj) != 0u);
        uint16_t slow_lbl = mp.new_label(), tags = 0;
        emit_cse_shape_guard(*this, py_o, guard_tp, exp_ver, GuardMode::SwarActive,
                             rec.swar_shape, slow_lbl);
        uint16_t tag = emit_swar_slot_tag(*this, py_o, rec.slot_idx, tags);
        auto ld_cold_pic = [&] { return call_pic_getattr(ld_cp_ptr(pic, "attr_pic"), true); };
        if (swar_vt == ValType::Float64) {
            mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::Float64), slow_lbl, cur_line);
            uint16_t fast_f = mp.ld_f64(py_o, rec.byte_off, cur_line);
            if (can_bail() && !swar_null)
                return BVal::make_f64(join_vreg(true, fast_f, slow_lbl, [&] {
                    return emit_unbox_f64(mp, ld_cold_pic(), ok_slot, lbl_bail_type, cur_line,
                                          true);
                }));
            return join_maybe_f64(fast_f, slow_lbl,
                                  [&] { return emit_inline_incref(ld_cold_pic()); });
        }
        if (swar_vt == ValType::Int64) {
            if (can_bail() && !swar_null) {
                mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::Int64), slow_lbl, cur_line);
                return BVal::make_i64(join_vreg(false, mp.ld_i64(py_o, rec.byte_off, cur_line),
                                                slow_lbl, [&] {
                    return emit_unbox_i64(mp, ld_cold_pic(), ok_slot, lbl_bail_type, cur_line);
                }));
            }
            uint16_t done_i = mp.new_label();
            uint16_t out_i = mp.new_vreg(false), out_o = mp.new_vreg(false);
            uint16_t miss_i = swar_null ? mp.new_label() : slow_lbl;
            mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::Int64), miss_i, cur_line);
            mov_i64(out_i, mp.ld_i64(py_o, rec.byte_off, cur_line));
            mov_imm(out_o, 0); mp.jmp(done_i, cur_line);
            if (swar_null) {
                mp.mark(miss_i, cur_line);
                mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::PyObj), slow_lbl, cur_line);
                uint16_t sv = mp.ld_i64(py_o, rec.byte_off, cur_line);
                store_pyslot(fb_slot, sv);
                mov_imm(out_i, 0); mov_i64(out_o, sv); mp.jmp(done_i, cur_line);
            }
            mp.mark(slow_lbl, cur_line);
            mov_imm(out_i, 0);
            mov_i64(out_o, ld_cold_pic());
            mp.mark(done_i, cur_line);
            return BVal::make_guarded_i64(out_i, out_o);
        }
        uint16_t chk_i64 = mp.new_label(), done_lbl = mp.new_label(), loaded = mp.new_vreg(false);
        mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::PyObj), chk_i64, cur_line);
        mov_i64(loaded, mp.ld_i64(py_o, rec.byte_off, cur_line)); mp.jmp(done_lbl, cur_line);
        mp.mark(chk_i64, cur_line);
        mp.br_cmp_imm(CondCode::Ne, tag, int32_t(abi::SwarTag::Int64), slow_lbl, cur_line);
        mov_i64(loaded, box_val(BVal::make_i64(mp.ld_i64(py_o, rec.byte_off, cur_line))));
        mp.jmp(done_lbl, cur_line);
        mp.mark(slow_lbl, cur_line); mov_i64(loaded, ld_cold_pic()); mp.mark(done_lbl, cur_line);
        if (can_bail() && !ah.nullable && swar_vt == ValType::Bool) {
            emit_guard_type(loaded, &PyBool_Type, lbl_bail_type, "PyBool_Type");
            return BVal::make_bool(cmp_i64(CondCode::Eq, loaded, const_pyobj(Py_True, "Py_True")));
        }
        PyTypeObject* rtp = ah.nullable ? nullptr : (swar_vt == ValType::Int64) ? &PyLong_Type
                          : (swar_vt == ValType::Bool) ? &PyBool_Type : attr_tp;
        return make_attr_obj(loaded, rtp, ah.nullable ? ValType::Unknown : attr_evt);
    }
#endif

    const bool has_rec = rec.valid() && rec.storage != ic::IcAttrStorage::SwarSlot;
    const bool is_slot = has_rec ? (rec.storage == ic::IcAttrStorage::FixedSlot) : ic.is_slot;
#if defined(Py_GIL_DISABLED)
    const bool can_inl_ld = is_slot;
#else
    const bool can_inl_ld = true;
#endif
    if (exp_ver != 0u && can_inl_ld && (has_rec || (!rec.valid() && ic.valid))) {
        const int32_t off = has_rec ? rec.byte_off : ic.byte_offset;
        ValType unbox_vt = ValType::Unknown;
        PyObject* live_fv = (guard_tp && obj.sample_inst && Py_TYPE(obj.sample_inst) == guard_tp &&
                             has_rec)
            ? peek_live_attr_value(obj.sample_inst, {true, is_slot, true, rec.slot_idx, off})
            : nullptr;
        classify_live_obj(live_fv);
        if (guard_tp && can_bail() && !ah.nullable) {
            if (ah.vt == ValType::Float64 || ah.vt == ValType::Int64) unbox_vt = ah.vt;
            else if (live_fv && PyFloat_CheckExact(live_fv)) unbox_vt = ValType::Float64;
        }
        uint16_t slow_lbl = mp.new_label();
        emit_cse_shape_guard(*this, py_o, guard_tp, exp_ver,
                             is_slot ? GuardMode::TpVerOnly : GuardMode::InlineValues, nullptr,
                             slow_lbl);
        uint16_t fv = mp.ld_i64(py_o, off, cur_line);
        br_z(fv, slow_lbl);
        uint16_t loaded = join_vreg(false, fv, slow_lbl, [&] {
            return call_pic_getattr(ld_cp_ptr(pic, "attr_pic"), true);
        });
        if (unbox_vt == ValType::Float64)
            return BVal::make_f64(emit_unbox_f64(mp, loaded, ok_slot, lbl_bail_type, cur_line,
                                                 true));
        if (unbox_vt == ValType::Int64)
            return BVal::make_i64(emit_unbox_i64(mp, loaded, ok_slot, lbl_bail_type, cur_line));
        return make_attr_obj(loaded, ah.nullable ? nullptr : attr_tp,
                             ah.nullable ? ValType::Unknown : attr_evt);
    }

    uint16_t pic_v = ld_cp_ptr(pic, "attr_pic");
#if !defined(Py_GIL_DISABLED)
    uint16_t slow_pic = mp.new_label();
    uint16_t otp = mp.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, cur_line);
    mp.br_cmp(CondCode::Ne, otp,
              mp.ld_i64(pic_v, int32_t(offsetof(AttrPicSite, fast_i16_tp)), cur_line),
              slow_pic, cur_line);
    uint16_t e_ver = emit_ld_ext(*this, MachOp::LoadU32, pic_v,
                                 int32_t(offsetof(AttrPicSite, fast_i16_ver)));
    mp.br_cmp(CondCode::Ne, emit_ld_ext(*this, MachOp::LoadU32, otp, rt::kTpVersionOff), e_ver,
              slow_pic, cur_line);
    br_nz(mp.ld_i64(py_o, abi::MANAGED_DICT_OFF, cur_line), slow_pic);
    br_z(emit_ld_ext(*this, MachOp::LoadU8, py_o, abi::PYOBJECT_SIZE + abi::PYDICTV_VALID_OFF),
         slow_pic);
    uint16_t boff = emit_ld_ext(*this, MachOp::LoadS32, pic_v,
                                int32_t(offsetof(AttrPicSite, fast_i16_off)));
    uint16_t fv0 = mp.ld_i64(mp.bin_i64(MachOp::AddI64, py_o, boff, cur_line), 0, cur_line);
    br_z(fv0, slow_pic);
    return make_borrowed_obj(join_vreg(false, fv0, slow_pic, [&] {
        return call_pic_getattr(pic_v, true);
    }));
#else
    return make_borrowed_obj(call_pic_getattr(pic_v, false));
#endif
}

void MixedSsaCompiler::eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val,
                                       uint8_t raw_op, const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (const size_t* pit = anm.empty() ? nullptr : promoted_self_map.find(anm)) {
            auto& pf = promoted_self_fields[*pit];
            if (val.kind == BKind::Scalar && pf.vt == ValType::Float64) {
                mov_f64(pf.vreg, to_f64(val)); pf.mutated = true; ++unit.fast_ops; return;
            }
            if (val.kind == BKind::Scalar && (pf.vt == ValType::Int64 || pf.vt == ValType::Bool) &&
                (val.vt == ValType::Int64 || val.vt == ValType::Bool)) {
                mov_i64(pf.vreg, val.vreg); pf.mutated = true; ++unit.fast_ops; return;
            }
            retry_without_self_promote = true;
        }
    }
    if (obj.kind == BKind::VirtStruct && obj.sroa_id >= 0 && obj.sroa_id < int(sroa_objs.size())) {
        auto& st = sroa_objs[size_t(obj.sroa_id)];
        if (int fidx = st.schema.index_of(attr_name); fidx >= 0) {
            st.fields[size_t(fidx)] = val; st.init[size_t(fidx)] = true; return;
        }
    }
    seen_side_effect = true;
    const auto [py_o, ic, exp_ver, guard_tp, rec] =
        prep_attr_op(*this, obj, attr_name, raw_op, cache_ptr, true);
    auto pic_st = [&] { return ld_cp_ptr(alloc_attr_pic(attr_name, guard_tp), "attr_pic_st"); };
    const bool is_gs = (val.kind == BKind::GuardedScalar);
    const bool is_f64 = (val.kind == BKind::Scalar || is_gs) && val.vt == ValType::Float64;
    const bool is_i64 = (val.kind == BKind::Scalar || is_gs) && val.vt == ValType::Int64;
    const bool is_imm_obj = (val.kind == BKind::Scalar && val.vt == ValType::Bool) ||
                            (val.known_const == Py_None);
    auto emit_pic_store = [&](bool cold) {
        uint16_t pv = pic_st();
        if (is_f64 && (cold || !is_gs))
            (void)call_rt_nz(&v16_rt_pic_setattr_f64, "v16_rt_pic_setattr_f64",
                             {py_o, pv, bitcast_f64_i64(val.vreg)}, cold);
        else if (is_i64 && (cold || !is_gs))
            (void)call_rt_nz(&v16_rt_pic_setattr_i64, "v16_rt_pic_setattr_i64",
                             {py_o, pv, val.vreg}, cold);
        else
            (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr",
                             {py_o, pv, (val.known_const == Py_None) ? const_pyobj(Py_None, "None")
                                      : (val.kind == BKind::PyObj)   ? val.vreg : box_val(val)},
                             cold);
    };
    auto emit_gs_tail = [&](uint16_t fb_mobj, uint16_t st_done) {
        if (is_gs) {
            mp.jmp(st_done, cur_line); mp.mark(fb_mobj, cur_line);
            (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr",
                             {py_o, pic_st(), val.aux_v1}, true);
        }
        mp.mark(st_done, cur_line);
    };

#if !defined(Py_GIL_DISABLED)
    if (exp_ver != 0u && rec.valid() && rec.storage == ic::IcAttrStorage::SwarSlot &&
        rec.swar_shape && (is_f64 || is_i64 || is_imm_obj)) {
        uint16_t fb_swar = mp.new_label(), wr_ok = mp.new_label(), st_done = mp.new_label();
        uint16_t fb_mobj = is_gs ? mp.new_label() : kInvalidVReg;
        if (is_gs) br_nz(val.aux_v1, fb_mobj);
        emit_cse_shape_guard(*this, py_o, guard_tp, exp_ver, GuardMode::SwarActive,
                             rec.swar_shape, fb_swar);
        uint16_t tags = 0, old_tag = emit_swar_slot_tag(*this, py_o, rec.slot_idx, tags);
        mp.br_cmp_imm(CondCode::Ne, old_tag, int32_t(abi::SwarTag::PyObj), wr_ok, cur_line);
        uint16_t rc32 = emit_ld_ext(*this, MachOp::LoadS32, mp.ld_i64(py_o, rec.byte_off, cur_line),
                                    int32_t(offsetof(PyObject, ob_refcnt)));
        mp.br_cmp_imm(CondCode::Ge, rc32, 0, fb_swar, cur_line);
        mp.mark(wr_ok, cur_line);
        const uint32_t sh = 2u * rec.slot_idx;
        const abi::SwarTag ntag = is_f64 ? abi::SwarTag::Float64
                                : is_i64 ? abi::SwarTag::Int64 : abi::SwarTag::PyObj;
        if (rec.slot_idx < abi::SWAR_MAX_SLOTS) {
            rec.swar_shape->observed_tag_mask[rec.slot_idx].fetch_or(
                uint8_t(1u << uint8_t(ntag)), std::memory_order_relaxed);
        }
        if (is_f64) mp.st_f64(py_o, rec.byte_off, val.vreg, cur_line);
        else mp.st_i64(py_o, rec.byte_off, is_i64 ? val.vreg
                       : (val.known_const == Py_None) ? const_pyobj(Py_None, "None")
                       : select_i64(const_pyobj(Py_True, "Py_True"),
                                    const_pyobj(Py_False, "Py_False"), val.vreg), cur_line);
        uint16_t clr = (ntag == abi::SwarTag::PyObj) ? tags
            : mp.bin_i64(MachOp::AndI64, tags, mp.imm_i64(int64_t(~(3ULL << sh)), cur_line),
                         cur_line);
        mp.st_i64(py_o, abi::PYOBJECT_SIZE + 8,
                  mp.bin_i64(MachOp::OrI64, clr,
                             mp.imm_i64(int64_t(uint64_t(ntag) << sh), cur_line), cur_line),
                  cur_line);
        ++unit.fast_ops; mp.jmp(st_done, cur_line);
        mp.mark(fb_swar, cur_line); emit_pic_store(true); emit_gs_tail(fb_mobj, st_done);
        return;
    }
#endif

    const bool has_rec = rec.valid() && rec.storage != ic::IcAttrStorage::SwarSlot;
    if (exp_ver != 0u && (has_rec || (!rec.valid() && ic.valid))) {
        const bool is_slot = has_rec ? (rec.storage == ic::IcAttrStorage::FixedSlot) : ic.is_slot;
        const int32_t off = has_rec ? rec.byte_off : ic.byte_offset;
        const GuardMode gmode = is_slot ? GuardMode::TpVerOnly : GuardMode::InlineValues;
#if !defined(Py_GIL_DISABLED)
        if (is_f64) {
            uint16_t slow_st = mp.new_label(), fb_set = mp.new_label(), st_done = mp.new_label();
            uint16_t fb_mobj = is_gs ? mp.new_label() : kInvalidVReg;
            if (is_gs) br_nz(val.aux_v1, fb_mobj);
            emit_cse_shape_guard(*this, py_o, guard_tp, exp_ver, gmode, nullptr, fb_set);
            uint16_t cur_f = mp.ld_i64(py_o, off, cur_line);
            br_z(cur_f, is_slot ? slow_st : fb_set);
            emit_guard_type(cur_f, &PyFloat_Type, slow_st, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(cur_f, slow_st);
            mp.st_f64(cur_f, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreSlotFloatInplace, ValType::Unknown);
            ++unit.fast_ops; mp.jmp(st_done, cur_line);
            mp.mark(slow_st, cur_line);
            (void)call_rt_nz(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                             {py_o, mp.imm_i64(off, cur_line), bitcast_f64_i64(val.vreg)}, true);
            mp.jmp(st_done, cur_line);
            mp.mark(fb_set, cur_line); emit_pic_store(true); emit_gs_tail(fb_mobj, st_done);
            return;
        }
#endif
#if defined(Py_GIL_DISABLED)
        const bool can_inl_obj = !is_f64 && is_slot;
#else
        const bool can_inl_obj = !is_f64;
#endif
        if (can_inl_obj) {
            uint16_t fb_i = mp.new_label(), done_i = mp.new_label();
            emit_cse_shape_guard(*this, py_o, guard_tp, exp_ver, gmode, nullptr, fb_i);
            uint16_t cur_v = mp.ld_i64(py_o, off, cur_line); br_z(cur_v, fb_i);
            uint16_t boxed_i = box_val(val);
            if (!is_imm_obj) emit_inline_incref(boxed_i);
            mp.st_i64(py_o, off, boxed_i, cur_line); emit_inline_decref(cur_v);
            ++unit.fast_ops; mp.jmp(done_i, cur_line);
            mp.mark(fb_i, cur_line); emit_pic_store(true); mp.mark(done_i, cur_line);
            return;
        }
    }
    ++unit.fast_ops; emit_pic_store(false); g_shape_cse.reset(*this);
}

} // namespace v16::detail
