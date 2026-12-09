// SPDX-License-Identifier: MIT
#include "flat_ssa_compiler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include "analysis.hpp"
#include "cpython_core_island.hpp"
#include "ic_recipe.hpp"
#include "py_runtime.hpp"
#include "ssa_values.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/mach_ir.hpp"
#include "swar_object.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/watcher_graph.hpp"

namespace v16::detail {

namespace {

PyTypeObject* find_type_by_ver(PyObject* globals, uint32_t exp_ver) noexcept {
    if (exp_ver == 0u || !globals || !PyDict_CheckExact(globals)) return nullptr;
    PyTypeObject* found = nullptr;
    Py_BEGIN_CRITICAL_SECTION(globals);
    Py_ssize_t gpos = 0; PyObject *gk = nullptr, *gv = nullptr;
    while (PyDict_Next(globals, &gpos, &gk, &gv))
        if (PyType_Check(gv) && reinterpret_cast<PyTypeObject*>(gv)->tp_version_tag == exp_ver) {
            found = reinterpret_cast<PyTypeObject*>(gv); break;
        }
    Py_END_CRITICAL_SECTION();
    return found;
}

PyObject* query_heap_subclasses(PyTypeObject* tp) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return nullptr;
    PyObject* s = PyObject_CallMethod(reinterpret_cast<PyObject*>(tp), "__subclasses__", nullptr);
    if (!s) PyErr_Clear();
    return s;
}

PyTypeObject* find_closure_tp(PyFunctionObject* fn, uint32_t ver) noexcept {
    if (!fn) return nullptr;
    auto* rf = reinterpret_cast<PyObject*>(fn);
    PyObject* ann = PyObject_GetAttrString(rf, "__annotate__");
    if (!ann) PyErr_Clear();
    PyTypeObject* hit = nullptr;
    for (PyObject* f : {rf, ann}) {
        PyObject* cl = (f && PyFunction_Check(f))
            ? reinterpret_cast<PyFunctionObject*>(f)->func_closure : nullptr;
        for (Py_ssize_t i = 0, n = (cl && PyTuple_Check(cl)) ? PyTuple_GET_SIZE(cl) : 0;
             i < n && !hit; ++i) {
            PyObject* c = PyTuple_GET_ITEM(cl, i);
            PyObject* o = PyCell_Check(c) ? PyCell_GET(c) : nullptr;
            auto* tp = (o && PyType_Check(o)) ? reinterpret_cast<PyTypeObject*>(o) : nullptr;
            if (!tp) continue;
            if (tp->tp_version_tag == ver) { hit = tp; break; }
            PyObject* subs = query_heap_subclasses(tp);
            for (Py_ssize_t j = 0, m = (subs && PyList_Check(subs)) ? PyList_GET_SIZE(subs) : 0;
                 j < m && !hit; ++j) {
                PyObject* s = PyList_GET_ITEM(subs, j);
                if (PyType_Check(s) && reinterpret_cast<PyTypeObject*>(s)->tp_version_tag == ver)
                    hit = reinterpret_cast<PyTypeObject*>(s);
            }
            Py_XDECREF(subs);
        }
    }
    Py_XDECREF(ann);
    return hit;
}

PyTypeObject* resolve_guard_tp(MixedSsaState& st, PyTypeObject* tp, uint32_t exp_ver,
                               PyObject* extra_globals = nullptr) {
    PyTypeObject* g = tp;
    if (!g && exp_ver != 0u) {
        if (st.root_fn) g = find_type_by_ver(st.root_fn->func_globals, exp_ver);
        if (!g && extra_globals) g = find_type_by_ver(extra_globals, exp_ver);
        for (PyObject* wd : st.unit.watched_dicts)
            if (g || (g = find_type_by_ver(wd, exp_ver)) != nullptr) break;
        if (!g && st.root_fn) g = find_closure_tp(st.root_fn, exp_ver);
    }
    if (g && (g->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        if (!WatcherGraph::instance().watch_before_read_type(g)) return nullptr;
        st.keep_py_ref(reinterpret_cast<PyObject*>(g));
    }
    return g;
}

VirtualObjState* sroa_at(MixedSsaState& st, const BVal& o) noexcept {
    return (o.kind == BKind::VirtStruct && o.sroa_id >= 0 && o.sroa_id < int(st.sroa_objs.size()))
        ? &st.sroa_objs[size_t(o.sroa_id)]
        : nullptr;
}

ic::IcRecipe resolve_attr_recipe(MixedSsaState& st, const BVal& obj, PyObject* nm, uint8_t raw_op,
                                 const core::CoreCodeUnit* cp, bool for_store,
                                 PyTypeObject*& out_gtp) {
    core::CoreIcAttrHint ic = core::read_ic_attr(raw_op, cp);
    uint32_t ver = ic.valid ? ic.tp_ver : (obj.exact_tp ? obj.exact_tp->tp_version_tag : 0u);
    out_gtp = resolve_guard_tp(st, obj.exact_tp, ver);
    return for_store ? ic::build_setattr_recipe(out_gtp, nm, &ic)
                     : ic::build_getattr_recipe(out_gtp, nm, &ic);
}

bool collect_poly2_subclasses(PyTypeObject* base_tp, PyObject* mname, const MixedSsaCompiler& c,
                              int depth, std::array<ic::IcRecipe, 2>& out) noexcept {
    PyObject* subs = query_heap_subclasses(base_tp);
    if (!subs) return false;
    bool ok = PyList_Check(subs) && PyList_GET_SIZE(subs) == 2;
    for (int i = 0; ok && i < 2; ++i) {
        PyObject* s = PyList_GET_ITEM(subs, i);
        auto* stp = PyType_Check(s) ? reinterpret_cast<PyTypeObject*>(s) : nullptr;
        PyObject* lsubs = query_heap_subclasses(stp);
        const bool is_leaf = lsubs && PyList_Check(lsubs) && PyList_GET_SIZE(lsubs) == 0;
        Py_XDECREF(lsubs);
        if (!is_leaf || !WatcherGraph::instance().watch_before_read_type(stp)) {
            ok = false;
            break;
        }
        out[size_t(i)] = ic::build_method_recipe(stp, mname);
        auto* fn = out[size_t(i)].method_fn;
        ok = out[size_t(i)].valid() && fn &&
             c.can_inline_callee(fn, reinterpret_cast<PyCodeObject*>(fn->func_code), depth + 1);
    }
    Py_DECREF(subs);
    if (!ok) out = {};
    return ok;
}

int resolve_method_cands(MixedSsaCompiler& c, const BVal& fn_val, const BVal& self_val,
                         PyObject* mname, int depth, std::array<ic::IcRecipe, 2>& recs) {
    if (self_val.exact_tp && collect_poly2_subclasses(self_val.exact_tp, mname, c, depth, recs))
        return 2;
    auto* mfn = fn_val.meth_fn;
    if (PyTypeObject* g0 =
            resolve_guard_tp(c, self_val.exact_tp, fn_val.meth_tp_ver, mfn ? mfn->func_globals
                                                                           : nullptr)) {
        if (collect_poly2_subclasses(g0, mname, c, depth, recs)) return 2;
        if (!self_val.exact_tp && g0->tp_base && g0->tp_base != &PyBaseObject_Type &&
            collect_poly2_subclasses(g0->tp_base, mname, c, depth, recs)) {
            if (recs[1].guarded_tp == g0) std::swap(recs[0], recs[1]);
            return 2;
        }
        recs[0] = ic::build_method_recipe(g0, mname, mfn);
        auto* f0 = recs[0].method_fn;
        if (recs[0].valid() && f0 &&
            c.can_inline_callee(f0, reinterpret_cast<PyCodeObject*>(f0->func_code), depth + 1))
            return 1;
    }
    if (mfn && fn_val.meth_tp_ver != 0 &&
        c.can_inline_callee(mfn, reinterpret_cast<PyCodeObject*>(mfn->func_code), depth + 1)) {
        recs[0] = ic::build_method_recipe(nullptr, mname, mfn, fn_val.meth_tp_ver);
        if (recs[0].valid()) return 1;
    }
    return 0;
}

#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
constexpr uint64_t SWAR_HDR_GATE_MASK =
    (static_cast<uint64_t>(abi::SWAR_FLAG_INLINE_ACTIVE) << 8) |
    (0xFFULL << 16) | (0xFFULL << 24) | (0xFFFFFFFFULL << 32);

uint16_t emit_swar_slot_tag(MixedSsaCompiler& c, uint16_t py_o, uint16_t slot_idx) {
    uint16_t tags = c.mp.ld_i64(py_o, abi::PYOBJECT_SIZE + 8, c.cur_line);
    const int32_t sh = 2 * static_cast<int32_t>(slot_idx);
    uint16_t s = (sh > 0) ? c.mp.sh_imm(ShiftKind::ShrU, tags, sh, c.cur_line) : tags;
    return c.mp.and_imm(s, 0b11, c.cur_line);
}

uint16_t emit_ld_u8(MixedSsaCompiler& c, uint16_t b, int32_t off) {
    uint16_t r = c.mp.new_vreg(false);
    c.mp.emit({.op = MachOp::LoadU8, .dst = r, .lhs = b, .imm32 = off, .py_line = c.cur_line});
    return r;
}
#endif

void emit_ic_guards(MixedSsaCompiler& c, uint16_t py_o, const ic::IcRecipe& rec,
                    uint16_t fail_lbl) {
    if (rec.guarded_tp && (rec.guarded_tp->tp_flags & Py_TPFLAGS_HEAPTYPE))
        c.keep_py_ref(reinterpret_cast<PyObject*>(rec.guarded_tp));
    auto& mp = c.mp;
    const uint32_t ln = c.cur_line;
    uint16_t otp = kInvalidVReg, cur_dk = kInvalidVReg;
    (void)cur_dk;
    auto ensure_otp = [&]() {
        return (otp == kInvalidVReg) ? (otp = mp.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, ln)) : otp;
    };
    auto guard_u32 = [&](uint16_t base, int32_t off, uint64_t exp) {
        uint16_t v = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU32, .dst = v, .lhs = base, .imm32 = off, .py_line = ln});
        mp.br_cmp(CondCode::Ne, v, mp.imm_i64(static_cast<int64_t>(exp), ln), fail_lbl, ln);
    };
    for (const ic::IcInst& ins : rec.ic_recipe_ops()) {
        if (ins.op >= ic::IcOp::LoadFixedSlot) break;
        switch (ins.op) {
            case ic::IcOp::GuardType: {
                auto* gtp = reinterpret_cast<PyTypeObject*>(ins.operand);
                mp.br_cmp(CondCode::Ne, ensure_otp(), c.ld_cp_ptr(gtp, gtp->tp_name), fail_lbl, ln);
                break;
            }
            case ic::IcOp::GuardTypeVer:
                guard_u32(ensure_otp(), rt::kTpVersionOff, ins.operand);
                break;
            case ic::IcOp::GuardGenericGetAttr:
                mp.br_cmp(CondCode::Ne, mp.ld_i64(ensure_otp(), abi::PYTYPE_GETATTRO_OFF, ln),
                          c.ld_cp_ptr(reinterpret_cast<const void*>(ins.operand),
                                      "PyObject_GenericGetAttr"),
                          fail_lbl, ln);
                break;
            case ic::IcOp::GuardNoManagedDict:
                c.br_nz(mp.ld_i64(py_o, ins.offset, ln), fail_lbl);
                break;
#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
            case ic::IcOp::GuardInlineValid: {
                uint16_t base = ins.flags
                    ? mp.bin_i64(MachOp::AddI64, py_o,
                                 mp.ld_i64(ensure_otp(), abi::PYTYPE_BASICSIZE_OFF, ln), ln)
                    : py_o;
                c.br_z(emit_ld_u8(c, base, ins.offset), fail_lbl);
                break;
            }
            case ic::IcOp::GuardInlineKeyEq:
                c.br_z(emit_ld_u8(c, py_o, rec.valid_off), fail_lbl);
                cur_dk = mp.ld_i64(ensure_otp(), abi::PYHEAPTYPE_CACHED_KEYS_OFF, ln);
                mp.br_cmp(CondCode::Ne, cur_dk,
                          c.ld_cp_ptr(reinterpret_cast<const void*>(ins.operand), "ht_cached_keys"),
                          fail_lbl, ln);
                if (rec.shadow_dk_ver != 0u) guard_u32(cur_dk, ins.offset, rec.shadow_dk_ver);
                break;
            case ic::IcOp::GuardSwarShape: {
                c.br_nz(mp.ld_i64(py_o, ins.offset, ln), fail_lbl);
                const auto* sh = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                const uint32_t sid = sh ? sh->shape_id : static_cast<uint32_t>(ins.slot_idx);
                const uint64_t exp_hdr =
                    (static_cast<uint64_t>(abi::SWAR_FLAG_INLINE_ACTIVE) << 8) |
                    (static_cast<uint64_t>(abi::SWAR_EMBEDDED_MAGIC) << 16) |
                    (static_cast<uint64_t>(sid) << 32);
                uint16_t m = mp.bin_i64(MachOp::AndI64, mp.ld_i64(py_o, abi::PYOBJECT_SIZE, ln),
                                        mp.imm_i64(static_cast<int64_t>(SWAR_HDR_GATE_MASK), ln),
                                        ln);
                mp.br_cmp(CondCode::Ne, m, mp.imm_i64(static_cast<int64_t>(exp_hdr), ln), fail_lbl,
                          ln);
                break;
            }
#endif
            case ic::IcOp::GuardInlineAbsent: {
                const auto mode = static_cast<ic::IcMethodShadowMode>(ins.flags);
#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
                if (mode == ic::IcMethodShadowMode::SwarNegCache) {
                    if (ins.slot_idx != 0xFFFFu) {
                        const uint64_t sm = 0b11ULL << (2u * ins.slot_idx);
                        c.br_nz(mp.bin_i64(MachOp::AndI64,
                                           mp.ld_i64(py_o, abi::PYOBJECT_SIZE + 8, ln),
                                           mp.imm_i64(static_cast<int64_t>(sm), ln), ln),
                                fail_lbl);
                    }
                    break;
                }
                if (mode == ic::IcMethodShadowMode::InlineNegCache) {
                    if (ins.slot_idx != 0xFFFFu) c.br_nz(mp.ld_i64(py_o, ins.offset, ln), fail_lbl);
                    else mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(cur_dk, rec.shadow_nentries_off, ln),
                                       static_cast<int32_t>(ins.operand), fail_lbl, ln);
                    break;
                }
#else
                if (mode != ic::IcMethodShadowMode::SlowCheck) {
                    mp.jmp(fail_lbl, ln);
                    return;
                }
#endif
                auto* mn = reinterpret_cast<PyObject*>(ins.operand);
                c.br_z(c.call_rt(&v16_rt_method_unshadowed, "v16_rt_method_unshadowed",
                                 {py_o, c.const_pyobj(mn, "mname")}),
                       fail_lbl);
                break;
            }
            default:
                if (ins.op != ic::IcOp::Nop) {
                    mp.jmp(fail_lbl, ln);
                    return;
                }
                break;
        }
    }
}

} // namespace

void MixedSsaCompiler::record_inlined_func(PyFunctionObject* inl_fn, const char* intr_kind,
                                           const char* intr_detail, PyTypeObject* keep_tp) {
    if (keep_tp) keep_py_ref(reinterpret_cast<PyObject*>(keep_tp));
    if (!inl_fn) return;
    (void)WatcherGraph::instance().watch_before_read_func(inl_fn);
    keep_py_ref(reinterpret_cast<PyObject*>(inl_fn));
    record_watched_func(inl_fn);
    for (PyObject* d : {inl_fn->func_globals, inl_fn->func_builtins})
        if (d && PyDict_CheckExact(d) && d != root_fn->func_globals && d != root_fn->func_builtins)
            unit.watched_dicts.push_back(d);
    if (intr_kind) {
        auto* co = reinterpret_cast<PyCodeObject*>(inl_fn->func_code);
        const char* det = intr_detail ? intr_detail : PyUnicode_AsUTF8(co->co_qualname);
        unit.intrinsics.push_back({cur_line, intr_kind, det ? det : "fn"});
    }
}

AttrPicSite* MixedSsaCompiler::alloc_attr_pic(PyObject* attr_name, PyTypeObject* seed_tp) {
    auto pic = std::make_unique<AttrPicSite>();
    pic->attr_name = keep_py_ref(attr_name);
    if (seed_tp && ic::populate_attr_pic_entry(*pic, 0, seed_tp, false))
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
    AttrPicSite* raw = pic.get();
    unit.attr_pics.push_back(std::move(pic));
    return raw;
}

MethPicSite* MixedSsaCompiler::alloc_meth_pic(PyObject* meth_name, PyTypeObject* seed_tp,
                                              PyFunctionObject* seed_fn, uint32_t seed_ver) {
    auto pic = std::make_unique<MethPicSite>();
    pic->meth_name = keep_py_ref(meth_name);
    if (seed_tp && seed_fn && seed_ver != 0u &&
        ic::populate_meth_pic_entry(*pic, 0, seed_tp, seed_fn)) {
        keep_py_ref(reinterpret_cast<PyObject*>(seed_tp));
        keep_py_ref(reinterpret_cast<PyObject*>(seed_fn));
    }
    MethPicSite* raw = pic.get();
    unit.meth_pics.push_back(std::move(pic));
    return raw;
}

BVal MixedSsaCompiler::finalize_call_obj(uint16_t r, bool discard, int dest_ps, PyTypeObject* rtp) {
    if (discard) { emit_inline_decref(r); return BVal::make_pad(); }
    if (dest_ps >= 0) { move_pyslot(dest_ps, r); return BVal::make_pad(); }
    return BVal::make_obj(keep_in_nursery(r), nullptr, rtp);
}

bool MixedSsaCompiler::can_inline_callee(PyFunctionObject* fn, PyCodeObject* co,
                                         int depth) const noexcept {
    if (!fn || !co || depth >= 4 || fn == root_fn ||
        !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
    if (fn->func_builtins && !PyDict_CheckExact(fn->func_builtins)) return false;
    if (!WatcherGraph::instance().watch_before_read_func(fn)) return false;
    if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
    if (co->co_flags &
        (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR))
        return false;
    if (Py_SIZE(co) > 450 || code_uses_frame_reflection(co)) return false;
    return rt::for_each_bytecode<false>(co, [](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                 b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE ||
                 b == SEND || b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR ||
                 b == DELETE_FAST || b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
    });
}

bool MixedSsaCompiler::resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co,
                                           ArenaVec<BVal>& args) {
    if (arena.oom() || !WatcherGraph::instance().watch_before_read_func(fn)) return false;
    record_watched_func(fn);
    const int exp = co->co_argcount;
    if (int(args.size()) == exp) return true;
    if (int(args.size()) > exp || !fn->func_defaults || !PyTuple_Check(fn->func_defaults))
        return false;
    int ndef = int(PyTuple_GET_SIZE(fn->func_defaults)), min_a = exp - ndef;
    if (int(args.size()) < min_a) return false;
    for (int i = int(args.size()); i < exp; ++i)
        if (!args.push_back(load_const_val(PyTuple_GET_ITEM(fn->func_defaults, i - min_a))))
            return false;
    return !arena.oom();
}

bool MixedSsaCompiler::run_inlined_callee(PyFunctionObject* fn, PyCodeObject* co,
                                          const BVal* prefix_self, std::span<const BVal> args,
                                          int depth, BVal& out_ret) {
    const auto* cur_mut = active_mut_attrs;
    if (!cur_mut || arena.oom()) return false;
    ArenaVec<BVal> iargs(arena);
    if (!iargs.reserve(args.size() + (prefix_self ? 1u : 0u))) return false;
    if (prefix_self && !iargs.push_back(*prefix_self)) return false;
    for (const auto& a : args) if (!iargs.push_back(a)) return false;
    const bool ok = resolve_inline_args(fn, co, iargs) &&
                    compile_frame(fn, co, iargs.span(), {}, *cur_mut, depth, out_ret) &&
                    !arena.oom();
    active_mut_attrs = cur_mut;
    return ok;
}

bool MixedSsaCompiler::try_inline_dunder(PyTypeObject* dtp, const char* dnm,
                                         std::initializer_list<BVal> args, int depth,
                                         BVal& out_ret, bool preserve_rs, bool bump) {
    if (!active_mut_attrs || !dtp || !(dtp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return false;
    PyObject* dm = _PyType_Lookup(dtp, PyUnicode_InternFromString(dnm));
    if (!dm || !PyFunction_Check(dm)) return false;
    auto* dfn = reinterpret_cast<PyFunctionObject*>(dm);
    auto* dco = reinterpret_cast<PyCodeObject*>(dfn->func_code);
    if (!can_inline_callee(dfn, dco, depth + 1)) return false;
    Checkpoint ck = save_ckpt();
    const bool prev_rs = retry_without_sroa;
    if (run_inlined_callee(dfn, dco, nullptr, {args.begin(), args.size()}, depth + 1, out_ret) &&
        !retry_without_sroa) {
        record_inlined_func(dfn, "inline_py_func", dnm, dtp);
        if (bump) ++unit.fast_ops;
        return true;
    }
    if (preserve_rs) retry_without_sroa = prev_rs;
    restore_ckpt(ck);
    return false;
}

bool MixedSsaCompiler::eval_load_attr_bc(const BVal& obj, PyObject* anm, bool is_meth,
                                         uint8_t raw_op, const v16::core::CoreCodeUnit* cp,
                                         int depth, ArenaVec<BVal>& stk) {
    if (obj.known_const && PyModule_Check(obj.known_const)) {
        PyObject* md = PyModule_GetDict(obj.known_const);
        if (md && PyDict_CheckExact(md)) {
            PyObject* mv = nullptr;
            if (WatcherGraph::instance().watched_dict_lookup(md, anm, mv) && mv) {
                unit.watched_dict_keys.push_back({md, anm, mv});
                const BVal cv = load_const_val(mv);
                Py_DECREF(mv);
                return stk.push_back(cv) && (!is_meth || stk.push_back(BVal::make_null()));
            }
            Py_XDECREF(mv);
        }
    }
    if (!is_meth) return stk.push_back(eval_load_attr(obj, anm, raw_op, cp));

    auto push_mtarget = [&](PyFunctionObject* fn, uint32_t ver) {
        BVal mt; mt.kind = BKind::MethodTarget; mt.known_const = anm;
        mt.meth_fn = fn; mt.meth_tp_ver = ver;
        return stk.push_back(mt) && stk.push_back(obj);
    };
    if (const auto* st = sroa_at(*this, obj)) {
        if (st->cls->tp_getattro == PyObject_GenericGetAttr && st->schema.index_of(anm) < 0)
            if (PyObject* mfn = _PyType_Lookup(st->cls, anm); mfn && PyFunction_Check(mfn))
                return stk.push_back(BVal::make_obj(const_pyobj(mfn, "sroa_meth"), mfn)) &&
                       stk.push_back(obj);
    }
    rt::IcMethHint mh = (obj.kind == BKind::PyObj) ? rt::read_ic_method(raw_op, cp)
                                                   : rt::IcMethHint{};
    if (obj.kind == BKind::PyObj && obj.exact_tp &&
        (obj.exact_tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
        (obj.exact_tp->tp_getattro == PyObject_GenericGetAttr ||
         swar::has_swar_getattro(obj.exact_tp))) {
        PyObject* mfn_o = _PyType_Lookup(obj.exact_tp, anm);
        auto* mfn = reinterpret_cast<PyFunctionObject*>(mfn_o);
        if (mfn_o && PyFunction_Check(mfn_o) &&
            can_inline_callee(mfn, reinterpret_cast<PyCodeObject*>(mfn->func_code), depth + 1) &&
            PyUnstable_Type_AssignVersionTag(obj.exact_tp) != 0 &&
            obj.exact_tp->tp_version_tag != 0) {
            return push_mtarget(mfn, obj.exact_tp->tp_version_tag);
        }
    }
    return push_mtarget(mh.valid ? mh.fn : nullptr, mh.valid ? mh.tp_ver : 0u);
}

BVal MixedSsaCompiler::eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op,
                                      const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (!anm.empty()) {
            if (const size_t* pit = promoted_self_map.find(anm)) {
                const auto& pf = promoted_self_fields[*pit];
                ++unit.fast_ops;
                return (pf.vt == ValType::Float64) ? BVal::make_f64(pf.vreg)
                     : (pf.vt == ValType::Bool)    ? BVal::make_bool(pf.vreg)
                                                   : BVal::make_i64(pf.vreg);
            }
            if (const BVal* hit = hoisted_self_attrs.find(anm)) { ++unit.fast_ops; return *hit; }
        }
    }
    if (const auto* st = sroa_at(*this, obj)) {
        int fidx = st->schema.index_of(attr_name);
        if (fidx >= 0 && st->init[size_t(fidx)]) return st->fields[size_t(fidx)];
    }

    PyTypeObject *tp = obj.exact_tp, *guard_tp = nullptr;
    ic::IcRecipe rec = resolve_attr_recipe(*this, obj, attr_name, raw_op, cache_ptr, false,
                                           guard_tp);
    if (tp && !rec.valid() && active_mut_attrs && PyUnicode_Check(attr_name)) {
        const std::string_view anm_sv = rt::py_unicode_sv(attr_name);
        if (!anm_sv.empty() && !active_mut_attrs->contains(anm_sv)) {
            PyObject* cv = _PyType_Lookup(tp, attr_name);
            if (cv && (PyFloat_CheckExact(cv) || is_exact_py_int(cv)) && can_bail() &&
                tp->tp_getattro == PyObject_GenericGetAttr &&
                !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
                emit_guard_type(box_val(obj), tp, lbl_bail_type);
                return load_const_val(cv);
            }
        }
    }

    uint16_t py_o = box_val(obj);
    AttrPicSite* pic = alloc_attr_pic(attr_name, guard_tp);
    const int fb_slot = alloc_pyslot();
    ++unit.fast_ops;
    auto call_pic_getattr = [&](uint16_t pv, bool cold) {
        uint16_t fb_addr = mp.slot_addr(pyslot_arr, uint32_t(fb_slot), cur_line);
        return call_rt_nz(&v16_rt_pic_getattr, "v16_rt_pic_getattr", {py_o, pv, fb_addr}, cold);
    };

#if defined(Py_GIL_DISABLED) || PY_BIG_ENDIAN
    const bool can_inl_ld = rec.valid() && rec.storage == ic::IcAttrStorage::FixedSlot;
#else
    const bool can_inl_ld = rec.valid();
#endif
    if (can_inl_ld) {
        PyTypeObject* attr_tp = nullptr;
        ValType attr_evt = ValType::Unknown, unbox_vt = ValType::Unknown;
        PyObject *tmp_slot = nullptr, *fv_smp = nullptr;
        bool hit = false;
        if (tp && obj.sample_inst && Py_TYPE(obj.sample_inst) == tp)
            fv_smp = ic::exec_getattr_recipe(rec, obj.sample_inst, &tmp_slot, hit);
        if (hit && fv_smp) {
            const auto* dp = reinterpret_cast<const void* const*>(
                reinterpret_cast<const char*>(fv_smp) + abi::PYARRAY_DESCR_OFF);
            if (rt::get_array_type() && Py_TYPE(fv_smp) == rt::get_array_type() &&
                *dp == rt::get_array_double_descr()) {
                attr_tp = rt::get_array_type();
                attr_evt = ValType::Float64;
            } else if (PyList_CheckExact(fv_smp) && Py_SIZE(fv_smp) > 0) {
                attr_tp = &PyList_Type;
                attr_evt = sample_list_elem_vt(fv_smp);
            }
        }
        if (tp && can_bail()) {
            AttrHint ah = infer_class_attr_hint(tp, attr_name);
            if (ah.vt == ValType::Float64 || ah.vt == ValType::Int64) unbox_vt = ah.vt;
            else if (hit && fv_smp && PyFloat_CheckExact(fv_smp)) unbox_vt = ValType::Float64;
            else if (hit && fv_smp && rec.storage == ic::IcAttrStorage::SwarSlot &&
                     is_exact_py_int(fv_smp))
                unbox_vt = ValType::Int64;
        }
        Py_XDECREF(tmp_slot);

        const bool is_f = (unbox_vt == ValType::Float64);
        const bool is_unbox = is_f || (unbox_vt == ValType::Int64);
        auto finish_val = [&](uint16_t o) {
            return !is_unbox ? o
                 : is_f      ? emit_unbox_f64(mp, o, ok_slot, lbl_bail_type, cur_line, true)
                             : emit_unbox_i64(mp, o, ok_slot, lbl_bail_type, cur_line);
        };
        uint16_t slow_lbl = mp.new_label(), fast_v = kInvalidVReg;
        emit_ic_guards(*this, py_o, rec, slow_lbl);
#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
        if (rec.storage == ic::IcAttrStorage::SwarSlot) {
            const auto exp_t = is_f     ? abi::SwarTag::Float64
                             : is_unbox ? abi::SwarTag::Int64
                                        : abi::SwarTag::PyObj;
            mp.br_cmp_imm(CondCode::Ne, emit_swar_slot_tag(*this, py_o, rec.slot_idx),
                          static_cast<int32_t>(exp_t), slow_lbl, cur_line);
            fast_v = is_f ? mp.ld_f64(py_o, rec.byte_off, cur_line)
                          : mp.ld_i64(py_o, rec.byte_off, cur_line);
            if (!is_unbox) br_z(fast_v, slow_lbl);
        }
#endif
        if (fast_v == kInvalidVReg) {
            uint16_t fv = mp.ld_i64(py_o, rec.byte_off, cur_line);
            br_z(fv, slow_lbl);
            fast_v = finish_val(fv);
        }
        uint16_t out = join_vreg(is_f, fast_v, slow_lbl, [&] {
            return finish_val(call_pic_getattr(ld_cp_ptr(pic, "attr_pic"), true));
        });
        return !is_unbox ? make_borrowed_obj(out, attr_tp, attr_evt)
             : is_f      ? BVal::make_f64(out)
                         : BVal::make_i64(out);
    }

    return make_borrowed_obj(call_pic_getattr(ld_cp_ptr(pic, "attr_pic"), false));
}

void MixedSsaCompiler::eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val,
                                       uint8_t raw_op, const v16::core::CoreCodeUnit* cache_ptr) {
    if (is_root_self(obj) && PyUnicode_Check(attr_name)) {
        const std::string_view anm = rt::py_unicode_sv(attr_name);
        if (!anm.empty()) {
            if (const size_t* pit = promoted_self_map.find(anm)) {
                auto& pf = promoted_self_fields[*pit];
                if (val.kind == BKind::Scalar && pf.vt == ValType::Float64) {
                    mov_f64(pf.vreg, to_f64(val)); pf.mutated = true; ++unit.fast_ops; return;
                }
                if (val.kind == BKind::Scalar &&
                    (pf.vt == ValType::Int64 || pf.vt == ValType::Bool) &&
                    (val.vt == ValType::Int64 || val.vt == ValType::Bool)) {
                    mov_i64(pf.vreg, val.vreg); pf.mutated = true; ++unit.fast_ops; return;
                }
                retry_without_self_promote = true;
            }
        }
    }
    if (auto* st = sroa_at(*this, obj)) {
        if (int fidx = st->schema.index_of(attr_name); fidx >= 0) {
            st->fields[size_t(fidx)] = val; st->init[size_t(fidx)] = true; return;
        }
    }
    seen_side_effect = true;
    uint16_t py_o = box_val(obj);
    PyTypeObject* guard_tp = nullptr;
    ic::IcRecipe rec = resolve_attr_recipe(*this, obj, attr_name, raw_op, cache_ptr, true,
                                           guard_tp);
    auto emit_pic_store = [&](bool cold) {
        uint16_t pv = ld_cp_ptr(alloc_attr_pic(attr_name, guard_tp), "attr_pic_st");
        if (val.kind == BKind::Scalar && val.vt == ValType::Float64) {
            (void)call_rt_nz(&v16_rt_pic_setattr_f64, "v16_rt_pic_setattr_f64",
                             {py_o, pv, bitcast_f64_i64(val.vreg)}, cold);
        } else if (val.kind == BKind::Scalar && val.vt == ValType::Int64) {
            (void)call_rt_nz(&v16_rt_pic_setattr_i64, "v16_rt_pic_setattr_i64",
                             {py_o, pv, val.vreg}, cold);
        } else {
            uint16_t fv = (val.kind == BKind::PyObj) ? val.vreg : box_val(val);
            (void)call_rt_nz(&v16_rt_pic_setattr, "v16_rt_pic_setattr", {py_o, pv, fv}, cold);
        }
    };

#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
    const bool can_inl_swar = val.kind == BKind::Scalar &&
        (val.vt == ValType::Float64 || val.vt == ValType::Int64 || val.vt == ValType::Bool);
#else
    const bool can_inl_swar = false;
#endif
    const bool is_f64 = (val.kind == BKind::Scalar && val.vt == ValType::Float64);
    const bool is_slot = (rec.storage == ic::IcAttrStorage::FixedSlot);
#if defined(Py_GIL_DISABLED)
    const bool can_inl_reg = !is_f64 && is_slot;
#else
    const bool can_inl_reg = true;
#endif
    if (rec.valid() && rec.can_store != 0u &&
        ((rec.storage == ic::IcAttrStorage::SwarSlot) ? can_inl_swar : can_inl_reg)) {
        uint16_t fb_lbl = mp.new_label(), done_lbl = mp.new_label();
        emit_ic_guards(*this, py_o, rec, fb_lbl);
#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN
        if (rec.storage == ic::IcAttrStorage::SwarSlot) {
            uint16_t wr_lbl = mp.new_label();
            const uint32_t sh = 2u * static_cast<uint32_t>(rec.slot_idx);
            const uint64_t smask = 0b11ULL << sh;
            const auto ntag = is_f64                    ? abi::SwarTag::Float64
                            : (val.vt == ValType::Int64) ? abi::SwarTag::Int64
                                                        : abi::SwarTag::PyObj;
            auto imm = [&](uint64_t x) { return mp.imm_i64(static_cast<int64_t>(x), cur_line); };
            uint16_t tags = mp.ld_i64(py_o, abi::PYOBJECT_SIZE + 8, cur_line), sm_v = imm(smask);
            mp.br_cmp(CondCode::Ne, mp.bin_i64(MachOp::AndI64, tags, sm_v, cur_line), sm_v, wr_lbl,
                      cur_line);
            uint16_t old_o = mp.ld_i64(py_o, rec.byte_off, cur_line), rc32 = mp.new_vreg(false);
            br_z(old_o, fb_lbl);
            mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = old_o,
                     .imm32 = static_cast<int32_t>(offsetof(PyObject, ob_refcnt)),
                     .py_line = cur_line});
            mp.br_cmp_imm(CondCode::Ge, rc32, 0, fb_lbl, cur_line);
            mp.mark(wr_lbl, cur_line);
            if (is_f64) mp.st_f64(py_o, rec.byte_off, val.vreg, cur_line);
            else if (val.vt == ValType::Int64) mp.st_i64(py_o, rec.byte_off, val.vreg, cur_line);
            else
                mp.st_i64(py_o, rec.byte_off,
                          select_i64(const_pyobj(Py_True, "Py_True"),
                                     const_pyobj(Py_False, "Py_False"), val.vreg),
                          cur_line);
            uint16_t clr = mp.bin_i64(MachOp::AndI64, tags, imm(~smask), cur_line);
            mp.st_i64(py_o, abi::PYOBJECT_SIZE + 8,
                      mp.bin_i64(MachOp::OrI64, clr, imm(static_cast<uint64_t>(ntag) << sh),
                                 cur_line),
                      cur_line);
        } else
#endif
#if !defined(Py_GIL_DISABLED)
        if (is_f64) {
            uint16_t slow_st = mp.new_label(), cur_f = mp.ld_i64(py_o, rec.byte_off, cur_line);
            br_z(cur_f, is_slot ? slow_st : fb_lbl);
            emit_guard_type(cur_f, &PyFloat_Type, slow_st, "PyFloat_Type");
            emit_branch_if_refcnt_not_one(cur_f, slow_st);
            mp.st_f64(cur_f, abi::PYFLOAT_FVAL_OFF, val.vreg, cur_line);
            emit_ssa_rec(SsaOp::StoreSlotFloatInplace, ValType::Unknown);
            mp.jmp(done_lbl, cur_line);
            mp.mark(slow_st, cur_line);
            (void)call_rt_nz(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                             {py_o, mp.imm_i64(rec.byte_off, cur_line), bitcast_f64_i64(val.vreg)},
                             true);
        } else
#endif
        {
            uint16_t cur_v = mp.ld_i64(py_o, rec.byte_off, cur_line);
            br_z(cur_v, fb_lbl);
            uint16_t boxed_i = box_val(val);
            if (!(val.kind == BKind::Scalar && val.vt == ValType::Bool))
                emit_inline_incref(boxed_i);
            mp.st_i64(py_o, rec.byte_off, boxed_i, cur_line);
            emit_inline_decref(cur_v);
        }
        ++unit.fast_ops;
        mp.jmp(done_lbl, cur_line);
        mp.mark(fb_lbl, cur_line);
        emit_pic_store(true);
        mp.mark(done_lbl, cur_line);
        return;
    }
    ++unit.fast_ops;
    emit_pic_store(false);
}

uint16_t MixedSsaCompiler::emit_pic_vcmethod_call(uint16_t mpic_v, uint16_t self_o,
                                                  std::span<const BVal> pargs,
                                                  int64_t total_pos_args, uint16_t kw_o,
                                                  bool cold) {
    std::array<uint16_t, 16> ba{};
    ba[0] = self_o;
    for (size_t i = 0; i < pargs.size(); ++i) ba[i + 1] = box_val(pargs[i]);
    uint16_t raw_stg = mp.slot_addr(vc_raw_slot, 0, cur_line);
    mp.st_i64(raw_stg, 0, mp.imm_i64(0, cur_line), cur_line);
    for (size_t i = 0; i <= pargs.size(); ++i) {
        mp.st_i64(raw_stg, int32_t((i + 1) * 8), ba[i], cur_line);
    }
    return call_rt_nz(&v16_rt_pic_vcmethod, "v16_rt_pic_vcmethod",
                      {mpic_v, mp.slot_addr(vc_raw_slot, 1, cur_line),
                       mp.imm_i64(total_pos_args, cur_line), kw_o}, cold);
}

BVal MixedSsaCompiler::eval_call(const BVal& fn_val, const BVal& self_val,
                                 std::span<const BVal> pos_args, PyObject* kwnames,
                                 const ArenaHashSet<std::string_view>& mut_attrs, int depth,
                                 bool discard_result, int dest_pyslot) {
    (void)mut_attrs;
    const bool has_self = (self_val.kind != BKind::NullMarker);
    ArenaVec<BVal> full_args(arena);
    if (!full_args.reserve(pos_args.size() + 1)) return BVal::make_pad();
    if (has_self && !full_args.push_back(self_val)) return BVal::make_pad();
    for (const auto& a : pos_args) if (!full_args.push_back(a)) return BVal::make_pad();
    auto deliver_res = [&](const BVal& v) {
        if (dest_pyslot >= 0) { store_pyslot(dest_pyslot, box_val(v)); return BVal::make_pad(); }
        return v;
    };

    bool is_direct_self = false, direct_self_is_method = false;
    if (!kwnames && depth == 0 && int(full_args.size()) == unit.expected_nargs) {
        if (fn_val.known_const == reinterpret_cast<PyObject*>(root_fn)) is_direct_self = true;
        else if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && self_val.exact_tp &&
                 (self_val.exact_tp->tp_getattro == PyObject_GenericGetAttr ||
                  swar::has_swar_getattro(self_val.exact_tp)) &&
                 _PyType_Lookup(self_val.exact_tp, fn_val.known_const) ==
                     reinterpret_cast<PyObject*>(root_fn)) {
            is_direct_self = direct_self_is_method = true;
        }
    }
    if (is_direct_self) {
        if (self_rec_has_side_effects) seen_side_effect = true;
        const bool need_shadow = direct_self_is_method &&
            ((self_val.exact_tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) ||
             self_val.exact_tp->tp_dictoffset != 0 ||
             swar::has_swar_getattro(self_val.exact_tp));
        uint16_t slow_m = need_shadow ? mp.new_label() : 0;
        uint16_t done_m = need_shadow ? mp.new_label() : 0, self_g = kInvalidVReg;
        if (need_shadow) {
            self_g = box_val(self_val);
            ic::IcRecipe srec = ic::build_method_recipe(
                self_val.exact_tp, fn_val.known_const, root_fn);
            if (srec.valid()) emit_ic_guards(*this, self_g, srec, slow_m);
            else mp.jmp(slow_m, cur_line);
        }
        uint16_t out_r = mp.new_vreg(false);
        auto check_self_ret = [&](uint16_t r) {
            uint16_t ok_self = mp.new_label();
            br_nz(r, ok_self);
            br_nz(mp.ld_i64(v_bail, 0, cur_line), lbl_prop_bail);
            mp.jmp(lbl_callee_exc, cur_line);
            mp.mark(ok_self, cur_line); mov_i64(out_r, r);
        };
        auto call_orig_self = [&](uint16_t fn_arg, uint16_t stg) {
            uint16_t na = mp.imm_i64(int64_t(full_args.size()), cur_line);
            mov_i64(out_r, call_rt_nz(&v16_rt_call_orig_self, "v16_rt_call_orig_self",
                                      {fn_arg, stg, na}, true));
        };
        if (unboxed_self_rec && inner_param_count == full_args.size() && full_args.size() <= 4) {
            std::array<uint16_t, 6> ca{}; ca.fill(kInvalidVReg);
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
                    if (inner_param_tps[i] && full_args[i].exact_tp != inner_param_tps[i] &&
                        !(i == 0 && v_root_self != kInvalidVReg && ao == v_root_self)) {
                        ok_args = false; break;
                    }
                    ca[i] = ao;
                }
            }
            if (!ok_args) { retry_with_boxed_joins = true; return BVal::make_pad(); }
            uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label();
            bool need_bound = false;
            if (unboxed_rec_bounded_i64)
                for (size_t i = 0; i < full_args.size(); ++i)
                    if (inner_param_kinds[i] == HomeKind::Int64 &&
                        full_args[i].i64_bound != I64Bound::Fits29) {
                        need_bound = true;
                        mp.br_cmp(CondCode::Lt, ca[i], mp.imm_i64(-I64_BOUND_F29, cur_line),
                                  rec_slow, cur_line);
                        mp.br_cmp(CondCode::Gt, ca[i], mp.imm_i64(I64_BOUND_F29, cur_line),
                                  rec_slow, cur_line);
                    }
            ca[full_args.size()] = mp.bin_i64(MachOp::SubI64, v_depth_rem,
                                              mp.imm_i64(1, cur_line), cur_line);
            ca[full_args.size() + 1] = v_bail;
            uint16_t r = mp.new_vreg(false),
                     off = mp.push_call_args({ca.data(), full_args.size() + 2});
            mp.emit({.op = MachOp::CallSelfI64, .num_call_args = uint8_t(full_args.size() + 2),
                     .dst = r, .call_arg_off = off, .py_line = cur_line});
            check_self_ret(r);
            if (need_bound) {
                mp.jmp(rec_done, cur_line); mp.mark(rec_slow, cur_line);
                call_orig_self(const_pyobj(reinterpret_cast<PyObject*>(root_fn), "root_fn"),
                               stage_vc_args(full_args.span()));
                mp.mark(rec_done, cur_line);
            }
        } else {
            uint16_t stg = stage_vc_args(full_args.span());
            uint16_t rec_slow = mp.new_label(), rec_done = mp.new_label(), r = mp.new_vreg(false);
            br_z(call_rt(&v16_rt_rec_enter, "v16_rt_rec_enter", {}), rec_slow);
            uint16_t off = mp.push_call_args(
                {stg, mp.imm_i64(int64_t(full_args.size()), cur_line), v_ctx, v_bail});
            mp.emit({.op = MachOp::CallSelfI64, .num_call_args = 4, .dst = r,
                     .call_arg_off = off, .py_line = cur_line});
            (void)call_rt(&v16_rt_rec_leave, "v16_rt_rec_leave", {});
            check_self_ret(r);
            mp.jmp(rec_done, cur_line); mp.mark(rec_slow, cur_line);
            call_orig_self(v_ctx, stg); mp.mark(rec_done, cur_line);
        }
        if (need_shadow) {
            mp.jmp(done_m, cur_line);
            mp.mark(slow_m, cur_line);
            MethPicSite* mpic = alloc_meth_pic(fn_val.known_const, self_val.exact_tp, root_fn,
                                               self_val.exact_tp->tp_version_tag);
            mov_i64(out_r, emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_g, pos_args,
                                                  int64_t(1 + pos_args.size()),
                                                  mp.imm_i64(0, cur_line), true));
            mp.mark(done_m, cur_line);
        }
        emit_ssa_rec(SsaOp::CallSelfUnboxed, ValType::PyObj); ++unit.fast_ops;
        return finalize_call_obj(out_r, discard_result, dest_pyslot);
    }

    if (fn_val.kind == BKind::MethodTarget && fn_val.known_const && pos_args.size() <= 15) {
        PyObject* mname = fn_val.known_const;
        if (!kwnames && pos_args.size() == 1 && self_val.exact_tp == &PyList_Type &&
            PyUnicode_CompareWithASCIIString(mname, "append") == 0) {
            seen_side_effect = true;
            (void)call_rt_nz(&v16_rt_list_append, "v16_rt_list_append",
                             {box_val(self_val), box_val(pos_args[0])});
            ++unit.fast_ops;
            return discard_result
                ? BVal::make_pad()
                : deliver_res(BVal::make_obj(const_pyobj(Py_None, "None"), Py_None));
        }

        std::array<ic::IcRecipe, 2> recs{};
        const int n_cands =
            kwnames ? 0 : resolve_method_cands(*this, fn_val, self_val, mname, depth, recs);
        if (n_cands > 0) {
            Checkpoint ck = save_ckpt();
            const bool prev_forbid = forbid_new_bails, prev_emit = emitted_forbidden_bail;
            const bool prev_rs = retry_without_sroa, prev_rsp = retry_without_self_promote;
            const bool prev_se = seen_side_effect;
            const uint16_t saved_bt = lbl_bail_type, saved_bo = lbl_bail_ovf;
            bool outer_dirty = false;
            for (const auto& opf : promoted_self_fields) outer_dirty |= opf.mutated;
            const bool bail_local = !outer_dirty;
            uint16_t self_o = box_val(self_val);
            uint16_t slow_m = mp.new_label(), done_m = mp.new_label();
            uint16_t next_lbl = (n_cands == 2) ? mp.new_label() : slow_m;
            uint16_t out_v = discard_result ? kInvalidVReg : mp.new_vreg(false);
            bool all_ok = true, ret_bool = false;

            for (int ci = 0; ci < n_cands; ++ci) {
                if (ci == 1) mp.mark(next_lbl, cur_line);
                const ic::IcRecipe& mrec = recs[size_t(ci)];
                PyTypeObject* guard_cls = mrec.guarded_tp;
                auto* mfn = mrec.method_fn;
                auto* mco = reinterpret_cast<PyCodeObject*>(mfn->func_code);
                emitted_forbidden_bail = retry_without_self_promote = false;
                if (bail_local) {
                    forbid_new_bails = seen_side_effect = false;
                    lbl_bail_type = lbl_bail_ovf = slow_m;
                } else {
                    forbid_new_bails = true;
                    seen_side_effect = prev_se;
                }
                emit_ic_guards(*this, self_o, mrec, (ci == 0 && n_cands == 2) ? next_lbl : slow_m);

                uint16_t saved_root_self = v_root_self;
                auto saved_pmap = std::move(promoted_self_map);
                auto saved_pfields = std::move(promoted_self_fields);
                promoted_self_map = ArenaHashMap<std::string_view, size_t>(arena);
                promoted_self_fields = ArenaVec<PromotedSelfField>(arena);
                bool did_prom = false, has_mut_prom = false;
                if (guard_cls && (guard_cls->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
                    guard_cls->tp_getattro == PyObject_GenericGetAttr) {
                    ArenaHashSet<std::string_view> m_mut(arena);
                    ArenaVec<uint8_t> m_mp(arena);
                    if (m_mp.resize_zeroed(size_t(mco->co_argcount))) {
                        bool m_rec = false, m_ext = false;
                        scan_mutations(arena, mfn, 0, m_mut, m_mp, m_rec, guard_cls, &m_ext);
#if defined(Py_GIL_DISABLED)
                        const bool iv_ok = !(guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES);
#else
                        const bool iv_ok = true;
#endif
                        if (!m_ext && !m_rec && iv_ok && !arena.oom()) {
                            if ((guard_cls->tp_flags & Py_TPFLAGS_INLINE_VALUES) &&
                                mrec.shadow_mode != ic::IcMethodShadowMode::InlineNegCache) {
                                emit_inline_values_guard(self_o, kInvalidVReg, guard_cls, slow_m);
                            }
                            ArenaHashSet<std::string_view> seen_m(arena);
                            rt::for_each_bytecode<false>(mco, [&](const rt::DecodedBc& ins) {
                                if (arena.oom()) return false;
                                const bool ld = (ins.base_op == LOAD_ATTR && !(ins.arg & 1));
                                if (!ld && ins.base_op != STORE_ATTR) return true;
                                int nidx = ld ? (ins.arg >> 1) : ins.arg;
                                if (nidx >= PyTuple_GET_SIZE(mco->co_names)) return true;
                                PyObject* nm_o = PyTuple_GET_ITEM(mco->co_names, nidx);
                                const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                                if (nm_sv.empty() || seen_m.contains(nm_sv)) return true;
                                if (!seen_m.insert(nm_sv)) return false;
                                AttrLayout lay = resolve_attr_offset(guard_cls, nm_o);
                                if (!lay.found || !lay.can_store) return true;
                                ValType fvt = infer_class_attr_hint(guard_cls, nm_o).vt;
                                if (fvt != ValType::Int64 && fvt != ValType::Float64) return true;
                                if (self_val.sample_inst &&
                                    Py_TYPE(self_val.sample_inst) == guard_cls) {
                                    PyObject* lfv = peek_live_attr_value(self_val.sample_inst, lay);
                                    if (lfv &&
                                        ((fvt == ValType::Float64 && !PyFloat_CheckExact(lfv)) ||
                                         (fvt == ValType::Int64 && !is_exact_py_int(lfv))))
                                        return true;
                                }
                                if (!bail_local && fvt == ValType::Int64 && m_mut.contains(nm_sv))
                                    return true;
                                if (!promote_scalar_self_field(self_o, nm_o, nm_sv, lay.offset, fvt,
                                                               slow_m)) return false;
                                did_prom = true;
                                if (m_mut.contains(nm_sv)) has_mut_prom = true;
                                return true;
                            });
                            if (did_prom) v_root_self = self_o;
                        }
                    }
                }

                uint16_t saved_exc = lbl_callee_exc, saved_div0 = lbl_raise_div0;
                uint16_t saved_ovf = lbl_raise_overflow;
                uint16_t inl_exc = 0, inl_div0 = 0, inl_ovf = 0;
                if (has_mut_prom) {
                    lbl_callee_exc = inl_exc = mp.new_label();
                    lbl_raise_div0 = inl_div0 = mp.new_label();
                    lbl_raise_overflow = inl_ovf = mp.new_label();
                }

                PyObject* g_smp = (self_val.sample_inst &&
                                   Py_TYPE(self_val.sample_inst) == guard_cls)
                    ? self_val.sample_inst : nullptr;
                BVal g_self = make_borrowed_obj(self_o, guard_cls, self_val.elem_vt, g_smp);
                BVal inl_ret;
                const bool inl_ok =
                    run_inlined_callee(mfn, mco, &g_self, pos_args, depth + 1, inl_ret) &&
                    !emitted_forbidden_bail && !retry_without_sroa && !retry_without_self_promote &&
                    (discard_result || inl_ret.kind == BKind::Scalar ||
                     inl_ret.kind == BKind::PyObj);
                lbl_callee_exc = saved_exc; lbl_raise_div0 = saved_div0;
                lbl_raise_overflow = saved_ovf;

                bool any_pf_mut = false;
                if (inl_ok && has_mut_prom) {
                    for (const auto& pf : promoted_self_fields)
                        if (pf.mutated) { any_pf_mut = true; break; }
                    auto emit_commits = [&](bool cold_exc) {
                        for (const auto& pf : promoted_self_fields) {
                            if (!pf.mutated) continue;
                            if (pf.vt == ValType::Float64)
                                emit_slot_commit_f64(self_o, pf.byte_off, pf.vreg, !cold_exc);
                            else if (!cold_exc) {
                                uint16_t old_i = mp.ld_i64(self_o, pf.byte_off, cur_line);
                                uint16_t bx = box_val(pf.vt == ValType::Bool
                                    ? BVal::make_bool(pf.vreg) : BVal::make_i64(pf.vreg));
                                emit_inline_incref(bx);
                                mp.st_i64(self_o, pf.byte_off, bx, cur_line);
                                emit_inline_decref(old_i);
                            } else
                                (void)call_rt(&v16_rt_slot_store_i64_fast,
                                              "v16_rt_slot_store_i64_fast",
                                              {self_o, mp.imm_i64(pf.byte_off, cur_line), pf.vreg},
                                              true);
                        }
                    };
                    uint16_t after_exc = mp.new_label();
                    if (any_pf_mut) emit_commits(false);
                    mp.jmp(after_exc, cur_line);
                    if (any_pf_mut) {
                        mp.mark(inl_div0, cur_line);
                        (void)call_rt(&v16_rt_raise_div0, "v16_rt_raise_div0", {}, true);
                        mp.jmp(inl_exc, cur_line); mp.mark(inl_ovf, cur_line);
                        (void)call_rt(&v16_rt_raise_overflow, "v16_rt_raise_overflow", {}, true);
                        mp.mark(inl_exc, cur_line);
                        uint16_t se_o = call_rt(&v16_rt_exc_save, "v16_rt_exc_save", {}, true);
                        emit_commits(true);
                        (void)call_rt(&v16_rt_exc_restore, "v16_rt_exc_restore", {se_o}, true);
                        mp.jmp(lbl_callee_exc, cur_line);
                    } else {
                        mp.mark(inl_div0, cur_line); mp.jmp(lbl_raise_div0, cur_line);
                        mp.mark(inl_ovf, cur_line); mp.jmp(lbl_raise_overflow, cur_line);
                        mp.mark(inl_exc, cur_line); mp.jmp(lbl_callee_exc, cur_line);
                    }
                    mp.mark(after_exc, cur_line);
                }
                v_root_self = saved_root_self;
                promoted_self_map = std::move(saved_pmap);
                promoted_self_fields = std::move(saved_pfields);
                if (!inl_ok) { all_ok = false; break; }
                if (n_cands == 1)
                    ret_bool = !discard_result && inl_ret.kind == BKind::Scalar &&
                               inl_ret.vt == ValType::Bool;
                if (!discard_result) mov_i64(out_v, ret_bool ? inl_ret.vreg : box_val(inl_ret));
                mp.jmp(done_m, cur_line);
            }
            lbl_bail_type = saved_bt; lbl_bail_ovf = saved_bo;
            forbid_new_bails = prev_forbid; emitted_forbidden_bail = prev_emit;
            retry_without_self_promote = prev_rsp;
            if (all_ok) {
                for (int ci = 0; ci < n_cands; ++ci)
                    record_inlined_func(recs[size_t(ci)].method_fn, "inline_py_func", nullptr,
                                        recs[size_t(ci)].guarded_tp);
                ++unit.fast_ops;
                MethPicSite* mpic = alloc_meth_pic(
                    mname, recs[0].guarded_tp, recs[0].method_fn, recs[0].guarded_ver);
                if (n_cands == 2 && recs[1].guarded_tp && recs[1].method_fn)
                    (void)ic::populate_meth_pic_entry(*mpic, 1, recs[1].guarded_tp,
                                                      recs[1].method_fn);
                mp.mark(slow_m, cur_line);
                seen_side_effect = true;
                uint16_t r = emit_pic_vcmethod_call(
                    ld_cp_ptr(mpic, "meth_pic"), self_o, pos_args, int64_t(1 + pos_args.size()),
                    mp.imm_i64(0, cur_line), true);
                if (discard_result) emit_inline_decref(r);
                else {
                    uint16_t nr = keep_in_nursery(r);
                    mov_i64(out_v, ret_bool ? to_truthy_i64(BVal::make_obj(nr)) : nr);
                }
                mp.mark(done_m, cur_line);
                if (discard_result) return BVal::make_pad();
                return ret_bool ? BVal::make_bool(out_v) : deliver_res(make_borrowed_obj(out_v));
            }
            retry_without_sroa = prev_rs;
            restore_ckpt(ck);
        }

        seen_side_effect = true;
        uint16_t self_o = box_val(self_val);
        int64_t tot = int64_t(1 + pos_args.size()) - (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        uint16_t kw_o = kwnames ? const_pyobj(kwnames, "kwnames") : mp.imm_i64(0, cur_line);
        MethPicSite* mpic = alloc_meth_pic(mname, self_val.exact_tp, fn_val.meth_fn,
                                           fn_val.meth_tp_ver);
        ++unit.fast_ops;
        uint16_t r = emit_pic_vcmethod_call(ld_cp_ptr(mpic, "meth_pic"), self_o, pos_args, tot,
                                            kw_o, false);
        emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj);
        return finalize_call_obj(r, discard_result, dest_pyslot, nullptr);
    }

    PyObject* kc = fn_val.known_const;
    if (!kwnames && kc) {
        int arity = 0;
        LibmId lid = identify_libm(kc, arity);
        auto emit_sqrt_or_fabs = [&](uint16_t src) {
            uint16_t d = mp.new_vreg(true);
            emit_u1((lid == LibmId::Sqrt) ? MachOp::SqrtF64 : MachOp::AbsF64, d, src);
            emit_ssa_rec((lid == LibmId::Sqrt) ? SsaOp::SqrtF64 : SsaOp::AbsF64, ValType::Float64);
            return d;
        };
        if (lid != LibmId::None && int(full_args.size()) == arity &&
            (can_bail() || (full_args[0].kind == BKind::Scalar &&
                            (arity == 1 || full_args[1].kind == BKind::Scalar)))) {
            uint16_t a0 = to_f64(full_args[0]);
            if (lid == LibmId::Sqrt || lid == LibmId::Log) {
                uint16_t dom = mp.new_label();
                mp.br_fcmp((lid == LibmId::Log) ? CondCode::Le : CondCode::Lt, a0,
                           mp.imm_f64(0.0, cur_line), dom, cur_line);
                emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain),
                                     "v16_rt_raise_math_domain", dom);
            }
            if (lid == LibmId::Sqrt || lid == LibmId::Fabs)
                return BVal::make_f64(emit_sqrt_or_fabs(a0));
            if (arity == 1) {
                emit_ssa_rec(SsaOp::CallLibm1F64, ValType::Float64);
                return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid),
                                                  "libm1", {a0}, cur_line));
            }
            uint16_t a1 = to_f64(full_args[1]);
            if (lid == LibmId::Pow) {
                uint16_t dom = mp.new_label(), z_ok = mp.new_label();
                mp.br_fcmp(CondCode::Lt, a0, mp.imm_f64(0.0, cur_line), dom, cur_line);
                mp.br_fcmp(CondCode::Ne, a0, mp.imm_f64(0.0, cur_line), z_ok, cur_line);
                mp.br_fcmp(CondCode::Lt, a1, mp.imm_f64(0.0, cur_line), dom, cur_line);
                mp.mark(z_ok, cur_line);
                emit_cold_raise_void(reinterpret_cast<void*>(&v16_rt_raise_math_domain),
                                     "v16_rt_raise_math_domain", dom);
            }
            emit_ssa_rec(SsaOp::CallLibm2F64, ValType::Float64);
            return BVal::make_f64(emit_c_call(mp, MachOp::CallConstPtrF64, libm_fn_ptr(lid),
                                              "libm2", {a0, a1}, cur_line));
        }
        if ((lid == LibmId::Sqrt || lid == LibmId::Fabs) && full_args.size() == 1 &&
            full_args[0].kind == BKind::PyObj) {
            uint16_t py_a = full_args[0].vreg, slow_m = mp.new_label();
            emit_guard_type(py_a, &PyFloat_Type, slow_m, "PyFloat_Type");
            uint16_t f0 = mp.ld_f64(py_a, abi::PYFLOAT_FVAL_OFF, cur_line);
            if (lid == LibmId::Sqrt)
                mp.br_fcmp(CondCode::Lt, f0, mp.imm_f64(0.0, cur_line), slow_m, cur_line);
            uint16_t fast_d = emit_sqrt_or_fabs(f0);
            ++unit.fast_ops;
            uint16_t out_f = join_vreg(true, fast_d, slow_m, [&] {
                if (!no_observable_mutations) seen_side_effect = true;
                uint16_t r = call_rt_nz(
                    &v16_rt_vectorcall, "v16_rt_vectorcall",
                    {const_pyobj(kc, "libm_fn"), stage_vc_args(full_args.span()),
                     mp.imm_i64(1, cur_line), mp.imm_i64(0, cur_line)}, true);
                uint16_t cf_v = mp.ld_f64(r, abi::PYFLOAT_FVAL_OFF, cur_line);
                emit_inline_decref(r);
                return cf_v;
            });
            return discard_result ? BVal::make_pad() : deliver_res(BVal::make_f64(out_f));
        }
        if (kc == reinterpret_cast<PyObject*>(&PyFloat_Type) && full_args.size() == 1 &&
            full_args[0].kind == BKind::Scalar) return BVal::make_f64(to_f64(full_args[0]));
        if (kc == reinterpret_cast<PyObject*>(&PyLong_Type) && full_args.size() == 1 &&
            full_args[0].kind == BKind::Scalar) {
            if (full_args[0].vt != ValType::Float64) return BVal::make_i64(full_args[0].vreg);
            emit_ssa_rec(SsaOp::FloatToInt, ValType::PyObj);
            uint16_t r = emit_c_call(mp, MachOp::CallConstPtrBoxF64,
                                     reinterpret_cast<void*>(&v16_rt_f64_to_int),
                                     "v16_rt_f64_to_int", {full_args[0].vreg}, cur_line);
            br_z(r, lbl_callee_exc);
            return BVal::make_obj(keep_in_nursery(r), nullptr, &PyLong_Type);
        }
        if (kc == reinterpret_cast<PyObject*>(&PyBool_Type) && full_args.size() == 1)
            return BVal::make_bool(to_truthy_i64(full_args[0]));

        if (PyCFunction_CheckExact(kc)) {
            auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
            const char* nm = cf->m_ml->ml_name;
            if (full_args.size() == 1 && !std::strcmp(nm, "abs") &&
                full_args[0].kind == BKind::Scalar) {
                if (full_args[0].vt == ValType::Float64) {
                    uint16_t d = mp.new_vreg(true);
                    emit_u1(MachOp::AbsF64, d, full_args[0].vreg);
                    emit_ssa_rec(SsaOp::AbsF64, ValType::Float64);
                    return BVal::make_f64(d);
                }
                uint16_t x = full_args[0].vreg, neg = mp.new_vreg(false);
                uint16_t ovf_a = can_bail() ? lbl_bail_ovf : mp.new_label();
                mp.emit({.op = MachOp::SubI64Ovf, .dst = neg, .lhs = mp.imm_i64(0, cur_line),
                         .rhs = x, .target_label = ovf_a, .py_line = cur_line});
                uint16_t d = select_i64(neg, x, cmp_i64(CondCode::Lt, x, mp.imm_i64(0, cur_line)));
                return can_bail() ? BVal::make_i64(d)
                                  : finish_i64_unary_ovf(d, ovf_a, &PyNumber_Absolute,
                                                         "PyNumber_Absolute", full_args[0]);
            }
            if (full_args.size() == 1 && !std::strcmp(nm, "len")) {
                if (full_args[0].kind == BKind::VirtTuple)
                    return BVal::make_i64(mp.imm_i64(full_args[0].agg_n, cur_line), true,
                                          full_args[0].agg_n);
                PyTypeObject* etp = full_args[0].exact_tp;
                if (full_args[0].kind == BKind::PyObj &&
                    (etp == &PyList_Type || etp == &PyTuple_Type || etp == &PyBytes_Type ||
                     etp == &PyByteArray_Type ||
                     (rt::get_array_type() && etp == rt::get_array_type()))) {
                    uint16_t v0 = full_args[0].vreg;
                    if (full_args[0].proven_list_f64 || can_bail()) {
                        if (!full_args[0].proven_list_f64) emit_guard_type(v0, etp, lbl_bail_type);
                        ++unit.fast_ops;
                        return BVal::make_i64(mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line),
                                              false, 0, I64Bound::Fits61);
                    }
                    ++unit.fast_ops;
                    uint16_t slow_ln = mp.new_label();
                    emit_guard_type(v0, etp, slow_ln);
                    uint16_t fast_ln = mp.ld_i64(v0, abi::PYVAR_SIZE_OFF, cur_line);
                    return BVal::make_i64(join_vreg(false, fast_ln, slow_ln, [&] {
                        if (!no_observable_mutations) seen_side_effect = true;
                        return call_rt_nonneg(&PyObject_Length, "PyObject_Length", {v0}, true);
                    }));
                }
            }
            if (full_args.size() == 2 && !std::strcmp(nm, "isinstance")) {
                if (full_args[0].kind == BKind::VirtStruct && full_args[0].exact_tp &&
                    full_args[1].known_const && PyType_Check(full_args[1].known_const)) {
                    int sub = PyType_IsSubtype(
                        full_args[0].exact_tp,
                        reinterpret_cast<PyTypeObject*>(full_args[1].known_const));
                    ++unit.fast_ops;
                    return BVal::make_bool(mp.imm_i64(sub ? 1 : 0, cur_line), true, sub ? 1 : 0);
                }
                ++unit.fast_ops;
                return BVal::make_bool(call_rt_nonneg(
                    &v16_rt_isinstance, "v16_rt_isinstance",
                    {box_val(full_args[0]), box_val(full_args[1])}));
            }
            if (full_args.size() == 2 && (!std::strcmp(nm, "min") || !std::strcmp(nm, "max")) &&
                full_args[0].kind == BKind::Scalar && full_args[1].kind == BKind::Scalar &&
                full_args[0].vt == full_args[1].vt &&
                (full_args[0].vt == ValType::Float64 || full_args[0].vt == ValType::Int64)) {
                const bool is_f = (full_args[0].vt == ValType::Float64);
                CondCode cc = !std::strcmp(nm, "min") ? CondCode::Lt : CondCode::Gt;
                uint16_t a = full_args[0].vreg, b = full_args[1].vreg, d = mp.new_vreg(is_f);
                uint16_t c = is_f ? cmp_f64(cc, b, a) : cmp_i64(cc, b, a);
                mp.emit({.op = is_f ? MachOp::SelectF64 : MachOp::SelectI64,
                         .dst = d, .lhs = b, .rhs = a, .fn_vreg = c, .py_line = cur_line});
                return is_f ? BVal::make_f64(d) : BVal::make_i64(d);
            }
        }

        if (PyType_Check(kc)) {
            auto* tp = reinterpret_cast<PyTypeObject*>(kc);
            auto lookup_init = [&](PyFunctionObject*& ifn, PyCodeObject*& ico) {
                PyObject* io = _PyType_Lookup(tp, PyUnicode_InternFromString("__init__"));
                if (!io || !PyFunction_Check(io)) return false;
                ifn = reinterpret_cast<PyFunctionObject*>(io);
                ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
                return can_inline_callee(ifn, ico, depth + 1);
            };
            PyFunctionObject* ifn = nullptr; PyCodeObject* ico = nullptr;
            if (allow_sroa && !discard_result && dest_pyslot < 0) {
                SroaClassSchema sch = inspect_sroa_class(tp);
                if (sch.ok && tp->tp_dict && PyDict_Check(tp->tp_dict) && lookup_init(ifn, ico)) {
                    Checkpoint ck = save_ckpt(); const bool prev_rs = retry_without_sroa;
                    const int sid = int(sroa_objs.size());
                    if (sroa_objs.push_back(VirtualObjState{tp, sch, {}, {}, false})) {
                        BVal vself, dummy_ret;
                        vself.kind = BKind::VirtStruct; vself.sroa_id = sid; vself.exact_tp = tp;
                        if (run_inlined_callee(ifn, ico, &vself, full_args.span(), depth + 1,
                                               dummy_ret)) {
                            const auto& st = sroa_objs[size_t(sid)];
                            bool ok_init = !st.escaped;
                            for (int i = 0; i < st.schema.num_fields; ++i)
                                ok_init &= st.init[size_t(i)];
                            if (ok_init) {
                                record_inlined_func(ifn, "sroa_virt_struct", tp->tp_name, tp);
                                return vself;
                            }
                        }
                    }
                    retry_without_sroa = prev_rs; restore_ckpt(ck);
                }
            }
            if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && tp->tp_itemsize == 0 &&
                tp->tp_new == PyBaseObject_Type.tp_new && !tp->tp_finalize &&
                lookup_init(ifn, ico)) {
                Checkpoint ck = save_ckpt(); const bool prev_rs = retry_without_sroa;
                uint16_t tp_v = const_pyobj(reinterpret_cast<PyObject*>(tp), tp->tp_name);
                uint16_t held = keep_in_nursery(
                    call_rt_nz(&v16_rt_alloc_heap_obj, "v16_rt_alloc_heap_obj", {tp_v}));
                BVal inst_bv = BVal::make_obj(held, nullptr, tp, ValType::Unknown, nullptr, false);
                BVal dummy_ret;
                if (run_inlined_callee(ifn, ico, &inst_bv, full_args.span(), depth + 1,
                                       dummy_ret) && !retry_without_sroa) {
                    seen_side_effect = true; ++unit.fast_ops;
                    record_inlined_func(ifn, "fast_alloc_init", tp->tp_name);
                    return discard_result ? BVal::make_pad() : deliver_res(inst_bv);
                }
                retry_without_sroa = prev_rs; restore_ckpt(ck);
            }
        }
        if (PyFunction_Check(kc)) {
            auto* cfn = reinterpret_cast<PyFunctionObject*>(kc);
            auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
            if (can_inline_callee(cfn, cco, depth + 1)) {
                Checkpoint ck = save_ckpt(); BVal inl_ret;
                if (run_inlined_callee(cfn, cco, nullptr, full_args.span(), depth + 1, inl_ret) &&
                    !retry_without_sroa) {
                    record_inlined_func(cfn, "inline_py_func"); ++unit.fast_ops;
                    return discard_result ? BVal::make_pad() : deliver_res(inl_ret);
                }
                restore_ckpt(ck);
                if (retry_without_sroa) return BVal::make_null();
            }
        }

        if (PyCFunction_CheckExact(kc) && !has_self) {
            auto* cf = reinterpret_cast<PyCFunctionObject*>(kc);
            const int fl = cf->m_ml->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
            const char* tag = (fl == METH_NOARGS && full_args.empty()) ? "c_wheel_meth_noargs"
                : (fl == METH_O && full_args.size() == 1) ? "c_wheel_meth_o"
                : ((fl == METH_FASTCALL || fl == (METH_FASTCALL | METH_KEYWORDS)) &&
                   full_args.size() <= 16) ? "c_wheel_meth_fastcall" : nullptr;
            if (tag) {
                seen_side_effect = true; keep_py_ref(kc);
                uint16_t ms = cf->m_self ? const_pyobj(cf->m_self, "m_self")
                                         : mp.imm_i64(0, cur_line);
                uint16_t r = 0;
                SsaOp sop = SsaOp::CallVectorcall;
                if (fl == METH_NOARGS) {
                    r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                   {ms, mp.imm_i64(0, cur_line)});
                    sop = SsaOp::CallCFunctionNoArgs;
                } else if (fl == METH_O) {
                    r = call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                   {ms, box_val(full_args[0])});
                    sop = SsaOp::CallCFunctionO;
                } else {
                    uint16_t stg = stage_vc_args(full_args.span());
                    uint16_t n_v = mp.imm_i64(int64_t(full_args.size()), cur_line);
                    r = (fl == METH_FASTCALL)
                        ? call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name, {ms, stg, n_v})
                        : call_rt_nz(cf->m_ml->ml_meth, cf->m_ml->ml_name,
                                     {ms, stg, n_v, mp.imm_i64(0, cur_line)});
                }
                emit_ssa_rec(sop, ValType::PyObj); ++unit.fast_ops;
                unit.intrinsics.push_back({cur_line, tag, cf->m_ml->ml_name});
                return finalize_call_obj(r, discard_result, dest_pyslot);
            }
        }
        vectorcallfunc vcf = PyVectorcall_Function(kc);
        if (vcf && !PyFunction_Check(kc) && full_args.size() <= 16) {
            if (!(no_observable_mutations && kc == reinterpret_cast<PyObject*>(&PyRange_Type)))
                seen_side_effect = true;
            uint16_t fn_o = const_pyobj(kc, "wheel_vc_callable"),
                     stg = stage_vc_args(full_args.span());
            uint16_t r = call_rt_nz(vcf, "wheel_vectorcall",
                                    {fn_o, stg, mp.imm_i64(int64_t(full_args.size()), cur_line),
                                     mp.imm_i64(0, cur_line)});
            emit_ssa_rec(SsaOp::CallVectorcall, ValType::PyObj); ++unit.fast_ops;
            unit.intrinsics.push_back({cur_line, "c_wheel_vectorcall", Py_TYPE(kc)->tp_name});
            auto* htp = PyType_Check(kc) ? reinterpret_cast<PyTypeObject*>(kc) : nullptr;
            PyTypeObject* rtp = (htp == &PyRange_Type || htp == &PyList_Type ||
                                 (htp && (htp->tp_flags & Py_TPFLAGS_HEAPTYPE)))
                ? htp : nullptr;
            BVal res_v = finalize_call_obj(r, discard_result, dest_pyslot, rtp);
            if (rtp == &PyList_Type && full_args.size() == 1 &&
                full_args[0].exact_tp == &PyRange_Type)
                res_v.elem_vt = ValType::Int64;
            return res_v;
        }
    }

    if (full_args.size() <= 16) {
        seen_side_effect = true;
        uint16_t fn_o = box_val(fn_val), stg = stage_vc_args(full_args.span());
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

} // namespace v16::detail
