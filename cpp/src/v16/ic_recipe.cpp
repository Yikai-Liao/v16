// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "ic_recipe.hpp"

#include <initializer_list>
#include <iterator>
#include <new>
#include <utility>

#include "cpython_core_island.hpp"
#include "v16/abi_layout.hpp"

namespace v16 {
AttrPicSite::~AttrPicSite() noexcept {
    for (auto& e : entries) { delete e.recipe; e.recipe = nullptr; }
}
MethPicSite::~MethPicSite() noexcept {
    for (auto& e : entries) { delete e.recipe; e.recipe = nullptr; }
}
} // namespace v16

namespace v16::ic {
namespace {

template <typename T>
inline uint64_t ptr_u64(T* p) noexcept { return reinterpret_cast<uint64_t>(p); }

inline void push_ops(IcRecipe& r, std::initializer_list<IcInst> xs) noexcept {
    for (const IcInst& x : xs) r.push(x);
}

inline bool assign_type_version(PyTypeObject* tp, uint32_t& out_ver) noexcept {
    return tp && (tp->tp_version_tag != 0u || PyUnstable_Type_AssignVersionTag(tp) != 0) &&
           ((out_ver = tp->tp_version_tag) != 0u);
}

inline void reset_fast_i16(AttrPicSite& s) noexcept {
    s.fast_i16_tp = nullptr; s.fast_i16_ver = 0u; s.fast_i16_off = 0;
}

inline bool store_entry_recipe(IcRecipe*& slot, IcRecipe&& r) noexcept {
    return slot ? ((*slot = std::move(r)), true)
                : ((slot = new (std::nothrow) IcRecipe(std::move(r))) != nullptr);
}

} // namespace

const char* ic_op_name(IcOp op) noexcept {
    static constexpr const char* NAMES[] = {
        "Nop", "GuardType", "GuardTypeVer", "GuardGenericGetAttr", "GuardNoManagedDict",
        "GuardInlineValid", "GuardInlineAbsent", "GuardInlineKeyEq", "GuardSwarShape",
        "LoadFixedSlot", "StoreFixedSlot", "LoadInlineSlot", "StoreInlineSlot",
        "LoadSwarSlot", "StoreSwarSlot", "LoadDescrMethod", "CallVectorcall"};
    return (size_t(op) < std::size(NAMES)) ? NAMES[size_t(op)] : "Unknown";
}

static IcRecipe build_attr_recipe(PyTypeObject* tp, PyObject* anm, bool for_store) noexcept {
    uint32_t ver = 0u;
    if (!tp || !anm || !PyUnicode_Check(anm) || !assign_type_version(tp, ver)) return {};
    const IcKind kind = for_store ? IcKind::SetAttr : IcKind::GetAttr;
    const uint8_t st = for_store ? 1u : 0u;
    if (auto sh_hold = swar::lookup_shape_shared(tp);
        sh_hold && !sh_hold->demoted.load(std::memory_order_acquire)) {
        if (!(for_store ? swar::has_swar_setattro(tp) : swar::has_swar_getattro(tp))) return {};
        const int32_t slot = sh_hold->find_slot(anm);
        if (slot < 0) return {};
        if (PyObject* d = v16::core::lookup_type_attr_ref(tp, anm)) return Py_DECREF(d), IcRecipe{};
        const auto* sh = sh_hold.get();
        IcRecipe r{.kind = kind, .storage = IcAttrStorage::SwarSlot, .can_store = 1u,
                   .slot_idx = uint16_t(slot), .guarded_tp = tp, .guarded_ver = ver,
                   .byte_off = abi::PYOBJECT_SIZE + 16 + slot * 8,
                   .swar_shape = sh, .swar_shape_hold = std::move(sh_hold)};
        push_ops(r, {{IcOp::GuardType, 0u, 0u, 0, ptr_u64(tp)},
                     {IcOp::GuardTypeVer, 0u, 0u, 0, ver},
                     {IcOp::GuardSwarShape, 0u, uint16_t(sh->shape_id), abi::MANAGED_DICT_OFF,
                      ptr_u64(sh)},
                     {for_store ? IcOp::StoreSwarSlot : IcOp::LoadSwarSlot, st, r.slot_idx,
                      r.byte_off, ptr_u64(sh)}});
        return r;
    }
    const auto lay = v16::core::resolve_pic_attr_layout(tp, anm);
    if (!lay.found || (for_store && !lay.can_store)) return {};
    IcRecipe r{.kind = kind,
               .storage = lay.is_slot ? IcAttrStorage::FixedSlot : IcAttrStorage::InlineValues,
               .can_store = uint8_t(lay.can_store ? 1u : 0u), .slot_idx = lay.slot_idx,
               .guarded_tp = tp, .guarded_ver = ver, .byte_off = lay.offset,
               .valid_off = lay.is_slot ? 0 : int32_t(tp->tp_basicsize + abi::PYDICTV_VALID_OFF)};
    push_ops(r, {{IcOp::GuardType, 0u, 0u, 0, ptr_u64(tp)}, {IcOp::GuardTypeVer, 0u, 0u, 0, ver}});
    if (!for_store)
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0, ptr_u64(&PyObject_GenericGetAttr)});
    if (lay.is_slot)
        r.push({for_store ? IcOp::StoreFixedSlot : IcOp::LoadFixedSlot, st, 0u, lay.offset, 0});
    else
        push_ops(r, {{IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0},
                     {IcOp::GuardInlineValid, 0u, 0u, r.valid_off, 0},
                     {for_store ? IcOp::StoreInlineSlot : IcOp::LoadInlineSlot, st, lay.slot_idx,
                      lay.offset, 0}});
    return r;
}

IcRecipe build_getattr_recipe(PyTypeObject* tp, PyObject* a) noexcept {
    return build_attr_recipe(tp, a, false);
}
IcRecipe build_setattr_recipe(PyTypeObject* tp, PyObject* a) noexcept {
    return build_attr_recipe(tp, a, true);
}

IcRecipe build_method_recipe(PyTypeObject* tp, PyObject* mnm, PyFunctionObject* kfn) noexcept {
    uint32_t ver = 0u;
    if (!tp || !mnm || !PyUnicode_Check(mnm) || !assign_type_version(tp, ver)) return {};
    auto swar_hold = swar::lookup_shape_shared(tp);
    if (swar_hold && swar_hold->demoted.load(std::memory_order_acquire)) swar_hold.reset();
    const auto* sh = swar_hold.get();
    if (sh ? !swar::has_swar_getattro(tp) : (tp->tp_getattro != &PyObject_GenericGetAttr))
        return {};
    PyObject* descr = kfn ? nullptr : v16::core::lookup_type_attr_ref(tp, mnm);
    if (!kfn && (!descr || !PyFunction_Check(descr))) return Py_XDECREF(descr), IcRecipe{};
    PyFunctionObject* fn = kfn ? kfn : reinterpret_cast<PyFunctionObject*>(descr);
    IcRecipe r{.kind = IcKind::CallMethod, .guarded_tp = tp, .guarded_ver = ver, .method_fn = fn};
    push_ops(r, {{IcOp::GuardType, 0u, 0u, 0, ptr_u64(tp)}, {IcOp::GuardTypeVer, 0u, 0u, 0, ver}});
    if (sh) {
        r.shadow_mode = IcMethodShadowMode::SwarNegCache;
        r.shadow_match_idx = sh->find_slot(mnm);
        r.swar_shape = sh; r.swar_shape_hold = std::move(swar_hold);
        push_ops(r, {{IcOp::GuardSwarShape, 0u, uint16_t(sh->shape_id), abi::MANAGED_DICT_OFF,
                      ptr_u64(sh)},
                     {IcOp::GuardInlineAbsent, uint8_t(IcMethodShadowMode::SwarNegCache),
                      uint16_t(r.shadow_match_idx >= 0 ? r.shadow_match_idx : 0xFFFFu),
                      r.shadow_match_idx, ptr_u64(sh)}});
    } else {
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0, ptr_u64(&PyObject_GenericGetAttr)});
        if (!(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
            r.shadow_mode = IcMethodShadowMode::NoInstanceDict;
        } else {
#if !defined(Py_GIL_DISABLED)
            if (const auto sg = v16::core::inspect_inline_shadow_guard(tp, mnm); sg.ok) {
                r.shadow_mode = IcMethodShadowMode::InlineNegCache;
                r.shadow_dk_ver = sg.dk_version;
                r.valid_off = int32_t(tp->tp_basicsize + abi::PYDICTV_VALID_OFF);
                r.shadow_match_idx = sg.match_idx;
                r.shadow_val_off = (sg.match_idx >= 0)
                    ? int32_t(tp->tp_basicsize + abi::PYDICTV_VALUES_OFF + sg.match_idx * 8) : 0;
                r.shadow_nentries_off = sg.dk_nentries_off; r.shadow_dk_ver_off = sg.dk_version_off;
                r.shadow_dk_ptr = sg.dk_ptr; r.shadow_nentries = sg.nentries;
                push_ops(r, {{IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0},
                             {IcOp::GuardInlineKeyEq, 0u, 0u, r.shadow_dk_ver_off,
                              ptr_u64(sg.dk_ptr)},
                             {IcOp::GuardInlineAbsent, uint8_t(IcMethodShadowMode::InlineNegCache),
                              uint16_t(sg.match_idx >= 0 ? sg.match_idx : 0xFFFFu),
                              r.shadow_val_off, uint64_t(sg.nentries)}});
            }
#endif
            if (r.shadow_mode == IcMethodShadowMode::SlowCheck)
                r.push({IcOp::GuardInlineAbsent, uint8_t(IcMethodShadowMode::SlowCheck), 0u, 0,
                        ptr_u64(mnm)});
        }
    }
    push_ops(r, {{IcOp::LoadDescrMethod, 0u, 0u, 0, ptr_u64(fn)},
                 {IcOp::CallVectorcall, 0u, 0u, 0, ptr_u64(fn)}});
    Py_XDECREF(descr);
    return r;
}

bool populate_attr_pic_entry(AttrPicSite& site, int idx, PyTypeObject* tp, bool st) noexcept {
    if (idx < 0 || idx >= 4 || !tp || !site.attr_name) return false;
    IcRecipe r = build_attr_recipe(tp, site.attr_name, st);
    auto& e = site.entries[idx];
    if (!r.valid() || !store_entry_recipe(e.recipe, std::move(r))) {
        const uint32_t nv = (!r.valid() && e.tp == tp) ? tp->tp_version_tag : 0u;
        if (idx == 0) reset_fast_i16(site);
        delete e.recipe;
        e = {.tp = e.tp, .tp_ver = nv};
        return false;
    }
    IcRecipe* rp = e.recipe;
    e = {.tp = tp, .tp_ver = rp->guarded_ver, .byte_off = rp->byte_off, .valid_off = rp->valid_off,
         .slot_idx = rp->slot_idx, .kind = uint8_t(rp->storage), .can_store = rp->can_store,
         .swar_shape = rp->swar_shape, .recipe = rp};
    if (idx == 0) {
        if (rp->storage == IcAttrStorage::InlineValues && tp->tp_basicsize == abi::PYOBJECT_SIZE) {
            site.fast_i16_tp = tp; site.fast_i16_ver = rp->guarded_ver;
            site.fast_i16_off = rp->byte_off;
        } else reset_fast_i16(site);
    }
    return true;
}

bool populate_meth_pic_entry(MethPicSite& site, int idx, PyTypeObject* tp,
                             PyFunctionObject* kfn) noexcept {
    if (idx < 0 || idx >= int(METH_PIC_WAY) || !tp || !site.meth_name) return false;
    IcRecipe r = build_method_recipe(tp, site.meth_name, kfn);
    auto& e = site.entries[idx];
    auto hold = std::move(e.unit_hold);
    if (!r.valid() || !store_entry_recipe(e.recipe, std::move(r))) {
        const uint32_t nv = (!r.valid() && e.tp == tp) ? tp->tp_version_tag : 0u;
        delete e.recipe;
        e = {.tp = e.tp, .tp_ver = nv, .unit_hold = std::move(hold)};
        return false;
    }
    IcRecipe* rp = e.recipe;
    site.tps[idx] = tp;
    e = {.tp = tp, .tp_ver = rp->guarded_ver, .fn = rp->method_fn, .unit_hold = std::move(hold),
         .shadow_dk_ptr = rp->shadow_dk_ptr, .shadow_nentries = rp->shadow_nentries,
         .shadow_dk_ver = rp->shadow_dk_ver, .shadow_match_idx = rp->shadow_match_idx,
         .shadow_val_off = rp->shadow_val_off, .shadow_nentries_off = rp->shadow_nentries_off,
         .shadow_dk_ver_off = rp->shadow_dk_ver_off, .valid_off = rp->valid_off,
         .shadow_mode = uint8_t(rp->shadow_mode), .swar_shape = rp->swar_shape, .recipe = rp};
    return true;
}

static bool pass_recipe_guard(const IcRecipe& r, const IcInst& ins, PyObject* obj, PyTypeObject* tp,
                              const char* sb, bool for_store, PyObject* mname) noexcept {
    switch (ins.op) {
        case IcOp::Nop: return true;
        case IcOp::GuardType: return ptr_u64(tp) == ins.operand;
        case IcOp::GuardTypeVer:
            return tp->tp_version_tag != 0u && tp->tp_version_tag == ins.operand;
        case IcOp::GuardGenericGetAttr: return tp->tp_getattro == &PyObject_GenericGetAttr;
        case IcOp::GuardNoManagedDict: return v16::core::get_managed_dict(obj) == nullptr;
        case IcOp::GuardInlineValid:
#if !defined(Py_GIL_DISABLED)
            return *reinterpret_cast<const uint8_t*>(sb + ins.offset) != 0u;
#else
            return false;
#endif
        case IcOp::GuardInlineKeyEq:
#if !defined(Py_GIL_DISABLED)
            return r.kind == IcKind::CallMethod ||
                   *reinterpret_cast<const void* const*>(
                       reinterpret_cast<const char*>(tp) + abi::PYHEAPTYPE_CACHED_KEYS_OFF) ==
                       reinterpret_cast<const void*>(ins.operand);
#else
            return false;
#endif
        case IcOp::GuardSwarShape: {
            const auto* sh = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
            return (for_store ? swar::has_swar_setattro(tp) : swar::has_swar_getattro(tp)) &&
                   (r.kind == IcKind::CallMethod || swar::is_swar_instance(obj, sh));
        }
        case IcOp::GuardInlineAbsent: {
            if (r.shadow_mode == IcMethodShadowMode::SwarNegCache)
                return swar::instance_slot_unshadowed(obj, r.swar_shape, r.shadow_match_idx);
#if !defined(Py_GIL_DISABLED)
            if (r.shadow_mode == IcMethodShadowMode::InlineNegCache &&
                *reinterpret_cast<const uint8_t*>(sb + r.valid_off) != 0u) {
                if (*reinterpret_cast<const uint8_t*>(
                        sb + r.valid_off - abi::PYDICTV_VALID_OFF + abi::PYDICTV_SIZE_OFF) == 0u)
                    return true;
                if (*reinterpret_cast<const void* const*>(
                        reinterpret_cast<const char*>(tp) + abi::PYHEAPTYPE_CACHED_KEYS_OFF) ==
                    r.shadow_dk_ptr) {
                    if (r.shadow_match_idx >= 0)
                        return !*reinterpret_cast<const void* const*>(sb + r.shadow_val_off);
                    const auto* dkb = static_cast<const char*>(r.shadow_dk_ptr);
                    return r.shadow_dk_ver
                        ? (*reinterpret_cast<const uint32_t*>(dkb + r.shadow_dk_ver_off) ==
                           r.shadow_dk_ver)
                        : (*reinterpret_cast<const int64_t*>(dkb + r.shadow_nentries_off) ==
                           r.shadow_nentries);
                }
            }
#endif
            return v16::core::instance_has_no_shadowing_attr(obj, tp, mname);
        }
        default: return false;
    }
}

static const IcInst* run_recipe_guards(const IcRecipe& r, PyObject* obj, PyTypeObject* tp,
                                       const char* sb, bool st, PyObject* mnm = nullptr) noexcept {
    for (const IcInst& ins : r.ic_recipe_ops()) {
        if (ins.op >= IcOp::LoadFixedSlot) return &ins;
        if (!pass_recipe_guard(r, ins, obj, tp, sb, st, mnm)) return nullptr;
    }
    return nullptr;
}

PyObject* exec_getattr_recipe(const IcRecipe& r, PyObject* obj, PyObject** fb,
                              bool& hit) noexcept {
    hit = false;
    const char* sb = reinterpret_cast<const char*>(obj);
    const IcInst* a = (obj && r.valid() && r.kind == IcKind::GetAttr)
        ? run_recipe_guards(r, obj, Py_TYPE(obj), sb, false) : nullptr;
    if (!a) return nullptr;
    if (a->op == IcOp::LoadSwarSlot) {
        bool miss = false;
        PyObject* v = swar::read_slot_for_pic(
            obj, reinterpret_cast<const swar::SwarShapeDescriptor*>(a->operand), a->slot_idx, fb,
            miss);
        return miss ? nullptr : ((hit = true), v);
    }
#if defined(Py_GIL_DISABLED)
    if (a->op == IcOp::LoadInlineSlot) return nullptr;
#endif
    PyObject* v = (a->op == IcOp::LoadInlineSlot || a->op == IcOp::LoadFixedSlot)
        ? *reinterpret_cast<PyObject* const*>(sb + a->offset) : nullptr;
    return v ? ((hit = true), v) : nullptr;
}

int exec_setattr_recipe(const IcRecipe& r, PyObject* obj, PyObject* val) noexcept {
    if (!obj || !val || !r.valid() || r.kind != IcKind::SetAttr || !r.can_store) return -1;
    PyTypeObject* tp = Py_TYPE(obj); char* sb = reinterpret_cast<char*>(obj);
    const IcInst* a = run_recipe_guards(r, obj, tp, sb, true);
    if (!a) return -1;
    if (a->op == IcOp::StoreFixedSlot) {
        auto* sp = reinterpret_cast<PyObject**>(sb + a->offset);
        PyObject* old = *sp; Py_INCREF(val); *sp = val; Py_XDECREF(old); return 1;
    }
    if (a->op == IcOp::StoreInlineSlot) {
#if !defined(Py_GIL_DISABLED)
        return v16::core::store_inline_value_obj(obj, tp, a->offset, a->slot_idx, val) ? 1 : -1;
#else
        return -1;
#endif
    }
    return (a->op == IcOp::StoreSwarSlot)
        ? swar::write_slot_obj(
              obj, reinterpret_cast<const swar::SwarShapeDescriptor*>(a->operand), a->slot_idx, val)
        : -1;
}

bool eval_method_guards(const IcRecipe& recipe, PyObject* self, PyObject* meth_name) noexcept {
    return self && recipe.valid() && recipe.kind == IcKind::CallMethod &&
           run_recipe_guards(recipe, self, Py_TYPE(self), reinterpret_cast<const char*>(self),
                             false, meth_name) != nullptr;
}

} // namespace v16::ic
