// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "ic_recipe.hpp"

#include <cstring>

#include "cpython_core_island.hpp"
#include "v16/abi_layout.hpp"

namespace v16 {

AttrPicSite::~AttrPicSite() noexcept {
    for (auto& e : entries) {
        if (e.recipe) {
            ic::destroy_recipe(e.recipe);
            e.recipe = nullptr;
        }
    }
}

MethPicSite::~MethPicSite() noexcept {
    for (auto& e : entries) {
        if (e.recipe) {
            ic::destroy_recipe(e.recipe);
            e.recipe = nullptr;
        }
    }
}

} // namespace v16

namespace v16::ic {

namespace {

inline bool assign_type_version(PyTypeObject* tp, uint32_t& out_ver) noexcept {
    out_ver = 0u;
    if (!tp) return false;
    if (tp->tp_version_tag == 0u) {
        if (PyUnstable_Type_AssignVersionTag(tp) == 0) return false;
    }
    out_ver = tp->tp_version_tag;
    return out_ver != 0u;
}

inline void reset_fast_i16(AttrPicSite& site) noexcept {
    site.fast_i16_tp = nullptr;
    site.fast_i16_ver = 0u;
    site.fast_i16_off = 0;
}

} // namespace

const char* ic_op_name(IcOp op) noexcept {
    switch (op) {
        case IcOp::Nop: return "Nop";
        case IcOp::GuardType: return "GuardType";
        case IcOp::GuardTypeVer: return "GuardTypeVer";
        case IcOp::GuardGenericGetAttr: return "GuardGenericGetAttr";
        case IcOp::GuardNoManagedDict: return "GuardNoManagedDict";
        case IcOp::GuardInlineValid: return "GuardInlineValid";
        case IcOp::GuardInlineAbsent: return "GuardInlineAbsent";
        case IcOp::GuardInlineKeyEq: return "GuardInlineKeyEq";
        case IcOp::GuardSwarShape: return "GuardSwarShape";
        case IcOp::GuardFuncVer: return "GuardFuncVer";
        case IcOp::LoadFixedSlot: return "LoadFixedSlot";
        case IcOp::StoreFixedSlot: return "StoreFixedSlot";
        case IcOp::LoadInlineSlot: return "LoadInlineSlot";
        case IcOp::StoreInlineSlot: return "StoreInlineSlot";
        case IcOp::LoadSwarSlot: return "LoadSwarSlot";
        case IcOp::StoreSwarSlot: return "StoreSwarSlot";
        case IcOp::LoadDescrMethod: return "LoadDescrMethod";
        case IcOp::CallVectorcall: return "CallVectorcall";
    }
    return "Unknown";
}

IcRecipe build_getattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept {
    IcRecipe r{};
    if (!tp || !attr_name || !PyUnicode_Check(attr_name)) return r;
    uint32_t ver = 0u;
    if (!assign_type_version(tp, ver)) return r;

    // 1. 48 B SWAR_UNIFIED_RC fast path (takes priority over InlineValues since dv_valid == 0!)
    if (auto shape_hold = swar::lookup_shape_shared(tp);
        shape_hold && !shape_hold->demoted.load(std::memory_order_acquire)) {
        if (!swar::has_swar_getattro(tp)) return r;
        const swar::SwarShapeDescriptor* shape = shape_hold.get();
        const int32_t slot = shape->find_slot(attr_name);
        if (slot < 0) return r;
        // Do not bypass data descriptors or class attrs shadowing the slot.
        if (PyObject* descr = v16::core::lookup_type_attr_ref(tp, attr_name)) {
            Py_DECREF(descr);
            return r;
        }
        r.kind = IcKind::GetAttr;
        r.storage = IcAttrStorage::SwarSlot;
        r.can_store = 1u;
        r.guarded_tp = tp;
        r.guarded_ver = ver;
        r.swar_shape_id = shape->shape_id;
        r.slot_idx = static_cast<uint16_t>(slot);
        r.byte_off = abi::PYOBJECT_SIZE + 16 + slot * 8;
        r.swar_shape = shape;
        r.swar_shape_hold = std::move(shape_hold);

        r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
        r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
        r.push({IcOp::GuardSwarShape, 0u, static_cast<uint16_t>(shape->shape_id),
                abi::MANAGED_DICT_OFF, reinterpret_cast<uint64_t>(shape)});
        r.push({IcOp::LoadSwarSlot, 0u, static_cast<uint16_t>(slot), r.byte_off,
                reinterpret_cast<uint64_t>(shape)});
        return r;
    }

    // 2. Fixed __slots__ or CPython InlineValues (single authority via cpython_core_island)
    const v16::core::CorePicAttrLayout lay = v16::core::resolve_pic_attr_layout(tp, attr_name);
    if (!lay.found) return r;

    r.kind = IcKind::GetAttr;
    r.storage = lay.is_slot ? IcAttrStorage::FixedSlot : IcAttrStorage::InlineValues;
    r.can_store = lay.can_store ? 1u : 0u;
    r.guarded_tp = tp;
    r.guarded_ver = ver;
    r.byte_off = lay.offset;
    r.slot_idx = lay.slot_idx;
    r.valid_off = lay.is_slot ? 0 : static_cast<int32_t>(tp->tp_basicsize + abi::PYDICTV_VALID_OFF);

    r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
    r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
    r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0,
            reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr)});
    if (lay.is_slot) {
        r.push({IcOp::LoadFixedSlot, 0u, 0u, lay.offset, 0ULL});
    } else {
        r.push({IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0ULL});
        r.push({IcOp::GuardInlineValid, 0u, 0u, r.valid_off, 0ULL});
        r.push({IcOp::LoadInlineSlot, 0u, lay.slot_idx, lay.offset, 0ULL});
    }
    return r;
}

IcRecipe build_setattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept {
    IcRecipe r{};
    if (!tp || !attr_name || !PyUnicode_Check(attr_name)) return r;
    uint32_t ver = 0u;
    if (!assign_type_version(tp, ver)) return r;

    // 1. 48 B SWAR_UNIFIED_RC fast store
    if (auto shape_hold = swar::lookup_shape_shared(tp);
        shape_hold && !shape_hold->demoted.load(std::memory_order_acquire)) {
        if (!swar::has_swar_setattro(tp)) return r;
        const swar::SwarShapeDescriptor* shape = shape_hold.get();
        const int32_t slot = shape->find_slot(attr_name);
        if (slot < 0) return r;
        if (PyObject* descr = v16::core::lookup_type_attr_ref(tp, attr_name)) {
            Py_DECREF(descr);
            return r;
        }
        r.kind = IcKind::SetAttr;
        r.storage = IcAttrStorage::SwarSlot;
        r.can_store = 1u;
        r.guarded_tp = tp;
        r.guarded_ver = ver;
        r.swar_shape_id = shape->shape_id;
        r.slot_idx = static_cast<uint16_t>(slot);
        r.byte_off = abi::PYOBJECT_SIZE + 16 + slot * 8;
        r.swar_shape = shape;
        r.swar_shape_hold = std::move(shape_hold);

        r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
        r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
        r.push({IcOp::GuardSwarShape, 0u, static_cast<uint16_t>(shape->shape_id),
                abi::MANAGED_DICT_OFF, reinterpret_cast<uint64_t>(shape)});
        r.push({IcOp::StoreSwarSlot, 1u, static_cast<uint16_t>(slot), r.byte_off,
                reinterpret_cast<uint64_t>(shape)});
        return r;
    }

    // 2. Fixed __slots__ or CPython InlineValues store
    const v16::core::CorePicAttrLayout lay = v16::core::resolve_pic_attr_layout(tp, attr_name);
    if (!lay.found || !lay.can_store) return r;

    r.kind = IcKind::SetAttr;
    r.storage = lay.is_slot ? IcAttrStorage::FixedSlot : IcAttrStorage::InlineValues;
    r.can_store = 1u;
    r.guarded_tp = tp;
    r.guarded_ver = ver;
    r.byte_off = lay.offset;
    r.slot_idx = lay.slot_idx;
    r.valid_off = lay.is_slot ? 0 : static_cast<int32_t>(tp->tp_basicsize + abi::PYDICTV_VALID_OFF);

    r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
    r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
    if (lay.is_slot) {
        r.push({IcOp::StoreFixedSlot, 1u, 0u, lay.offset, 0ULL});
    } else {
        r.push({IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0ULL});
        r.push({IcOp::GuardInlineValid, 0u, 0u, r.valid_off, 0ULL});
        r.push({IcOp::StoreInlineSlot, 1u, lay.slot_idx, lay.offset, 0ULL});
    }
    return r;
}

IcRecipe build_method_recipe(
    PyTypeObject* tp, PyObject* meth_name, PyFunctionObject* known_fn) noexcept {
    IcRecipe r{};
    if (!tp || !meth_name || !PyUnicode_Check(meth_name)) return r;
    uint32_t ver = 0u;
    if (!assign_type_version(tp, ver)) return r;

    auto swar_shape_hold = swar::lookup_shape_shared(tp);
    if (swar_shape_hold && swar_shape_hold->demoted.load(std::memory_order_acquire)) {
        swar_shape_hold.reset();
    }
    const swar::SwarShapeDescriptor* swar_shape = swar_shape_hold.get();
    if (swar_shape) {
        if (!swar::has_swar_getattro(tp)) return r;
    } else if (tp->tp_getattro != &PyObject_GenericGetAttr) {
        return r;
    }

    PyFunctionObject* fn = known_fn;
    PyObject* owned_descr = nullptr;
    if (!fn) {
        owned_descr = v16::core::lookup_type_attr_ref(tp, meth_name);
        if (!owned_descr || !PyFunction_Check(owned_descr)) {
            Py_XDECREF(owned_descr);
            return r;
        }
        fn = reinterpret_cast<PyFunctionObject*>(owned_descr);
    }

    r.kind = IcKind::CallMethod;
    r.guarded_tp = tp;
    r.guarded_ver = ver;
    r.method_fn = fn;

    r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
    r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});

    // 3-Way LOAD_METHOD + negative `dk_version`/`dk_nentries` & SWAR slot-absence specialization:
    if (swar_shape) {
        r.shadow_mode = IcMethodShadowMode::SwarNegCache;
        r.swar_shape = swar_shape;
        r.swar_shape_hold = std::move(swar_shape_hold);
        r.swar_shape_id = swar_shape->shape_id;
        r.shadow_match_idx = swar_shape->find_slot(meth_name);
        r.push({IcOp::GuardSwarShape, 0u, static_cast<uint16_t>(swar_shape->shape_id),
                abi::MANAGED_DICT_OFF, reinterpret_cast<uint64_t>(swar_shape)});
        r.push({IcOp::GuardInlineAbsent, static_cast<uint8_t>(IcMethodShadowMode::SwarNegCache),
                static_cast<uint16_t>(r.shadow_match_idx >= 0 ? r.shadow_match_idx : 0xFFFFu),
                r.shadow_match_idx, reinterpret_cast<uint64_t>(swar_shape)});
    } else if (!(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
        // Case 1: Slotted class with no instance dict — zero shadowing possible!
        r.shadow_mode = IcMethodShadowMode::NoInstanceDict;
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0,
                reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr)});
    } else {
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0,
                reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr)});
#if !defined(Py_GIL_DISABLED)
        const auto sg = v16::core::inspect_inline_shadow_guard(tp, meth_name);
        if (sg.ok) {
            // Case 2: GIL inline-values + negative `dk_version` / `dk_nentries` cache!
            r.shadow_mode = IcMethodShadowMode::InlineNegCache;
            r.valid_off = static_cast<int32_t>(tp->tp_basicsize + abi::PYDICTV_VALID_OFF);
            r.shadow_dk_ptr = sg.dk_ptr;
            r.shadow_match_idx = sg.match_idx;
            r.shadow_val_off =
                (sg.match_idx >= 0)
                    ? static_cast<int32_t>(
                          tp->tp_basicsize + abi::PYDICTV_VALUES_OFF +
                          static_cast<Py_ssize_t>(sg.match_idx) * static_cast<Py_ssize_t>(sizeof(PyObject*)))
                    : 0;
            r.shadow_nentries_off = sg.dk_nentries_off;
            r.shadow_dk_ver_off = sg.dk_version_off;
            r.shadow_dk_ver = sg.dk_version;
            r.shadow_nentries = sg.nentries;
            r.push({IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0ULL});
            r.push({IcOp::GuardInlineKeyEq, 0u, 0u, r.shadow_dk_ver_off,
                    reinterpret_cast<uint64_t>(sg.dk_ptr)});
            r.push({IcOp::GuardInlineAbsent,
                    static_cast<uint8_t>(IcMethodShadowMode::InlineNegCache),
                    static_cast<uint16_t>(sg.match_idx >= 0 ? sg.match_idx : 0xFFFFu),
                    r.shadow_val_off, static_cast<uint64_t>(sg.nentries)});
        } else {
            r.shadow_mode = IcMethodShadowMode::SlowCheck;
            r.push({IcOp::GuardInlineAbsent, static_cast<uint8_t>(IcMethodShadowMode::SlowCheck),
                    0u, 0, reinterpret_cast<uint64_t>(meth_name)});
        }
#else
        r.shadow_mode = IcMethodShadowMode::SlowCheck;
        r.push({IcOp::GuardInlineAbsent, static_cast<uint8_t>(IcMethodShadowMode::SlowCheck),
                0u, 0, reinterpret_cast<uint64_t>(meth_name)});
#endif
    }

    r.push({IcOp::LoadDescrMethod, 0u, 0u, 0, reinterpret_cast<uint64_t>(fn)});
    r.push({IcOp::CallVectorcall, 0u, 0u, 0, reinterpret_cast<uint64_t>(fn)});
    Py_XDECREF(owned_descr);
    return r;
}

void clear_attr_pic_entry(AttrPicSite& site, int entry_idx, uint32_t neg_ver) noexcept {
    if (entry_idx < 0 || entry_idx >= 4) return;
    auto& e = site.entries[entry_idx];
    if (entry_idx == 0 && (site.fast_i16_tp == e.tp || site.fast_i16_tp != nullptr)) {
        reset_fast_i16(site);
    }
    if (e.recipe) {
        destroy_recipe(e.recipe);
        e.recipe = nullptr;
    }
    e.tp_ver = neg_ver;
    e.byte_off = 0;
    e.valid_off = 0;
    e.slot_idx = 0u;
    e.kind = 0u;
    e.can_store = 0u;
    e.swar_shape = nullptr;
}

void clear_meth_pic_entry(MethPicSite& site, int entry_idx, uint32_t neg_ver) noexcept {
    if (entry_idx < 0 || entry_idx >= static_cast<int>(METH_PIC_WAY)) return;
    auto& e = site.entries[entry_idx];
    if (e.recipe) {
        destroy_recipe(e.recipe);
        e.recipe = nullptr;
    }
    e.tp_ver = neg_ver;
    e.fn = nullptr;
    e.expected_nargs = -1;
    e.native_entry = nullptr;
    e.orig_vectorcall = nullptr;
    e.unit_ptr = nullptr;
    e.shadow_mode = 0u;
    e.valid_off = 0;
    e.shadow_dk_ptr = nullptr;
    e.shadow_nentries = -1;
    e.shadow_dk_ver = 0u;
    e.shadow_match_idx = -1;
    e.shadow_val_off = 0;
    e.shadow_nentries_off = 0;
    e.shadow_dk_ver_off = 0;
    e.swar_shape = nullptr;
}

bool populate_attr_pic_entry(
    AttrPicSite& site, int entry_idx, PyTypeObject* tp, bool for_store) noexcept {
    if (entry_idx < 0 || entry_idx >= 4 || !tp || !site.attr_name) return false;
    IcRecipe r = for_store ? build_setattr_recipe(tp, site.attr_name)
                           : build_getattr_recipe(tp, site.attr_name);
    if (!r.valid()) {
        auto& e = site.entries[entry_idx];
        const uint32_t neg_ver = (e.tp == tp) ? tp->tp_version_tag : 0u;
        clear_attr_pic_entry(site, entry_idx, neg_ver);
        return false;
    }

    auto& e = site.entries[entry_idx];
    if (e.recipe) {
        *e.recipe = std::move(r);
    } else {
        e.recipe = new (std::nothrow) IcRecipe(std::move(r));
        if (!e.recipe) {
            clear_attr_pic_entry(site, entry_idx, 0u);
            return false;
        }
    }
    const IcRecipe& rec = *e.recipe;
    e.tp = tp;
    e.tp_ver = rec.guarded_ver;
    e.byte_off = rec.byte_off;
    e.valid_off = rec.valid_off;
    e.slot_idx = rec.slot_idx;
    e.kind = static_cast<uint8_t>(rec.storage);
    e.can_store = rec.can_store;
    e.swar_shape = static_cast<const void*>(rec.swar_shape);

    if (entry_idx == 0) {
        if (rec.storage == IcAttrStorage::InlineValues && tp->tp_basicsize == abi::PYOBJECT_SIZE) {
            site.fast_i16_tp = tp;
            site.fast_i16_ver = rec.guarded_ver;
            site.fast_i16_off = rec.byte_off;
        } else {
            reset_fast_i16(site);
        }
    }
    return true;
}

bool populate_meth_pic_entry(
    MethPicSite& site, int entry_idx, PyTypeObject* tp, PyFunctionObject* known_fn) noexcept {
    if (entry_idx < 0 || entry_idx >= static_cast<int>(METH_PIC_WAY) || !tp || !site.meth_name) {
        return false;
    }
    IcRecipe r = build_method_recipe(tp, site.meth_name, known_fn);
    if (!r.valid()) {
        auto& e = site.entries[entry_idx];
        const uint32_t neg_ver = (e.tp == tp) ? tp->tp_version_tag : 0u;
        clear_meth_pic_entry(site, entry_idx, neg_ver);
        return false;
    }

    auto& e = site.entries[entry_idx];
    if (e.recipe) {
        *e.recipe = std::move(r);
    } else {
        e.recipe = new (std::nothrow) IcRecipe(std::move(r));
        if (!e.recipe) {
            clear_meth_pic_entry(site, entry_idx, 0u);
            return false;
        }
    }
    const IcRecipe& rec = *e.recipe;
    site.tps[entry_idx] = tp;
    e.tp = tp;
    e.tp_ver = rec.guarded_ver;
    e.fn = rec.method_fn;
    e.expected_nargs = -1;
    e.native_entry = nullptr;
    e.orig_vectorcall = nullptr;
    e.unit_ptr = nullptr;
    e.shadow_mode = static_cast<uint8_t>(rec.shadow_mode);
    e.valid_off = rec.valid_off;
    e.shadow_dk_ptr = rec.shadow_dk_ptr;
    e.shadow_nentries = rec.shadow_nentries;
    e.shadow_dk_ver = rec.shadow_dk_ver;
    e.shadow_match_idx = rec.shadow_match_idx;
    e.shadow_val_off = rec.shadow_val_off;
    e.shadow_nentries_off = rec.shadow_nentries_off;
    e.shadow_dk_ver_off = rec.shadow_dk_ver_off;
    e.swar_shape = static_cast<const void*>(rec.swar_shape);
    return true;
}

PyObject* exec_getattr_recipe(
    const IcRecipe& recipe, PyObject* obj, PyObject** fallback_slot, bool& out_hit) noexcept {
    out_hit = false;
    if (!obj || !recipe.valid() || recipe.kind != IcKind::GetAttr) return nullptr;
    PyTypeObject* tp = Py_TYPE(obj);
    const char* base = reinterpret_cast<const char*>(obj);

    for (const IcInst& ins : recipe.ic_recipe_ops()) {
        switch (ins.op) {
            case IcOp::Nop: break;
            case IcOp::GuardType:
                if (reinterpret_cast<uint64_t>(tp) != ins.operand) return nullptr;
                break;
            case IcOp::GuardTypeVer:
                if (tp->tp_version_tag == 0u ||
                    static_cast<uint64_t>(tp->tp_version_tag) != ins.operand) {
                    return nullptr;
                }
                break;
            case IcOp::GuardGenericGetAttr:
                if (tp->tp_getattro != &PyObject_GenericGetAttr) return nullptr;
                break;
            case IcOp::GuardNoManagedDict:
                if (v16::core::get_managed_dict(obj) != nullptr) return nullptr;
                break;
            case IcOp::GuardInlineValid:
#if !defined(Py_GIL_DISABLED)
                if (*reinterpret_cast<const uint8_t*>(base + ins.offset) == 0u) return nullptr;
                break;
#else
                return nullptr;
#endif
            case IcOp::GuardSwarShape: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                if (!swar::has_swar_getattro(tp) || !swar::is_swar_instance(obj, shape)) {
                    return nullptr;
                }
                break;
            }
            case IcOp::LoadFixedSlot: {
                PyObject* v = *reinterpret_cast<PyObject* const*>(base + ins.offset);
                if (!v) return nullptr;
                out_hit = true;
                return fallback_slot ? v : Py_NewRef(v);
            }
            case IcOp::LoadInlineSlot: {
#if !defined(Py_GIL_DISABLED)
                PyObject* v = *reinterpret_cast<PyObject* const*>(base + ins.offset);
                if (!v) return nullptr;
                out_hit = true;
                return fallback_slot ? v : Py_NewRef(v);
#else
                return nullptr;
#endif
            }
            case IcOp::LoadSwarSlot: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                bool miss = false;
                PyObject* v = swar::read_slot_for_pic(obj, shape, ins.slot_idx, fallback_slot, miss);
                if (miss) return nullptr;
                out_hit = true;
                return v;
            }
            default: return nullptr;
        }
    }
    return nullptr;
}

int exec_setattr_recipe(const IcRecipe& recipe, PyObject* obj, PyObject* val) noexcept {
    if (!obj || !val || !recipe.valid() || recipe.kind != IcKind::SetAttr || recipe.can_store == 0u) {
        return -1;
    }
    PyTypeObject* tp = Py_TYPE(obj);
    char* base = reinterpret_cast<char*>(obj);

    for (const IcInst& ins : recipe.ic_recipe_ops()) {
        switch (ins.op) {
            case IcOp::Nop: break;
            case IcOp::GuardType:
                if (reinterpret_cast<uint64_t>(tp) != ins.operand) return -1;
                break;
            case IcOp::GuardTypeVer:
                if (tp->tp_version_tag == 0u ||
                    static_cast<uint64_t>(tp->tp_version_tag) != ins.operand) {
                    return -1;
                }
                break;
            case IcOp::GuardNoManagedDict:
                if (v16::core::get_managed_dict(obj) != nullptr) return -1;
                break;
            case IcOp::GuardInlineValid:
#if !defined(Py_GIL_DISABLED)
                if (*reinterpret_cast<const uint8_t*>(base + ins.offset) == 0u) return -1;
                break;
#else
                return -1;
#endif
            case IcOp::GuardSwarShape: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                if (!swar::has_swar_setattro(tp) || !swar::is_swar_instance(obj, shape)) return -1;
                break;
            }
            case IcOp::StoreFixedSlot: {
                auto* sp = reinterpret_cast<PyObject**>(base + ins.offset);
                PyObject* old = *sp;
                Py_INCREF(val);
                *sp = val;
                Py_XDECREF(old);
                return 1;
            }
            case IcOp::StoreInlineSlot: {
#if !defined(Py_GIL_DISABLED)
                return v16::core::store_inline_value_obj(obj, tp, ins.offset, ins.slot_idx, val)
                           ? 1
                           : -1;
#else
                return -1;
#endif
            }
            case IcOp::StoreSwarSlot: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                return swar::write_slot_obj(obj, shape, ins.slot_idx, val);
            }
            default: return -1;
        }
    }
    return -1;
}

int exec_setattr_f64_recipe(const IcRecipe& recipe, PyObject* obj, double val) noexcept {
    if (!obj || !recipe.valid() || recipe.kind != IcKind::SetAttr || recipe.can_store == 0u) {
        return -1;
    }
    PyTypeObject* tp = Py_TYPE(obj);
    char* base = reinterpret_cast<char*>(obj);

    for (const IcInst& ins : recipe.ic_recipe_ops()) {
        switch (ins.op) {
            case IcOp::Nop: break;
            case IcOp::GuardType:
                if (reinterpret_cast<uint64_t>(tp) != ins.operand) return -1;
                break;
            case IcOp::GuardTypeVer:
                if (tp->tp_version_tag == 0u ||
                    static_cast<uint64_t>(tp->tp_version_tag) != ins.operand) {
                    return -1;
                }
                break;
            case IcOp::GuardNoManagedDict:
                if (v16::core::get_managed_dict(obj) != nullptr) return -1;
                break;
            case IcOp::GuardInlineValid:
#if !defined(Py_GIL_DISABLED)
                if (*reinterpret_cast<const uint8_t*>(base + ins.offset) == 0u) return -1;
                break;
#else
                return -1;
#endif
            case IcOp::GuardSwarShape: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                if (!swar::has_swar_setattro(tp) || !swar::is_swar_instance(obj, shape)) return -1;
                break;
            }
            case IcOp::StoreFixedSlot: {
                auto* sp = reinterpret_cast<PyObject**>(base + ins.offset);
                PyObject* old = *sp;
#if !defined(Py_GIL_DISABLED)
                if (old && PyFloat_CheckExact(old) && Py_REFCNT(old) == 1) {
                    reinterpret_cast<PyFloatObject*>(old)->ob_fval = val;
                    return 1;
                }
#endif
                PyObject* nf = PyFloat_FromDouble(val);
                if (!nf) return 0;
                *sp = nf;
                Py_XDECREF(old);
                return 1;
            }
            case IcOp::StoreInlineSlot: {
#if !defined(Py_GIL_DISABLED)
                return static_cast<int>(
                    v16::core::store_inline_value_f64(obj, tp, ins.offset, ins.slot_idx, val));
#else
                return -1;
#endif
            }
            case IcOp::StoreSwarSlot: {
                const auto* shape = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
                return swar::write_slot_f64(obj, shape, ins.slot_idx, val);
            }
            default: return -1;
        }
    }
    return -1;
}

int exec_setattr_i64_recipe(const IcRecipe& recipe, PyObject* obj, int64_t val) noexcept {
    if (!obj || !recipe.valid() || recipe.kind != IcKind::SetAttr || recipe.can_store == 0u) {
        return -1;
    }
    if (recipe.storage == IcAttrStorage::SwarSlot) {
        PyTypeObject* tp = Py_TYPE(obj);
        if (tp != recipe.guarded_tp || tp->tp_version_tag != recipe.guarded_ver ||
            !recipe.swar_shape || !swar::has_swar_setattro(tp)) {
            return -1;
        }
        return swar::write_slot_i64(obj, recipe.swar_shape, recipe.slot_idx, val);
    }
    PyObject* ni = PyLong_FromLongLong(static_cast<long long>(val));
    if (!ni) return 0;
    const int rc = exec_setattr_recipe(recipe, obj, ni);
    Py_DECREF(ni);
    return rc;
}

bool eval_method_guards(const IcRecipe& recipe, PyObject* self, PyObject* meth_name) noexcept {
    if (!self || !recipe.valid() || recipe.kind != IcKind::CallMethod) return false;
    PyTypeObject* tp = Py_TYPE(self);
    if (tp != recipe.guarded_tp || tp->tp_version_tag == 0u ||
        tp->tp_version_tag != recipe.guarded_ver) {
        return false;
    }
    if (recipe.shadow_mode == IcMethodShadowMode::NoInstanceDict) {
        return tp->tp_getattro == &PyObject_GenericGetAttr;
    }
    if (recipe.shadow_mode == IcMethodShadowMode::SwarNegCache) {
        return swar::has_swar_getattro(tp) &&
               swar::instance_slot_unshadowed(self, recipe.swar_shape, recipe.shadow_match_idx);
    }
#if !defined(Py_GIL_DISABLED)
    if (recipe.shadow_mode == IcMethodShadowMode::InlineNegCache) {
        if (tp->tp_getattro != &PyObject_GenericGetAttr) return false;
        const auto* sb = reinterpret_cast<const char*>(self);
        if (*reinterpret_cast<const void* const*>(sb + abi::MANAGED_DICT_OFF) != nullptr) {
            return false;
        }
        const int32_t dv_base_off = recipe.valid_off - abi::PYDICTV_VALID_OFF;
        const uint8_t dv_valid = *reinterpret_cast<const uint8_t*>(sb + recipe.valid_off);
        if (dv_valid == 0u) return v16::core::instance_has_no_shadowing_attr(self, tp, meth_name);
        const uint8_t dv_size =
            *reinterpret_cast<const uint8_t*>(sb + dv_base_off + abi::PYDICTV_SIZE_OFF);
        if (dv_size == 0u) return true; // Zero instance attrs set -> zero shadowing!
        const auto* tb = reinterpret_cast<const char*>(tp);
        if (*reinterpret_cast<const void* const*>(tb + abi::PYHEAPTYPE_CACHED_KEYS_OFF) ==
            recipe.shadow_dk_ptr) {
            if (recipe.shadow_match_idx >= 0) {
                return *reinterpret_cast<const void* const*>(sb + recipe.shadow_val_off) == nullptr;
            }
            const auto* dk_base = static_cast<const char*>(recipe.shadow_dk_ptr);
            if (recipe.shadow_dk_ver != 0u &&
                *reinterpret_cast<const uint32_t*>(dk_base + recipe.shadow_dk_ver_off) ==
                    recipe.shadow_dk_ver) {
                return true;
            }
            if (*reinterpret_cast<const int64_t*>(dk_base + recipe.shadow_nentries_off) ==
                recipe.shadow_nentries) {
                return true;
            }
        }
    }
#endif
    return v16::core::instance_has_no_shadowing_attr(self, tp, meth_name);
}

void destroy_recipe(IcRecipe* recipe) noexcept { delete recipe; }

} // namespace v16::ic
