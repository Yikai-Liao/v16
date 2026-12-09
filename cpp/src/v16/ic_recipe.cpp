// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "ic_recipe.hpp"

#include "cpython_core_island.hpp"
#include "v16/abi_layout.hpp"

namespace v16 {

AttrPicSite::~AttrPicSite() noexcept {
    for (auto& e : entries) delete e.recipe;
}

MethPicSite::~MethPicSite() noexcept {
    for (auto& e : entries) delete e.recipe;
}

} // namespace v16

namespace v16::ic {

namespace {

inline bool assign_type_version(PyTypeObject* tp, uint32_t& out_ver) noexcept {
    out_ver = (tp && (tp->tp_version_tag != 0u || PyUnstable_Type_AssignVersionTag(tp) != 0))
        ? tp->tp_version_tag : 0u;
    return out_ver != 0u;
}

inline bool store_entry_recipe(IcRecipe*& dst, IcRecipe&& r) noexcept {
    if (dst) { *dst = std::move(r); return true; }
    dst = new (std::nothrow) IcRecipe(std::move(r));
    return dst != nullptr;
}

} // namespace

const char* ic_op_name(IcOp op) noexcept {
    static constexpr std::array<const char*, 17> NAMES = {
        "Nop", "GuardType", "GuardTypeVer", "GuardGenericGetAttr", "GuardNoManagedDict",
        "GuardInlineValid", "GuardInlineAbsent", "GuardInlineKeyEq", "GuardSwarShape",
        "LoadFixedSlot", "StoreFixedSlot", "LoadInlineSlot", "StoreInlineSlot",
        "LoadSwarSlot", "StoreSwarSlot", "LoadDescrMethod", "CallVectorcall"};
    const auto i = static_cast<size_t>(op);
    return (i < NAMES.size()) ? NAMES[i] : "Unknown";
}

static IcRecipe build_attr_recipe(
    PyTypeObject* tp, PyObject* attr_name, bool for_store,
    const core::CoreIcAttrHint* hint = nullptr) noexcept {
    IcRecipe r{};
    if (!attr_name || !PyUnicode_Check(attr_name)) return r;
    uint32_t ver = 0u;
    if (tp && !assign_type_version(tp, ver)) return r;
    const IcKind kind = for_store ? IcKind::SetAttr : IcKind::GetAttr;
    const uint8_t st_flag = for_store ? 1u : 0u;

    // 1. 48 B SWAR_UNIFIED_RC fast path (takes priority over InlineValues since dv_valid == 0!)
    if (auto shape_hold = tp ? swar::lookup_shape_shared(tp) : nullptr;
        shape_hold && !shape_hold->demoted.load(std::memory_order_acquire)) {
        if (!(for_store ? swar::has_swar_setattro(tp) : swar::has_swar_getattro(tp))) return r;
        const swar::SwarShapeDescriptor* shape = shape_hold.get();
        const int32_t slot = shape->find_slot(attr_name);
        if (slot < 0) return r;
        // Do not bypass data descriptors or class attrs shadowing the slot.
        if (PyObject* descr = v16::core::lookup_type_attr_ref(tp, attr_name)) {
            Py_DECREF(descr);
            return r;
        }
        r = {.kind = kind, .storage = IcAttrStorage::SwarSlot, .can_store = 1u,
             .guarded_tp = tp, .guarded_ver = ver,
             .byte_off = abi::PYOBJECT_SIZE + 16 + slot * 8,
             .slot_idx = static_cast<uint16_t>(slot),
             .swar_shape = shape, .swar_shape_hold = std::move(shape_hold)};
        r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
        r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
        r.push({IcOp::GuardSwarShape, 0u, static_cast<uint16_t>(shape->shape_id),
                abi::MANAGED_DICT_OFF, reinterpret_cast<uint64_t>(shape)});
        r.push({for_store ? IcOp::StoreSwarSlot : IcOp::LoadSwarSlot, st_flag, r.slot_idx,
                r.byte_off, reinterpret_cast<uint64_t>(shape)});
        return r;
    }

    // 2. Fixed __slots__ or CPython InlineValues (single authority via cpython_core_island)
    v16::core::CorePicAttrLayout lay{};
    if (tp) {
        lay = v16::core::resolve_pic_attr_layout(tp, attr_name);
        if (!lay.found || (for_store && !lay.can_store)) return r;
    } else if (hint && hint->valid && hint->tp_ver != 0u) {
        ver = hint->tp_ver;
        lay = {true, hint->is_slot, true, 0u, hint->byte_offset};
    } else return r;

    r = {.kind = kind,
         .storage = lay.is_slot ? IcAttrStorage::FixedSlot : IcAttrStorage::InlineValues,
         .can_store = static_cast<uint8_t>(lay.can_store ? 1u : 0u),
         .guarded_tp = tp, .guarded_ver = ver, .byte_off = lay.offset,
         .valid_off = lay.is_slot
             ? 0 : static_cast<int32_t>((tp ? tp->tp_basicsize : 0) + abi::PYDICTV_VALID_OFF),
         .slot_idx = lay.slot_idx};
    if (tp) r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
    r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
    if (!for_store)
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0,
                reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr)});
    if (lay.is_slot) {
        r.push({for_store ? IcOp::StoreFixedSlot : IcOp::LoadFixedSlot, st_flag, 0u, lay.offset,
                0ULL});
    } else {
        r.push({IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0ULL});
        r.push({IcOp::GuardInlineValid, static_cast<uint8_t>(tp ? 0u : 1u), 0u, r.valid_off, 0ULL});
        r.push({for_store ? IcOp::StoreInlineSlot : IcOp::LoadInlineSlot, st_flag, lay.slot_idx,
                lay.offset, 0ULL});
    }
    return r;
}

IcRecipe build_getattr_recipe(
    PyTypeObject* tp, PyObject* attr_name, const core::CoreIcAttrHint* hint) noexcept {
    return build_attr_recipe(tp, attr_name, false, hint);
}

IcRecipe build_setattr_recipe(
    PyTypeObject* tp, PyObject* attr_name, const core::CoreIcAttrHint* hint) noexcept {
    return build_attr_recipe(tp, attr_name, true, hint);
}

IcRecipe build_method_recipe(
    PyTypeObject* tp, PyObject* meth_name, PyFunctionObject* known_fn,
    uint32_t hint_ver) noexcept {
    IcRecipe r{};
    if (!meth_name || !PyUnicode_Check(meth_name)) return r;
    uint32_t ver = hint_ver;
    if (tp ? !assign_type_version(tp, ver) : (!known_fn || ver == 0u)) return r;

    auto swar_shape_hold = tp ? swar::lookup_shape_shared(tp) : nullptr;
    if (swar_shape_hold && swar_shape_hold->demoted.load(std::memory_order_acquire))
        swar_shape_hold.reset();
    const swar::SwarShapeDescriptor* swar_shape = swar_shape_hold.get();
    if (tp && (swar_shape ? !swar::has_swar_getattro(tp)
                          : (tp->tp_getattro != &PyObject_GenericGetAttr)))
        return r;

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

    if (swar_shape) {
        r = {.kind = IcKind::CallMethod, .shadow_mode = IcMethodShadowMode::SwarNegCache,
             .guarded_tp = tp, .guarded_ver = ver,
             .shadow_match_idx = swar_shape->find_slot(meth_name),
             .swar_shape = swar_shape, .swar_shape_hold = std::move(swar_shape_hold),
             .method_fn = fn};
        r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
        r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
        r.push({IcOp::GuardSwarShape, 0u, static_cast<uint16_t>(swar_shape->shape_id),
                abi::MANAGED_DICT_OFF, reinterpret_cast<uint64_t>(swar_shape)});
        r.push({IcOp::GuardInlineAbsent, static_cast<uint8_t>(IcMethodShadowMode::SwarNegCache),
                static_cast<uint16_t>(r.shadow_match_idx >= 0 ? r.shadow_match_idx : 0xFFFFu),
                r.shadow_match_idx, reinterpret_cast<uint64_t>(swar_shape)});
    } else {
        const bool no_dict = tp && !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) &&
                             tp->tp_dictoffset == 0;
        r = {.kind = IcKind::CallMethod,
             .shadow_mode = no_dict ? IcMethodShadowMode::NoInstanceDict
                                    : IcMethodShadowMode::SlowCheck,
             .guarded_tp = tp, .guarded_ver = ver, .method_fn = fn};
#if !defined(Py_GIL_DISABLED)
        if (tp && !no_dict) {
            if (const auto sg = v16::core::inspect_inline_shadow_guard(tp, meth_name); sg.ok) {
                r = {.kind = IcKind::CallMethod,
                     .shadow_mode = IcMethodShadowMode::InlineNegCache,
                     .guarded_tp = tp, .guarded_ver = ver,
                     .valid_off = static_cast<int32_t>(tp->tp_basicsize + abi::PYDICTV_VALID_OFF),
                     .shadow_dk_ptr = sg.dk_ptr, .shadow_nentries = sg.nentries,
                     .shadow_dk_ver = sg.dk_version, .shadow_match_idx = sg.match_idx,
                     .shadow_val_off = (sg.match_idx >= 0)
                         ? static_cast<int32_t>(tp->tp_basicsize + abi::PYDICTV_VALUES_OFF +
                                                sg.match_idx * 8)
                         : 0,
                     .shadow_nentries_off = sg.dk_nentries_off,
                     .shadow_dk_ver_off = sg.dk_version_off, .method_fn = fn};
            }
        }
#endif
        if (tp) r.push({IcOp::GuardType, 0u, 0u, 0, reinterpret_cast<uint64_t>(tp)});
        r.push({IcOp::GuardTypeVer, 0u, 0u, 0, static_cast<uint64_t>(ver)});
        r.push({IcOp::GuardGenericGetAttr, 0u, 0u, 0,
                reinterpret_cast<uint64_t>(&PyObject_GenericGetAttr)});
#if !defined(Py_GIL_DISABLED)
        if (r.shadow_mode == IcMethodShadowMode::InlineNegCache) {
            r.push({IcOp::GuardNoManagedDict, 0u, 0u, abi::MANAGED_DICT_OFF, 0ULL});
            r.push({IcOp::GuardInlineKeyEq, 0u, 0u, r.shadow_dk_ver_off,
                    reinterpret_cast<uint64_t>(r.shadow_dk_ptr)});
            r.push({IcOp::GuardInlineAbsent,
                    static_cast<uint8_t>(IcMethodShadowMode::InlineNegCache),
                    static_cast<uint16_t>(r.shadow_match_idx >= 0 ? r.shadow_match_idx : 0xFFFFu),
                    r.shadow_val_off, static_cast<uint64_t>(r.shadow_nentries)});
        }
#endif
        if (r.shadow_mode == IcMethodShadowMode::SlowCheck)
            r.push({IcOp::GuardInlineAbsent, static_cast<uint8_t>(IcMethodShadowMode::SlowCheck),
                    0u, 0, reinterpret_cast<uint64_t>(meth_name)});
    }

    r.push({IcOp::LoadDescrMethod, 0u, 0u, 0, reinterpret_cast<uint64_t>(fn)});
    r.push({IcOp::CallVectorcall, 0u, 0u, 0, reinterpret_cast<uint64_t>(fn)});
    Py_XDECREF(owned_descr);
    return r;
}

bool populate_attr_pic_entry(
    AttrPicSite& site, int entry_idx, PyTypeObject* tp, bool for_store) noexcept {
    if (entry_idx < 0 || entry_idx >= 4 || !tp || !site.attr_name) return false;
    IcRecipe r = build_attr_recipe(tp, site.attr_name, for_store);
    auto& e = site.entries[entry_idx];
    if (!r.valid() || !store_entry_recipe(e.recipe, std::move(r))) {
        PyTypeObject* cur_tp = e.tp;
        delete e.recipe;
        e = {.tp = cur_tp, .tp_ver = (!r.valid() && cur_tp == tp) ? tp->tp_version_tag : 0u};
        return false;
    }
    const IcRecipe& rec = *e.recipe;
    e = {.tp = tp, .tp_ver = rec.guarded_ver, .byte_off = rec.byte_off,
         .valid_off = rec.valid_off, .slot_idx = rec.slot_idx,
         .kind = static_cast<uint8_t>(rec.storage), .can_store = rec.can_store,
         .swar_shape = rec.swar_shape, .recipe = e.recipe};
    return true;
}

bool populate_meth_pic_entry(
    MethPicSite& site, int entry_idx, PyTypeObject* tp, PyFunctionObject* known_fn) noexcept {
    if (entry_idx < 0 || entry_idx >= static_cast<int>(METH_PIC_WAY) || !tp || !site.meth_name)
        return false;
    IcRecipe r = build_method_recipe(tp, site.meth_name, known_fn);
    auto& e = site.entries[entry_idx];
    auto hold = std::move(e.unit_hold);
    if (!r.valid() || !store_entry_recipe(e.recipe, std::move(r))) {
        PyTypeObject* cur_tp = e.tp;
        delete e.recipe;
        e = {.tp = cur_tp, .tp_ver = (!r.valid() && cur_tp == tp) ? tp->tp_version_tag : 0u,
             .unit_hold = std::move(hold)};
        return false;
    }
    const IcRecipe& rec = *e.recipe;
    site.tps[entry_idx] = tp;
    e = {.tp = tp, .tp_ver = rec.guarded_ver, .fn = rec.method_fn,
         .unit_hold = std::move(hold), .shadow_dk_ptr = rec.shadow_dk_ptr,
         .shadow_nentries = rec.shadow_nentries, .shadow_dk_ver = rec.shadow_dk_ver,
         .shadow_match_idx = rec.shadow_match_idx, .shadow_val_off = rec.shadow_val_off,
         .shadow_nentries_off = rec.shadow_nentries_off,
         .shadow_dk_ver_off = rec.shadow_dk_ver_off, .valid_off = rec.valid_off,
         .shadow_mode = static_cast<uint8_t>(rec.shadow_mode),
         .swar_shape = rec.swar_shape, .recipe = e.recipe};
    return true;
}

template <typename T>
inline T load_at(const void* b, Py_ssize_t off) noexcept {
    return *reinterpret_cast<const T*>(static_cast<const char*>(b) + off);
}

static bool pass_recipe_guard(const IcRecipe& rec, const IcInst& ins, PyObject* obj,
                              PyTypeObject* tp, bool for_store) noexcept {
    switch (ins.op) {
        case IcOp::Nop: return true;
        case IcOp::GuardType: return reinterpret_cast<uint64_t>(tp) == ins.operand;
        case IcOp::GuardTypeVer:
            return tp->tp_version_tag != 0u && tp->tp_version_tag == ins.operand;
        case IcOp::GuardGenericGetAttr: return tp->tp_getattro == &PyObject_GenericGetAttr;
        case IcOp::GuardNoManagedDict: return v16::core::get_managed_dict(obj) == nullptr;
#if !defined(Py_GIL_DISABLED)
        case IcOp::GuardInlineValid:
            return load_at<uint8_t>(obj, ins.flags ? tp->tp_basicsize + ins.offset : ins.offset) !=
                   0u;
        case IcOp::GuardInlineKeyEq: {
            if (load_at<uint8_t>(obj, rec.valid_off) == 0u) return false;
            const void* dk = load_at<const void*>(tp, abi::PYHEAPTYPE_CACHED_KEYS_OFF);
            return dk == reinterpret_cast<const void*>(ins.operand) &&
                   (rec.shadow_dk_ver == 0u ||
                    load_at<uint32_t>(dk, ins.offset) == rec.shadow_dk_ver);
        }
#endif
        case IcOp::GuardSwarShape: {
            const auto* sh = reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand);
            return (for_store ? swar::has_swar_setattro(tp) : swar::has_swar_getattro(tp)) &&
                   swar::is_swar_instance(obj, sh);
        }
        case IcOp::GuardInlineAbsent: {
            const auto mode = static_cast<IcMethodShadowMode>(ins.flags);
            if (mode == IcMethodShadowMode::SwarNegCache)
                return swar::instance_slot_unshadowed(
                    obj, reinterpret_cast<const swar::SwarShapeDescriptor*>(ins.operand),
                    ins.offset);
#if !defined(Py_GIL_DISABLED)
            if (mode == IcMethodShadowMode::InlineNegCache) {
                if (ins.slot_idx != 0xFFFFu)
                    return load_at<const void*>(obj, ins.offset) == nullptr;
                return load_at<int64_t>(rec.shadow_dk_ptr, rec.shadow_nentries_off) ==
                       static_cast<int64_t>(ins.operand);
            }
#endif
            return v16::core::instance_has_no_shadowing_attr(
                obj, tp, reinterpret_cast<PyObject*>(ins.operand));
        }
        default: return false;
    }
}

static const IcInst* run_recipe_prefix(const IcRecipe& rec, PyObject* obj, IcKind kind,
                                       bool for_store) noexcept {
    if (!obj || !rec.valid() || rec.kind != kind) return nullptr;
    PyTypeObject* tp = Py_TYPE(obj);
    for (const IcInst& ins : rec.ic_recipe_ops()) {
        if (ins.op >= IcOp::LoadFixedSlot) return &ins;
        if (!pass_recipe_guard(rec, ins, obj, tp, for_store)) return nullptr;
    }
    return nullptr;
}

PyObject* exec_getattr_recipe(
    const IcRecipe& recipe, PyObject* obj, PyObject** fallback_slot, bool& out_hit) noexcept {
    out_hit = false;
    const IcInst* ins = run_recipe_prefix(recipe, obj, IcKind::GetAttr, false);
    if (!ins) return nullptr;
    if (ins->op == IcOp::LoadSwarSlot) {
        bool miss = false;
        PyObject* v = swar::read_slot_for_pic(
            obj, reinterpret_cast<const swar::SwarShapeDescriptor*>(ins->operand), ins->slot_idx,
            fallback_slot, miss);
        out_hit = !miss;
        return miss ? nullptr : v;
    }
    if (ins->op == IcOp::LoadFixedSlot ||
        (!abi::IS_FREE_THREADED && ins->op == IcOp::LoadInlineSlot)) {
        PyObject* v = load_at<PyObject*>(obj, ins->offset);
        out_hit = (v != nullptr);
        return v;
    }
    return nullptr;
}

int exec_setattr_recipe(const IcRecipe& recipe, PyObject* obj, PyObject* val) noexcept {
    const IcInst* ins = (val && recipe.can_store != 0u)
        ? run_recipe_prefix(recipe, obj, IcKind::SetAttr, true)
        : nullptr;
    if (!ins) return -1;
    if (ins->op == IcOp::StoreFixedSlot) {
        auto* sp = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + ins->offset);
        PyObject* old = *sp;
        Py_INCREF(val);
        *sp = val;
        Py_XDECREF(old);
        return 1;
    }
#if !defined(Py_GIL_DISABLED)
    if (ins->op == IcOp::StoreInlineSlot)
        return v16::core::store_inline_value_obj(obj, Py_TYPE(obj), ins->offset, ins->slot_idx, val)
            ? 1
            : -1;
#endif
    if (ins->op == IcOp::StoreSwarSlot)
        return swar::write_slot_obj(
            obj, reinterpret_cast<const swar::SwarShapeDescriptor*>(ins->operand), ins->slot_idx,
            val);
    return -1;
}

bool eval_method_guards(const IcRecipe& recipe, PyObject* self, PyObject*) noexcept {
    return run_recipe_prefix(recipe, self, IcKind::CallMethod, false) != nullptr;
}

} // namespace v16::ic
