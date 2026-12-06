// SPDX-License-Identifier: MIT
#pragma once

/**
 * Unified CacheIR-Lite `IcRecipe` — Single Source of Semantics for C++ PICs and `MidSsa`.
 *
 * Hides:
 *   - Compact 18-opcode linear `IcRecipe` IR (`GuardType`, `GuardTypeVer`, `GuardGenericGetAttr`,
 *     `GuardNoManagedDict`, `GuardInlineValid`, `GuardInlineAbsent`, `GuardInlineKeyEq`,
 *     `GuardSwarShape`, `GuardFuncVer`, `LoadFixedSlot`, `StoreFixedSlot`, `LoadInlineSlot`,
 *     `StoreInlineSlot`, `LoadSwarSlot`, `StoreSwarSlot`, `LoadDescrMethod`, `CallVectorcall`);
 *   - 3-way `LOAD_METHOD` specialization (slotted no-dict / GIL inline negative `dk_version`
 *     + `dk_nentries` cache / 48 B SWAR negative slot cache);
 *   - Unified builders (`build_getattr_recipe`, `build_setattr_recipe`, `build_method_recipe`),
 *     linear interpreter (`exec_*_recipe`), and fast PIC site seeding/population.
 *
 * Caller contract:
 *   - Runtime PICs (`v16_rt_pic_getattr`, `v16_rt_pic_setattr*`, `v16_rt_pic_vcmethod`) populate
 *     entries exclusively via `build_*_recipe` and execute inline fast paths consistent with the
 *     recipe before falling back to `exec_*_recipe` / CPython C-API.
 *   - `MidSsa` lowering reads `recipe.ic_recipe_ops()` (`std::span<const IcInst>`) to transpile
 *     the exact same guards and slot ops directly into `MidInst`s with zero semantic drift.
 *
 * Failure semantics:
 *   All recipe builders and evaluators are `noexcept`. Uncacheable shapes produce an empty recipe
 *   (`op_count == 0`, `kind == IcKind::Empty`) and callers fall back cleanly to stock CPython.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "swar_object.hpp"
#include "v16/flat_ssa.hpp"

namespace v16::ic {

inline constexpr uint32_t IC_RECIPE_MAX_OPS = 8u;

enum class IcOp : uint8_t {
    Nop = 0,
    GuardType,
    GuardTypeVer,
    GuardGenericGetAttr,
    GuardNoManagedDict,
    GuardInlineValid,
    GuardInlineAbsent,
    GuardInlineKeyEq,
    GuardSwarShape,
    GuardFuncVer,
    LoadFixedSlot,
    StoreFixedSlot,
    LoadInlineSlot,
    StoreInlineSlot,
    LoadSwarSlot,
    StoreSwarSlot,
    LoadDescrMethod,
    CallVectorcall,
};

enum class IcKind : uint8_t {
    Empty = 0,
    GetAttr = 1,
    SetAttr = 2,
    CallMethod = 3,
};

enum class IcAttrStorage : uint8_t {
    None = 0,
    InlineValues = 1,
    FixedSlot = 2,
    SwarSlot = 3,
};

enum class IcMethodShadowMode : uint8_t {
    SlowCheck = 0,      // Fallback to `instance_has_no_shadowing_attr`
    NoInstanceDict = 1, // 3-way LOAD_METHOD #1: slotted class with no instance dict
    InlineNegCache = 2, // 3-way LOAD_METHOD #2: GIL inline-values + negative dk_version/nentries cache
    SwarNegCache = 3,   // 3-way LOAD_METHOD #3: 48 B SWAR active gate + empty/absent slot check
};

struct alignas(8) IcInst {
    IcOp op = IcOp::Nop;
    uint8_t flags = 0;     // Mode/qualifier (e.g. IcMethodShadowMode, can_store)
    uint16_t slot_idx = 0; // Inline/SWAR slot index or SWAR shape_id
    int32_t offset = 0;    // Byte offset, valid_off, or match_idx
    uint64_t operand = 0;  // Guarded pointer/version/nentries
};
static_assert(sizeof(IcInst) == 16u, "IcInst must be exactly 16 bytes");

struct IcRecipe {
    IcKind kind = IcKind::Empty;
    IcAttrStorage storage = IcAttrStorage::None;
    IcMethodShadowMode shadow_mode = IcMethodShadowMode::SlowCheck;
    uint8_t op_count = 0;
    uint8_t can_store = 0;
    uint8_t pad_[3]{};

    PyTypeObject* guarded_tp = nullptr;
    uint32_t guarded_ver = 0;
    uint32_t swar_shape_id = 0;
    int32_t byte_off = 0;
    int32_t valid_off = 0;
    uint16_t slot_idx = 0;
    uint16_t pad2_ = 0;

    // 3-way LOAD_METHOD negative-cache metadata derived from the exact same recipe build:
    const void* shadow_dk_ptr = nullptr;
    int64_t shadow_nentries = -1;
    uint32_t shadow_dk_ver = 0;
    int32_t shadow_match_idx = -1;
    int32_t shadow_val_off = 0;
    int32_t shadow_nentries_off = 0;
    int32_t shadow_dk_ver_off = 0;
    const swar::SwarShapeDescriptor* swar_shape = nullptr;
    std::shared_ptr<const swar::SwarShapeDescriptor> swar_shape_hold;
    PyFunctionObject* method_fn = nullptr;

    std::array<IcInst, IC_RECIPE_MAX_OPS> ops{};

    [[nodiscard]] bool valid() const noexcept { return kind != IcKind::Empty && op_count > 0u; }

    /** Clean read-only linear view of `IcInst` ops for `MidSsa` transpilation and inspection. */
    [[nodiscard]] std::span<const IcInst> ic_recipe_ops() const noexcept {
        return std::span<const IcInst>(ops.data(), op_count);
    }

    bool push(const IcInst& inst) noexcept {
        if (op_count >= IC_RECIPE_MAX_OPS) return false;
        ops[op_count++] = inst;
        return true;
    }
};

/** Return symbolic name of an `IcOp` enumerator (for diagnostics / `MidSsa` debug dumps). */
[[nodiscard]] const char* ic_op_name(IcOp op) noexcept;

/** Build canonical linear `IcRecipe` for `LOAD_ATTR` on `(tp, attr_name)`. */
[[nodiscard]] IcRecipe build_getattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept;

/** Build canonical linear `IcRecipe` for `STORE_ATTR` on `(tp, attr_name)`. */
[[nodiscard]] IcRecipe build_setattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept;

/** Build canonical linear 3-way `LOAD_METHOD` `IcRecipe` for `(tp, meth_name)`. */
[[nodiscard]] IcRecipe build_method_recipe(
    PyTypeObject* tp, PyObject* meth_name, PyFunctionObject* known_fn = nullptr) noexcept;

/**
 * Populate an `AttrPicEntry` (and Slot-0 `fast_i16_*` cache if `entry_idx == 0`) from a
 * freshly built `IcRecipe` (SINGLE source of truth for runtime PICs and `MidSsa`!).
 */
[[nodiscard]] bool populate_attr_pic_entry(
    AttrPicSite& site, int entry_idx, PyTypeObject* tp, bool for_store) noexcept;

/** Populate a `MethPicEntry` from `build_method_recipe`. */
[[nodiscard]] bool populate_meth_pic_entry(
    MethPicSite& site, int entry_idx, PyTypeObject* tp,
    PyFunctionObject* known_fn = nullptr) noexcept;

/** Clear stale fields and owned recipe on an `AttrPicEntry` (optionally negative-caching `tp_ver`). */
void clear_attr_pic_entry(AttrPicSite& site, int entry_idx, uint32_t neg_ver = 0u) noexcept;

/** Clear stale fields and owned recipe on a `MethPicEntry` (caller must retire `unit_hold` first!). */
void clear_meth_pic_entry(MethPicSite& site, int entry_idx, uint32_t neg_ver = 0u) noexcept;

/** Execute a `GetAttr` `IcRecipe` linearly; sets `out_hit=false` on guard miss (no exception). */
[[nodiscard]] PyObject* exec_getattr_recipe(
    const IcRecipe& recipe, PyObject* obj, PyObject** fallback_slot, bool& out_hit) noexcept;

/** Execute a `SetAttr` `IcRecipe` linearly (returns `1` stored, `0` error, `-1` guard miss). */
[[nodiscard]] int exec_setattr_recipe(
    const IcRecipe& recipe, PyObject* obj, PyObject* val) noexcept;

/** Execute an unboxed `float64` `SetAttr` `IcRecipe` (returns `1` stored, `0` error, `-1` miss). */
[[nodiscard]] int exec_setattr_f64_recipe(
    const IcRecipe& recipe, PyObject* obj, double val) noexcept;

/** Execute an unboxed `int64` `SetAttr` `IcRecipe` (returns `1` stored, `0` error, `-1` miss). */
[[nodiscard]] int exec_setattr_i64_recipe(
    const IcRecipe& recipe, PyObject* obj, int64_t val) noexcept;

/** Check `GuardInlineAbsent` / `GuardSwarShape` shadow condition on a `CallMethod` recipe. */
[[nodiscard]] bool eval_method_guards(
    const IcRecipe& recipe, PyObject* self, PyObject* meth_name) noexcept;

/** Destroy an owned `IcRecipe*` stored on a PIC entry. */
void destroy_recipe(IcRecipe* recipe) noexcept;

} // namespace v16::ic
