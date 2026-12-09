// SPDX-License-Identifier: MIT
#pragma once

/**
 * Unified CacheIR-Lite `IcRecipe` — Single Source of Semantics for C++ PICs and `MidSsa`.
 *
 * Hides:
 *   - Compact 17-opcode linear `IcRecipe` IR (`GuardType`, `GuardTypeVer`, `GuardGenericGetAttr`,
 *     `GuardNoManagedDict`, `GuardInlineValid`, `GuardInlineAbsent`, `GuardInlineKeyEq`,
 *     `GuardSwarShape`, `LoadFixedSlot`, `StoreFixedSlot`, `LoadInlineSlot`,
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
inline constexpr int32_t SWAR_HDR_DCT8_MASK = ~int32_t(abi::SWAR_FLAG_DCT8_MANUAL << 8u);

[[nodiscard]] inline uint64_t expected_swar_header_masked(
    const swar::SwarShapeDescriptor& sh) noexcept {
    return uint64_t(sh.num_slots) | (uint64_t(abi::SWAR_FLAG_INLINE_ACTIVE) << 8u) |
           (uint64_t(abi::SWAR_EMBEDDED_MAGIC) << 16u) | (uint64_t(sh.shape_id) << 32u);
}

enum class IcOp : uint8_t {
    Nop = 0, GuardType, GuardTypeVer, GuardGenericGetAttr, GuardNoManagedDict, GuardInlineValid,
    GuardInlineAbsent, GuardInlineKeyEq, GuardSwarShape, LoadFixedSlot, StoreFixedSlot,
    LoadInlineSlot, StoreInlineSlot, LoadSwarSlot, StoreSwarSlot, LoadDescrMethod, CallVectorcall,
};
enum class IcKind : uint8_t { Empty = 0, GetAttr = 1, SetAttr = 2, CallMethod = 3 };
enum class IcAttrStorage : uint8_t { None = 0, InlineValues = 1, FixedSlot = 2, SwarSlot = 3 };
enum class IcMethodShadowMode : uint8_t {
    SlowCheck = 0, NoInstanceDict = 1, InlineNegCache = 2, SwarNegCache = 3
};

struct alignas(8) IcInst {
    IcOp op = IcOp::Nop; uint8_t flags = 0; uint16_t slot_idx = 0;
    int32_t offset = 0; uint64_t operand = 0;
};
static_assert(sizeof(IcInst) == 16u, "IcInst must be exactly 16 bytes");

struct IcRecipe {
    IcKind kind = IcKind::Empty; IcAttrStorage storage = IcAttrStorage::None;
    IcMethodShadowMode shadow_mode = IcMethodShadowMode::SlowCheck;
    uint8_t op_count = 0, can_store = 0; uint16_t slot_idx = 0;
    PyTypeObject* guarded_tp = nullptr; uint32_t guarded_ver = 0, shadow_dk_ver = 0;
    int32_t byte_off = 0, valid_off = 0, shadow_match_idx = -1;
    int32_t shadow_val_off = 0, shadow_nentries_off = 0, shadow_dk_ver_off = 0;
    const void* shadow_dk_ptr = nullptr; int64_t shadow_nentries = -1;
    const swar::SwarShapeDescriptor* swar_shape = nullptr;
    std::shared_ptr<const swar::SwarShapeDescriptor> swar_shape_hold;
    PyFunctionObject* method_fn = nullptr;
    std::array<IcInst, IC_RECIPE_MAX_OPS> ops{};

    [[nodiscard]] bool valid() const noexcept { return kind != IcKind::Empty && op_count > 0u; }
    [[nodiscard]] std::span<const IcInst> ic_recipe_ops() const noexcept {
        return {ops.data(), op_count};
    }
    bool push(const IcInst& i) noexcept {
        return op_count < IC_RECIPE_MAX_OPS && ((ops[op_count++] = i), true);
    }
};

[[nodiscard]] const char* ic_op_name(IcOp op) noexcept;
[[nodiscard]] IcRecipe build_getattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept;
[[nodiscard]] IcRecipe build_setattr_recipe(PyTypeObject* tp, PyObject* attr_name) noexcept;
[[nodiscard]] IcRecipe build_method_recipe(PyTypeObject* tp, PyObject* meth_name,
                                           PyFunctionObject* known_fn = nullptr) noexcept;
[[nodiscard]] bool populate_attr_pic_entry(AttrPicSite& site, int entry_idx, PyTypeObject* tp,
                                           bool for_store) noexcept;
[[nodiscard]] bool populate_meth_pic_entry(MethPicSite& site, int entry_idx, PyTypeObject* tp,
                                           PyFunctionObject* known_fn = nullptr) noexcept;
[[nodiscard]] PyObject* exec_getattr_recipe(const IcRecipe& recipe, PyObject* obj,
                                            PyObject** fallback_slot, bool& out_hit) noexcept;
[[nodiscard]] int exec_setattr_recipe(const IcRecipe& recipe, PyObject* obj,
                                      PyObject* val) noexcept;
[[nodiscard]] bool eval_method_guards(const IcRecipe& recipe, PyObject* self,
                                      PyObject* meth_name) noexcept;

} // namespace v16::ic
