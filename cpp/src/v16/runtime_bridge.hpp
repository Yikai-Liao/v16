// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "substrate/abi.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/tile_kernels.hpp"

namespace v16::py {

/// Frame-allocated 32-byte slot holding an in-place PyCriticalSection or PyCriticalSection2.
struct alignas(8) FrameCsSlot {
    alignas(8) std::byte cs_buf[24]{};
    uint8_t kind{0};
    uint8_t active{0};
    uint8_t pad[6]{};
};
static_assert(sizeof(FrameCsSlot) == 32);
static_assert(alignof(FrameCsSlot) == 8);

/// Frame-allocated 128-byte slot placing 40B v16_stream_view at +0 and 80B Py_buffer at +40.
struct alignas(8) FrameSpanSlot {
    v16_stream_view view{};
    Py_buffer       pybuf{};
    uint8_t         active{0};
    uint8_t         pad[7]{};
};
static_assert(sizeof(FrameSpanSlot) == 128);
static_assert(alignof(FrameSpanSlot) == 8);
static_assert(offsetof(FrameSpanSlot, view) == 0);
static_assert(offsetof(FrameSpanSlot, pybuf) == 40);

/// Stream micro-kernel selector dispatched by py_stream_exec.
enum class PyStreamOp : uint32_t {
    SumF64       = 0,
    DotF64       = 1,
    ScaleBiasF64 = 2,
};

/// Initialize the cache of immortal small integers.
void init_small_int_cache() noexcept;

/// Box a 64-bit signed integer into a new Python int reference (0 on OOM).
[[nodiscard]] uint64_t py_box_i64(int64_t v) noexcept;

/// Box an IEEE-754 double into a new Python float reference (0 on OOM).
[[nodiscard]] uint64_t py_box_f64(double v) noexcept;

/// Unbox an exact Python int (rejecting bool and overflow) into int64_t; sets *err_out = 1 on fail.
[[nodiscard]] int64_t py_unbox_i64(uint64_t raw_obj, int32_t* err_out) noexcept;

/// Unbox an exact Python float into double; sets *err_out = 1 on fail.
[[nodiscard]] double py_unbox_f64(uint64_t raw_obj, int32_t* err_out) noexcept;

/// Enter a 1- or 2-object CPython 3.15t critical section in-place inside frame-allocated slot_mem.
void py_cs_enter_slot(
    void* slot_mem, uint64_t lhs_obj, uint64_t rhs_obj, uint32_t cs_slot
) noexcept;

/// Exit an active CPython 3.15t critical section in-place inside frame-allocated slot_mem.
void py_cs_exit_slot(void* slot_mem) noexcept;

/// Acquire a 1D PEP 3118 buffer in-place inside frame-allocated FrameSpanSlot (0 on ok, -1 on
/// fail).
[[nodiscard]] int32_t py_span_acquire_slot(
    void* slot_mem, uint64_t owner_obj, uint32_t stream_slot, uint32_t req_flags, void* ctx
) noexcept;

/// Release an active PEP 3118 buffer in-place inside frame-allocated FrameSpanSlot.
void py_span_release_slot(void* slot_mem, void* ctx) noexcept;

/// Execute a Google Highway or strict non-FMA scalar stream kernel over FrameSpanSlot views.
[[nodiscard]] int64_t py_stream_exec(
    uint32_t kernel_id, const uint64_t* args, uint32_t argc, uint64_t out_raw
) noexcept;

enum class PyHostCallOp : uint16_t { Add = 0, Sub = 1, Mul = 2, Neg = 3, FloorDiv = 4, Mod = 5 };

/// Per-unit immutable continuation context passed as lower_env::deopt_ctx.
struct PyDeoptContext {
    const prim::prim_graph*        frozen_resume_g{nullptr};
    prim::host_res_layout          res_layout{};
    std::span<const prim::val_rep> ret_reps{};
    bool                           entry_is_post_call{false};
};

/// Handle live-frame native deoptimization synchronously while activation slots remain on stack.
[[nodiscard]] uint32_t py_on_deopt_spill_frame(
    const substrate::deopt_spill_frame* frame, void* deopt_ctx
) noexcept;

}   // namespace v16::py
