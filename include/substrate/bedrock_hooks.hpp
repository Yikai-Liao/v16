#pragma once

#include <cstddef>
#include <cstdint>

namespace fulmen::substrate {

struct ExactStackMapEntry {
    uint32_t code_offset;
    uint32_t ssa_id;
    uint32_t gpr_ref_mask;
    uint32_t stack_slot_ref_mask;
};

struct LocalHeapHooks {
    void* (*enter_region)(size_t initial_bytes) noexcept = nullptr;
    void* (*bump_alloc)(void* region, size_t bytes, uint32_t layout_id) noexcept = nullptr;
    void  (*collect_pulse)(void* region, const ExactStackMapEntry* root_map, void* frame_fp) noexcept = nullptr;
    void  (*leave_region)(void* region) noexcept = nullptr;
};

struct StableOrderHooks {
    void (*argsort_i64)(const int64_t* keys, uint32_t* indices, size_t n, int descending) noexcept = nullptr;
    void (*argsort_f64)(const double* keys, uint32_t* indices, size_t n, int descending) noexcept = nullptr;
};

struct ParallelDispatchHooks {
    using SliceFn = void (*)(size_t begin, size_t end, void* ctx) noexcept;
    void (*submit_background_compile)(void (*task)(void*), void* ctx) noexcept = nullptr;
    void (*parallel_for)(size_t count, size_t min_grain, SliceFn fn, void* ctx) noexcept = nullptr;
};

struct BedrockRegistry {
    LocalHeapHooks local_gc{};
    StableOrderHooks order{};
    ParallelDispatchHooks parallel{};
};

BedrockRegistry& bedrock_registry() noexcept;
const char* active_local_gc_name() noexcept;

extern "C" void* fulmen_local_enter(size_t initial_bytes) noexcept;
extern "C" void* fulmen_local_alloc(void* region, size_t bytes, uint32_t layout_id) noexcept;
extern "C" void  fulmen_local_leave(void* region) noexcept;

} // namespace fulmen::substrate
