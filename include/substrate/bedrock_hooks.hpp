#pragma once

// ============================================================================
// Bedrock Runtime Integration (`pulsegc` Lexical Region + `unipar` Scheduler)
// ----------------------------------------------------------------------------
// Exposes C-ABI lexical scratch checkpoints for JIT-emitted machine code and
// lock-free background compilation offload without leaking OS/SIMD headers.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace fulmen::substrate {

const char* active_local_gc_name() noexcept;
const char* active_parallel_name() noexcept;
unsigned parallel_worker_count() noexcept;
void submit_background_task(void (*fn)(void*) noexcept, void* ctx) noexcept;

extern "C" uint64_t fulmen_local_enter() noexcept;
extern "C" void*    fulmen_local_alloc(size_t bytes) noexcept;
extern "C" void     fulmen_local_leave(uint64_t mark) noexcept;
extern "C" bool     fulmen_in_local_arena(const void* ptr) noexcept;

} // namespace fulmen::substrate
