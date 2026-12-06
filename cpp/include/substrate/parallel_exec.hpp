// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Parallel Executor Bridge (`unipar` Work-Stealing Scheduler)
// ----------------------------------------------------------------------------
// Hides `unipar::detail::executor` background dispatch and range-chunk work
// stealing behind a minimal C++20 interface free of third-party headers.
// Scratch arena consumers include `<dct8/lexical_arena.hpp>` directly.
// ============================================================================

#include <cstddef>

namespace v16::substrate {

/**
 * Return the human-readable name of the active parallel execution backend.
 */
[[nodiscard]] const char* active_parallel_name() noexcept;

/**
 * Return the number of worker threads available in the parallel executor.
 */
[[nodiscard]] unsigned parallel_worker_count() noexcept;

/**
 * Enqueue a detached background task on the work-stealing executor (runs
 * inline if no background pool is compiled or slab allocation fails).
 */
void submit_background_task(void (*fn)(void*) noexcept, void* ctx) noexcept;

/**
 * Execute `[0, count)` in parallel chunks of at least `grain` iterations
 * (`grain == 0` selects the executor default). Runs inline when `count <= grain`
 * or when only one worker is available.
 */
using ParallelRangeFn = void (*)(void* ctx, unsigned worker_slot, size_t first, size_t last) noexcept;
void parallel_for_range(size_t count, size_t grain, ParallelRangeFn fn, void* ctx) noexcept;

} // namespace v16::substrate
