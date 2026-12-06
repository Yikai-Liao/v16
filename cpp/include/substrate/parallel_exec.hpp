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
#include <cstdint>

namespace v16::substrate {

/** Minimum estimated work required before fanning out to the parallel executor. */
inline constexpr size_t MIN_PARALLEL_WORK = 32768u;

/** Number of deterministic contiguous chunks scheduled per available worker. */
inline constexpr unsigned PARALLEL_CHUNKS_PER_WORKER = 2u;

/**
 * Return the human-readable name of the active parallel execution backend.
 */
[[nodiscard]] const char* active_parallel_name() noexcept;

/**
 * Return the number of worker threads available in the parallel executor.
 */
[[nodiscard]] unsigned parallel_worker_count() noexcept;

/**
 * Return the maximum deterministic `chunk_id` count (`K <= parallel_max_chunks()`)
 * that `parallel_for_range` may dispatch on this host.
 */
[[nodiscard]] unsigned parallel_max_chunks() noexcept;

/**
 * Return the number of host threads currently active inside JIT or parallel
 * compute regions.
 */
[[nodiscard]] uint32_t active_parallel_host_threads() noexcept;

/**
 * Register the current thread as an active host compute thread (nestable per thread).
 */
void parallel_host_thread_enter() noexcept;

/**
 * Unregister one active host compute scope on the current thread.
 */
void parallel_host_thread_leave() noexcept;

/**
 * RAII guard marking the current thread as an active host compute thread so
 * concurrent multi-threaded callers avoid oversubscribing the worker pool.
 */
struct ParallelActiveThreadGuard {
    ParallelActiveThreadGuard() noexcept;
    ~ParallelActiveThreadGuard() noexcept;
    ParallelActiveThreadGuard(const ParallelActiveThreadGuard&) = delete;
    ParallelActiveThreadGuard& operator=(const ParallelActiveThreadGuard&) = delete;
};

/**
 * Enqueue a detached background task on the work-stealing executor (runs
 * inline if no background pool is compiled or slab allocation fails).
 */
void submit_background_task(void (*fn)(void*) noexcept, void* ctx) noexcept;

/**
 * Callback invoked once per deterministic contiguous chunk `[first, last)` of
 * `[0, count)` with `chunk_id` strictly ordered in `[0, K)`.
 */
using ParallelRangeFn = void (*)(void* ctx, unsigned chunk_id, size_t first, size_t last) noexcept;

/**
 * Execute `[0, count)` across `K = min(2 * W, count / eff_grain)` deterministic
 * contiguous chunks (`grain == 0` selects the executor default).
 *
 * Parameters
 * ----------
 * count : size_t
 *     Number of iterations in `[0, count)`.
 * grain : size_t
 *     Minimum iterations per chunk (`0` selects the executor default).
 * fn : ParallelRangeFn
 *     Chunk callback receiving `(ctx, chunk_id, first, last)`.
 * ctx : void*
 *     Opaque user context forwarded to `fn`.
 * estimated_work : size_t
 *     Optional total work estimate (`0` defaults to `count`). Runs inline
 *     serially (`chunk_id = 0`) when `estimated_work < MIN_PARALLEL_WORK`,
 *     `count <= eff_grain`, `W <= 1`, nested inside `parallel_for_range`,
 *     executing on a worker thread or under worker backlog, or when more than
 *     one concurrent host compute thread is active.
 */
void parallel_for_range(
    size_t count, size_t grain, ParallelRangeFn fn, void* ctx, size_t estimated_work = 0) noexcept;

} // namespace v16::substrate
