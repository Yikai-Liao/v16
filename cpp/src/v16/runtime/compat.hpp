// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>

#include <Python.h>

static_assert(PY_VERSION_HEX >= 0x030F0000, "v16::py requires CPython 3.15+");

namespace v16::py {

/// Thin CPython 3.15+ PyMutex wrapper satisfying C++ BasicLockable.
class Mutex {
public:
    Mutex() = default;
    Mutex(const Mutex&)            = delete;
    Mutex& operator=(const Mutex&) = delete;

    /// Acquire the underlying PyMutex.
    void lock() noexcept { PyMutex_Lock(&lock_); }
    /// Release the underlying PyMutex.
    void unlock() noexcept { PyMutex_Unlock(&lock_); }
    /// Reset lock state in a forked child process.
    bool reinit_after_fork() noexcept { return lock_ = PyMutex{}, true; }

private:
    PyMutex lock_{};
};

using mutex      = Mutex;
using LockGuard  = std::lock_guard<Mutex>;
using lock_guard = LockGuard;

/// Return 1 with a new reference, 0 on a miss, or -1 with an active exception.
[[nodiscard]] inline int dict_get_item_ref(PyObject* mp, PyObject* key,
                                           PyObject** result) noexcept {
    return PyDict_GetItemRef(mp, key, result);
}

/// Read an existing Unicode hash without computing it.
[[nodiscard]] inline Py_hash_t read_unicode_cached_hash(PyObject* s) noexcept {
    return PyUnstable_Unicode_GET_CACHED_HASH(s);
}

/// Return true when op is an immortal Python object.
[[nodiscard]] inline bool is_immortal_obj(PyObject* op) noexcept {
    return PyUnstable_IsImmortal(op) != 0;
}

struct RacePauseState {
    std::atomic<uint64_t> site_mask{0};
    std::atomic<uint32_t> pause_us{0};
};

/// Return process-wide race-injection state used by manifest concurrency tests.
inline RacePauseState& global_race_pause() noexcept {
    static RacePauseState state{};
    return state;
}

/// Configure deterministic race-injection sleep window for stress testing.
inline void configure_race_pause(uint64_t site_mask, uint32_t pause_us) noexcept {
    auto& s = global_race_pause();
    s.pause_us.store(pause_us, std::memory_order_relaxed);
    s.site_mask.store(pause_us ? site_mask : 0ULL, std::memory_order_release);
}

/// Sleep briefly when site_bit is armed in global_race_pause().
inline void maybe_race_pause(uint32_t site_bit) noexcept {
    auto& s = global_race_pause();
    if ((s.site_mask.load(std::memory_order_relaxed) & (uint64_t{1} << (site_bit & 63u))) != 0ULL)
        [[unlikely]] {
        if (const uint32_t us = s.pause_us.load(std::memory_order_relaxed); us > 0u)
            std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
}

#define V16_RACE_PAUSE(SITE_BIT) ::v16::py::maybe_race_pause(SITE_BIT)

} // namespace v16::py
