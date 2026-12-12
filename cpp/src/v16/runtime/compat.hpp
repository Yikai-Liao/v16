// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <mutex>
#include <new>

#include <Python.h>
#if PY_VERSION_HEX < 0x030D0000
#include <pythread.h>
#endif

namespace v16::py {

class mutex {
public:
    mutex(const mutex&)            = delete;
    mutex& operator=(const mutex&) = delete;

#if PY_VERSION_HEX >= 0x030D0000
    mutex() = default;
    void lock() noexcept { PyMutex_Lock(&lock_); }
    void unlock() noexcept { PyMutex_Unlock(&lock_); }

private:
    PyMutex lock_{};
#else
    mutex() : lock_(PyThread_allocate_lock()) {
        if (!lock_) throw std::bad_alloc{};
    }
    ~mutex() { PyThread_free_lock(lock_); }
    void lock() noexcept {
        if (PyThread_acquire_lock(lock_, NOWAIT_LOCK)) return;
        auto* state = PyEval_SaveThread();
        PyThread_acquire_lock(lock_, WAIT_LOCK);
        PyEval_RestoreThread(state);
    }
    void unlock() noexcept { PyThread_release_lock(lock_); }

private:
    PyThread_type_lock lock_;
#endif
};

using lock_guard = std::lock_guard<mutex>;

/** Return 1 with a new reference, 0 on a miss, or -1 with an active exception. */
[[nodiscard]] inline int dict_get_item_ref(
    PyObject* mp, PyObject* key, PyObject** result
) noexcept {
#if PY_VERSION_HEX >= 0x030D0000
    return PyDict_GetItemRef(mp, key, result);
#else
    *result = Py_XNewRef(PyDict_GetItemWithError(mp, key));
    if (*result) return 1;
    return PyErr_Occurred() ? -1 : 0;
#endif
}

/** Read an existing Unicode hash without computing it. */
[[nodiscard]] inline Py_hash_t read_unicode_cached_hash(PyObject* s) noexcept {
#if PY_VERSION_HEX >= 0x030F0000
    return PyUnstable_Unicode_GET_CACHED_HASH(s);
#else
    // Every Unicode object starts with the aligned PyASCIIObject header.
    auto& hash = reinterpret_cast<PyASCIIObject*>(s)->hash;
#ifdef Py_GIL_DISABLED
    return std::atomic_ref<Py_hash_t>(hash).load(std::memory_order_relaxed);
#else
    return hash;
#endif
#endif
}

[[nodiscard]] inline bool is_immortal_obj(PyObject* op) noexcept {
#ifdef _Py_IsImmortal
    return _Py_IsImmortal(op);
#else
    return Py_REFCNT(op) == _Py_IMMORTAL_REFCNT;
#endif
}

}   // namespace v16::py
