// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "swar_object.hpp"

#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <stria/flat_map.hpp>
#include <stria/flat_set.hpp>

#include "cpython_core_island.hpp"

namespace v16::swar {

struct SwarLiveTracker {
    mutable std::mutex mu;
    stria::flat_set<PyObject*> inline_objs;
};

static PyDictObject* ensure_materialized(
    PyObject* self, const SwarShapeDescriptor* shape) noexcept;
static int read_slot_owned(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx,
    PyObject*& out_val) noexcept;

namespace {

constexpr uint32_t SWAR_MAX_SHAPE_ID = 65535u;
constexpr size_t SWAR_DEALLOC_INLINE_CAP = 256u;
constexpr int64_t SWAR_SMALL_INT_MIN = -5;
constexpr int64_t SWAR_SMALL_INT_MAX = 256;

inline abi::SwarHeader* swar_header(PyObject* self) noexcept {
    return reinterpret_cast<abi::SwarHeader*>(reinterpret_cast<char*>(self) + abi::PYOBJECT_SIZE);
}

inline const abi::SwarHeader* swar_header_const(const PyObject* self) noexcept {
    return reinterpret_cast<const abi::SwarHeader*>(
        reinterpret_cast<const char*>(self) + abi::PYOBJECT_SIZE);
}

inline uint64_t swar_slot_tags(const PyObject* self) noexcept {
    return *reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const char*>(self) + abi::PYOBJECT_SIZE +
        static_cast<int32_t>(sizeof(abi::SwarHeader)));
}

inline void swar_set_slot_tags(PyObject* self, uint64_t tags) noexcept {
    *reinterpret_cast<uint64_t*>(
        reinterpret_cast<char*>(self) + abi::PYOBJECT_SIZE +
        static_cast<int32_t>(sizeof(abi::SwarHeader))) = tags;
}

inline uint64_t* swar_raw_slots(PyObject* self) noexcept {
    return reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(self) + abi::PYOBJECT_SIZE + 16);
}

inline const uint64_t* swar_raw_slots_const(const PyObject* self) noexcept {
    return reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const char*>(self) + abi::PYOBJECT_SIZE + 16);
}

// ----------------------------------------------------------------------------
// 3.15t Zero-STW `PyObject::ob_mutex` Fast Lock / Unlock (ZERO StopTheWorld!)
// ----------------------------------------------------------------------------
#if defined(Py_GIL_DISABLED)
inline bool try_lock_ob_mutex_fast(PyObject* self) noexcept {
    uint8_t expected = _Py_UNLOCKED;
    return std::atomic_ref<uint8_t>(self->ob_mutex._bits)
        .compare_exchange_strong(
            expected, _Py_LOCKED, std::memory_order_acquire, std::memory_order_relaxed);
}

inline void unlock_ob_mutex_fast(PyObject* self) noexcept {
    uint8_t expected = _Py_LOCKED;
    if (!std::atomic_ref<uint8_t>(self->ob_mutex._bits)
             .compare_exchange_strong(
                 expected, _Py_UNLOCKED, std::memory_order_release, std::memory_order_relaxed)) {
        // Contended (_Py_HAS_PARKED bit set): MUST wake waiters via public PyMutex_Unlock!
        (PyMutex_Unlock)(&self->ob_mutex);
    }
}
#endif

/**
 * Execute a short, non-blocking, zero-allocation lambda while holding `self->ob_mutex`
 * on 3.15t (fast CAS 0->1 / CAS 1->0 with slow `Py_BEGIN_CRITICAL_SECTION` / `PyMutex_Unlock`
 * fallback; zero overhead under GIL 3.15).
 */
template <typename Fn>
inline auto with_swar_object_lock(PyObject* self, Fn&& fn) noexcept {
#if defined(Py_GIL_DISABLED)
    if (__builtin_expect(try_lock_ob_mutex_fast(self), 1)) {
        auto res = fn();
        unlock_ob_mutex_fast(self);
        return res;
    }
    using Ret = decltype(fn());
    Ret res{};
    Py_BEGIN_CRITICAL_SECTION(self);
    res = fn();
    Py_END_CRITICAL_SECTION();
    return res;
#else
    (void)self;
    return fn();
#endif
}

inline bool is_inline_active_acquire(const PyObject* self) noexcept {
    auto* hdr = swar_header(const_cast<PyObject*>(self));
    return (std::atomic_ref<uint8_t>(hdr->swar_flags).load(std::memory_order_acquire) &
            abi::SWAR_FLAG_INLINE_ACTIVE) != 0u;
}

inline void clear_inline_active_release(abi::SwarHeader* hdr) noexcept {
    const uint8_t next =
        static_cast<uint8_t>(hdr->swar_flags & static_cast<uint8_t>(~abi::SWAR_FLAG_INLINE_ACTIVE));
    std::atomic_ref<uint8_t>(hdr->swar_flags).store(next, std::memory_order_release);
}

inline bool is_active_gate_locked(const PyObject* self, const SwarShapeDescriptor* shape) noexcept {
    const abi::SwarHeader* hdr = swar_header_const(self);
    return hdr->dv_embedded == abi::SWAR_EMBEDDED_MAGIC && hdr->dv_valid == 0u &&
           hdr->fast_gate == shape->shape_id &&
           (hdr->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) != 0u &&
           v16::core::get_managed_dict(const_cast<PyObject*>(self)) == nullptr;
}

inline void collect_inline_pyobjs(
    const uint64_t* raw, uint64_t tags, uint8_t n, PyObject** out, uint32_t& out_cnt) noexcept {
    uint64_t lanes = abi::swar_pyobj_even_bits(tags);
    while (lanes != 0ULL) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(lanes)) >> 1u;
        lanes &= (lanes - 1ULL);
        if (i < n) out[out_cnt++] = reinterpret_cast<PyObject*>(raw[i]);
    }
}

inline void incref_inline_pyobjs(const uint64_t* raw, uint64_t tags, uint8_t n) noexcept {
    uint64_t lanes = abi::swar_pyobj_even_bits(tags);
    while (lanes != 0ULL) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(lanes)) >> 1u;
        lanes &= (lanes - 1ULL);
        if (i < n) Py_INCREF(reinterpret_cast<PyObject*>(raw[i]));
    }
}

inline void decref_inline_pyobjs(const uint64_t* raw, uint64_t tags, uint8_t n) noexcept {
    uint64_t lanes = abi::swar_pyobj_even_bits(tags);
    while (lanes != 0ULL) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(lanes)) >> 1u;
        lanes &= (lanes - 1ULL);
        if (i < n) Py_DECREF(reinterpret_cast<PyObject*>(raw[i]));
    }
}

inline bool materialize_if_active(PyObject* self, const SwarShapeDescriptor* shape) noexcept {
    return !is_inline_active_acquire(self) || ensure_materialized(self, shape) != nullptr;
}

inline PyDictObject* ensure_dict_after_clear(PyObject* self, PyDictObject* done_dict) noexcept {
    if (done_dict) return done_dict;
    PyObject* created = PyObject_GenericGetDict(self, nullptr);
    if (!created) return nullptr;
    done_dict = reinterpret_cast<PyDictObject*>(created);
    Py_DECREF(created); // `self`'s managed_dict now owns `done_dict`; return borrowed pointer
    return done_dict;
}

inline PyObject* box_i64_canonical(int64_t v) noexcept {
    if (v >= SWAR_SMALL_INT_MIN && v <= SWAR_SMALL_INT_MAX) {
        return PyLong_FromLong(static_cast<long>(v));
    }
    return PyLong_FromLongLong(static_cast<long long>(v));
}

// Forward declarations of hooked CPython type slots & descriptors
PyObject* v16_swar_alloc(PyTypeObject* tp, Py_ssize_t nitems);
void v16_swar_free(void* self_raw);
void v16_swar_dealloc(PyObject* self);
int v16_swar_traverse(PyObject* self, visitproc visit, void* arg);
int v16_swar_clear(PyObject* self);
PyObject* v16_swar_getattro(PyObject* self, PyObject* name);
int v16_swar_setattro(PyObject* self, PyObject* name, PyObject* value);
PyObject* v16_swar_dict_get(PyObject* self, void* closure);
int v16_swar_dict_set(PyObject* self, PyObject* value, void* closure);
PyObject* v16_swar_getstate(PyObject* self, PyObject* ignored);

PyGetSetDef SWAR_DICT_GETSET_DEF = {
    "__dict__",
    &v16_swar_dict_get,
    &v16_swar_dict_set,
    nullptr,
    nullptr,
};

PyMethodDef SWAR_GETSTATE_METHOD_DEF = {
    "__getstate__",
    &v16_swar_getstate,
    METH_NOARGS,
    nullptr,
};

// Immortal shape registry with weakref-driven heap-type cleanup (zero ABA / zero UAF!)
struct SwarRegistry {
    mutable std::mutex mu;
    uint32_t next_shape_id = 1u;
    int dict_watcher_id = -1;
    PyObject* type_dead_cb = nullptr;
    PyObject* base_getstate_fn = nullptr;
    PyObject* str_class = nullptr;
    PyObject* str_dict = nullptr;
    PyObject* str_getattr = nullptr;
    PyObject* str_getattribute = nullptr;
    PyObject* str_setattr = nullptr;
    PyObject* str_delattr = nullptr;
    PyObject* str_getstate = nullptr;
    PyObject* str_reduce = nullptr;
    PyObject* str_reduce_ex = nullptr;
    stria::flat_map<PyTypeObject*, std::shared_ptr<SwarShapeDescriptor>> shapes;
    stria::flat_map<PyObject*, std::shared_ptr<SwarShapeDescriptor>> dict_to_shape;
    stria::flat_map<PyObject*, PyTypeObject*> weakref_to_type;

    static SwarRegistry& instance() noexcept {
        static auto* reg = new SwarRegistry();
        return *reg;
    }

    void on_type_dead(PyObject* wr) noexcept {
        if (!wr) return;
        std::shared_ptr<SwarShapeDescriptor> dead_desc;
        PyObject* wr_to_drop = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto wit = weakref_to_type.find(wr);
            if (wit == weakref_to_type.end()) return;
            PyTypeObject* dead_tp = wit->second;
            weakref_to_type.erase(wit);
            if (auto sit = shapes.find(dead_tp); sit != shapes.end()) {
                dead_desc = std::move(sit->second);
                shapes.erase(sit);
                if (dead_desc) {
                    if (dead_desc->watched_tp_dict) {
                        dict_to_shape.erase(dead_desc->watched_tp_dict);
                        dead_desc->watched_tp_dict = nullptr;
                    }
                    wr_to_drop = dead_desc->type_weakref;
                    dead_desc->type_weakref = nullptr;
                }
            }
        }
        if (Py_IsInitialized() && !Py_IsFinalizing()) {
            PyObject* saved_exc = PyErr_GetRaisedException();
            Py_XDECREF(wr_to_drop);
            dead_desc.reset();
            PyErr_SetRaisedException(saved_exc);
        }
    }
};

inline void untrack_live_inline(PyObject* obj, const SwarShapeDescriptor* shape) noexcept {
    if (!obj || !shape || !shape->live_tracker) return;
    std::lock_guard<std::mutex> lk(shape->live_tracker->mu);
    shape->live_tracker->inline_objs.erase(obj);
}

/**
 * Demote a SWAR-registered class when user code dynamically installs/overrides attribute or
 * serialization dunders (`__getattr__`, `__getattribute__`, `__setattr__`, `__delattr__`,
 * `__dict__`, `__getstate__`, `__reduce__`, `__reduce_ex__`):
 *   - Marks `shape->demoted = true` (all future allocations fall back to stock CPython);
 *   - Materializes EVERY currently live inline-active SWAR instance (including untracked
 *     pure-scalar instances!) using public `PyUnstable_TryIncRef` — zero STW, zero `PyType_Type`
 *     mutation, 100% sound even across `update_slot` and `del C.__getattribute__`!
 */
void demote_swar_shape(const SwarShapeDescriptor* shape) noexcept {
    if (!shape || !shape->live_tracker) return;
    std::vector<PyObject*> to_mat;
    {
        std::lock_guard<std::mutex> lk(shape->live_tracker->mu);
        shape->demoted.store(true, std::memory_order_release);
        if (!shape->live_tracker->inline_objs.empty()) {
            to_mat.reserve(shape->live_tracker->inline_objs.size());
            for (PyObject* obj : shape->live_tracker->inline_objs) {
                if (obj && PyUnstable_TryIncRef(obj) != 0) {
                    to_mat.push_back(obj);
                }
            }
            shape->live_tracker->inline_objs.clear();
        }
    }
    for (PyObject* obj : to_mat) {
        (void)ensure_materialized(obj, shape);
        Py_DECREF(obj);
    }
}

inline bool is_swar_demoting_dunder_key(PyObject* key, const SwarRegistry& reg) noexcept {
    if (!key) return false;
    if (key == reg.str_getattr || key == reg.str_getattribute || key == reg.str_setattr ||
        key == reg.str_delattr || key == reg.str_dict || key == reg.str_getstate ||
        key == reg.str_reduce || key == reg.str_reduce_ex) {
        return true;
    }
    if (!PyUnicode_CheckExact(key)) return false;
    // Fast pre-filter: all 8 dunders start with "__" and have length 8..16!
    const Py_ssize_t len = PyUnicode_GET_LENGTH(key);
    if (len < 8 || len > 16) return false;
    return PyUnicode_CompareWithASCIIString(key, "__getattr__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__getattribute__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__setattr__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__delattr__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__dict__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__getstate__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__reduce__") == 0 ||
           PyUnicode_CompareWithASCIIString(key, "__reduce_ex__") == 0;
}

int py_on_swar_type_dict_event(
    PyDict_WatchEvent event, PyObject* dict, PyObject* key, PyObject*) {
    if (!dict || !Py_IsInitialized() || Py_IsFinalizing()) return 0;
    auto& reg = SwarRegistry::instance();

    if (event == PyDict_EVENT_DEALLOCATED) {
        std::shared_ptr<SwarShapeDescriptor> dropped;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (auto it = reg.dict_to_shape.find(dict); it != reg.dict_to_shape.end()) {
                dropped = std::move(it->second);
                reg.dict_to_shape.erase(it);
                if (dropped && dropped->watched_tp_dict == dict) {
                    dropped->watched_tp_dict = nullptr;
                }
            }
        }
        return 0;
    }

    if (event != PyDict_EVENT_ADDED && event != PyDict_EVENT_MODIFIED &&
        event != PyDict_EVENT_DELETED && event != PyDict_EVENT_CLEARED) {
        return 0;
    }

    if (event != PyDict_EVENT_CLEARED && !is_swar_demoting_dunder_key(key, reg)) {
        return 0;
    }

    std::shared_ptr<SwarShapeDescriptor> shape_hold;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        if (auto it = reg.dict_to_shape.find(dict); it != reg.dict_to_shape.end()) {
            shape_hold = it->second;
        }
    }
    if (!shape_hold || shape_hold->demoted.load(std::memory_order_acquire)) return 0;

    PyObject* saved_exc = PyErr_GetRaisedException();
    demote_swar_shape(shape_hold.get());
    PyErr_SetRaisedException(saved_exc);
    return 0;
}

PyObject* py_on_swar_type_dead(PyObject*, PyObject* wr) {
    SwarRegistry::instance().on_type_dead(wr);
    Py_RETURN_NONE;
}

PyMethodDef SWAR_TYPE_DEAD_CB_DEF = {
    "_v16_swar_type_dead",
    &py_on_swar_type_dead,
    METH_O,
    "Internal SWAR heap-type weakref cleanup callback",
};

inline void ensure_registry_helpers_init() noexcept {
    auto& reg = SwarRegistry::instance();
    static std::once_flag watcher_once;
    std::call_once(watcher_once, [&reg]() noexcept {
        const int wid = PyDict_AddWatcher(&py_on_swar_type_dict_event);
        if (wid >= 0) {
            reg.dict_watcher_id = wid;
        } else {
            PyErr_Clear();
        }
    });
    auto init_interned = [&](PyObject*& slot, const char* s) noexcept {
        if (slot) return;
        PyObject* obj = PyUnicode_InternFromString(s);
        if (obj) {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!slot) {
                slot = obj;
                obj = nullptr;
            }
        }
        Py_XDECREF(obj);
        PyErr_Clear();
    };
    if (!reg.type_dead_cb) {
        PyObject* cb = PyCFunction_New(&SWAR_TYPE_DEAD_CB_DEF, nullptr);
        if (cb) {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!reg.type_dead_cb) {
                reg.type_dead_cb = cb;
                cb = nullptr;
            }
        }
        Py_XDECREF(cb);
        PyErr_Clear();
    }
    init_interned(reg.str_class, "__class__");
    init_interned(reg.str_dict, "__dict__");
    init_interned(reg.str_getattr, "__getattr__");
    init_interned(reg.str_getattribute, "__getattribute__");
    init_interned(reg.str_setattr, "__setattr__");
    init_interned(reg.str_delattr, "__delattr__");
    init_interned(reg.str_getstate, "__getstate__");
    init_interned(reg.str_reduce, "__reduce__");
    init_interned(reg.str_reduce_ex, "__reduce_ex__");
    if (!reg.base_getstate_fn && reg.str_getstate) {
        PyObject* gs = v16::core::lookup_type_attr_ref(&PyBaseObject_Type, reg.str_getstate);
        if (gs) {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!reg.base_getstate_fn) {
                reg.base_getstate_fn = gs;
                gs = nullptr;
            }
        }
        Py_XDECREF(gs);
        PyErr_Clear();
    }
}

inline const SwarShapeDescriptor* lookup_shape_or_base(PyTypeObject* tp) noexcept {
    if (!tp) return nullptr;
    if (const auto* exact = lookup_shape(tp)) return exact;
    for (PyTypeObject* cur = tp->tp_base; cur != nullptr; cur = cur->tp_base) {
        if (const auto* base_shape = lookup_shape(cur)) return base_shape;
    }
    return nullptr;
}

inline bool is_class_name_unshadowed(PyTypeObject* tp, const SwarShapeDescriptor* shape) noexcept {
    if (!tp || !shape) return false;
    const uint32_t cur_ver = tp->tp_version_tag;
    if (cur_ver != 0u &&
        shape->unshadowed_tp_ver.load(std::memory_order_acquire) == cur_ver) {
        return true;
    }
    for (uint8_t i = 0; i < shape->num_slots; ++i) {
        PyObject* descr = v16::core::lookup_type_attr_ref(tp, shape->slot_names[i]);
        if (descr) {
            Py_DECREF(descr);
            return false;
        }
    }
    if (cur_ver != 0u) {
        shape->unshadowed_tp_ver.store(cur_ver, std::memory_order_release);
    }
    return true;
}

inline bool is_data_descriptor(PyObject* descr) noexcept {
    if (!descr) return false;
    PyTypeObject* dtp = Py_TYPE(descr);
    return dtp->tp_descr_get != nullptr && dtp->tp_descr_set != nullptr;
}

/**
 * Shared locked delete path for `delattr` on an active SWAR slot.
 * Returns `1` if deleted, `0` if empty (`AttributeError` raised), `-1` if fallback needed.
 */
inline int delete_swar_slot(
    PyObject* self, PyTypeObject* tp, const SwarShapeDescriptor* shape,
    uint16_t slot_idx, PyObject* name) noexcept {
    PyObject* old_obj = nullptr;
    const int rc = with_swar_object_lock(self, [&]() noexcept -> int {
        if (!is_active_gate_locked(self, shape)) return -1;
        const uint64_t tags = swar_slot_tags(self);
        const auto tag = abi::swar_get_tag(tags, slot_idx);
        if (tag == abi::SwarTag::Empty) return 0;
        uint64_t* raw = swar_raw_slots(self);
        if (tag == abi::SwarTag::PyObj) {
            old_obj = reinterpret_cast<PyObject*>(raw[slot_idx]);
        }
        raw[slot_idx] = 0ULL;
        swar_set_slot_tags(self, abi::swar_set_tag(tags, slot_idx, abi::SwarTag::Empty));
        return 1;
    });
    Py_XDECREF(old_obj);
    if (rc == 0) {
        PyErr_Format(PyExc_AttributeError, "'%.100s' object has no attribute '%U'", tp->tp_name, name);
    }
    return rc;
}

/**
 * Shared locked tagged slot store (`Int64`, `Float64`, or `PyObj`).
 * Returns `1` if stored (`out_old_obj` receives any displaced `PyObj*` to decref outside lock),
 * or `-1` if object is not in active SWAR state (fallback needed).
 */
inline int write_swar_slot_tagged(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx,
    abi::SwarTag new_tag, uint64_t new_raw, PyObject*& out_old_obj) noexcept {
    out_old_obj = nullptr;
    return with_swar_object_lock(self, [&]() noexcept -> int {
        if (!is_active_gate_locked(self, shape)) return -1;
        const uint64_t tags = swar_slot_tags(self);
        uint64_t* raw = swar_raw_slots(self);
        if (abi::swar_get_tag(tags, slot_idx) == abi::SwarTag::PyObj) {
            out_old_obj = reinterpret_cast<PyObject*>(raw[slot_idx]);
        }
        raw[slot_idx] = new_raw;
        swar_set_slot_tags(self, abi::swar_set_tag(tags, slot_idx, new_tag));
        return 1;
    });
}

// Iterative thread-local dealloc worklist (eliminates C-stack overflow on deep SWAR chains!)
struct SwarDeallocWorklist {
    bool active = false;
    size_t len = 0;
    size_t cap = SWAR_DEALLOC_INLINE_CAP;
    PyObject* inline_buf[SWAR_DEALLOC_INLINE_CAP]{};
    PyObject** heap_buf = nullptr;

    void push(PyObject* obj) noexcept {
        if (len >= cap) {
            const size_t new_cap = cap * 2u;
            auto* nb = static_cast<PyObject**>(PyMem_RawMalloc(new_cap * sizeof(PyObject*)));
            if (!nb) return;
            PyObject** src = heap_buf ? heap_buf : inline_buf;
            std::memcpy(nb, src, len * sizeof(PyObject*));
            if (heap_buf) PyMem_RawFree(heap_buf);
            heap_buf = nb;
            cap = new_cap;
        }
        PyObject** dst = heap_buf ? heap_buf : inline_buf;
        dst[len++] = obj;
    }

    PyObject* pop() noexcept {
        if (len == 0u) return nullptr;
        PyObject** src = heap_buf ? heap_buf : inline_buf;
        return src[--len];
    }

    void release_heap() noexcept {
        if (heap_buf) {
            PyMem_RawFree(heap_buf);
            heap_buf = nullptr;
            cap = SWAR_DEALLOC_INLINE_CAP;
        }
    }
};

inline SwarDeallocWorklist& tls_dealloc_worklist() noexcept {
    thread_local SwarDeallocWorklist wl;
    return wl;
}

void destroy_single_swar_obj(PyObject* obj) noexcept {
    PyTypeObject* tp = Py_TYPE(obj);
    // Support dynamic `C.__del__` attached after SWAR registration (handles resurrection safely!)
    if (tp->tp_finalize != nullptr && PyObject_CallFinalizerFromDealloc(obj) < 0) {
        return;
    }

    if (PyObject_GC_IsTracked(obj)) {
        PyObject_GC_UnTrack(obj);
    }
    if (v16::core::has_managed_weakrefs(obj)) {
        PyObject_ClearWeakRefs(obj);
    }

    PyDictObject* md = v16::core::take_managed_dict(obj);

    PyObject* old_objs[abi::SWAR_MAX_SLOTS];
    uint32_t old_cnt = 0u;
    abi::SwarHeader* hdr = swar_header(obj);
    if ((hdr->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) != 0u) {
        if (const SwarShapeDescriptor* shape = lookup_shape(Py_TYPE(obj))) {
            untrack_live_inline(obj, shape);
        }
        collect_inline_pyobjs(
            swar_raw_slots_const(obj), swar_slot_tags(obj), hdr->num_slots, old_objs, old_cnt);
        swar_set_slot_tags(obj, 0ULL);
        hdr->fast_gate = 0u;
        clear_inline_active_release(hdr);
    }

    // Re-fetch `tp` in case `__del__` mutated `obj.__class__`
    tp = Py_TYPE(obj);
    tp->tp_free(obj);
    Py_DECREF(tp);

    Py_XDECREF(md);
    for (uint32_t k = 0; k < old_cnt; ++k) {
        Py_DECREF(old_objs[k]);
    }
}

// ----------------------------------------------------------------------------
// Hooked CPython Type Slots & Descriptors
// ----------------------------------------------------------------------------
PyObject* v16_swar_alloc(PyTypeObject* tp, Py_ssize_t nitems) {
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!shape || tp != shape->exact_type || nitems != 0 ||
        shape->demoted.load(std::memory_order_acquire) ||
        tp->tp_getattro != &v16_swar_getattro || tp->tp_setattro != &v16_swar_setattro) {
        const SwarShapeDescriptor* base = shape ? shape : lookup_shape_or_base(tp);
        return (base && base->orig_alloc) ? base->orig_alloc(tp, nitems)
                                          : PyType_GenericAlloc(tp, nitems);
    }

#if defined(Py_GIL_DISABLED)
    // 3.15t: allocate through CPython's mimalloc GC heap, then dynamically verify inline capacity!
    PyObject* self = shape->orig_alloc ? shape->orig_alloc(tp, 0) : PyType_GenericAlloc(tp, 0);
    if (!self) return nullptr;
    if (!v16::core::can_init_swar_inline_315t(tp, shape->num_slots)) {
        // Dynamically cleared INLINE_VALUES or undersized shared keys -> stay safe stock instance!
        return self;
    }
    const size_t swar_bytes = 16u + static_cast<size_t>(shape->num_slots) * sizeof(uint64_t);
    std::memset(reinterpret_cast<char*>(self) + abi::PYOBJECT_SIZE, 0, swar_bytes);
    abi::SwarHeader* hdr = swar_header(self);
    hdr->num_slots = shape->num_slots;
    hdr->swar_flags = abi::SWAR_FLAG_INLINE_ACTIVE; // NOT DCT8_MANUAL on 3.15t!
    hdr->dv_embedded = abi::SWAR_EMBEDDED_MAGIC;
    hdr->dv_valid = 0u;
    hdr->fast_gate = shape->shape_id;
#else
    // GIL 3.15: single unified 48B prefix + 8B SwarHeader + 8B slot_tags + N*8B raw_slots.
    const size_t total_bytes =
        static_cast<size_t>(abi::SWAR_RAW_SLOTS_OFFSET) +
        static_cast<size_t>(shape->num_slots) * sizeof(uint64_t);
    void* raw = PyObject_Malloc(total_bytes);
    if (!raw) return PyErr_NoMemory();
    std::memset(raw, 0, total_bytes);
    auto* self = reinterpret_cast<PyObject*>(static_cast<char*>(raw) + abi::PREHEADER_BYTES);
    PyObject_Init(self, tp);
    Py_INCREF(tp); // Heap-type instance owns a strong reference to `tp`

    abi::SwarHeader* hdr = swar_header(self);
    hdr->num_slots = shape->num_slots;
    hdr->swar_flags =
        static_cast<uint8_t>(abi::SWAR_FLAG_INLINE_ACTIVE | abi::SWAR_FLAG_DCT8_MANUAL);
    hdr->dv_embedded = abi::SWAR_EMBEDDED_MAGIC;
    hdr->dv_valid = 0u;
    hdr->fast_gate = shape->shape_id;

    // Pure-scalar-only untracked birth: NEVER skip GC tracking if any slot can hold GC objects!
    if (!shape->pure_scalar_only.load(std::memory_order_acquire)) {
        PyObject_GC_Track(self);
    }
#endif

    // Register in shape's live inline set; if a concurrent demotion raced, materialize immediately!
    bool raced_demote = false;
    {
        std::lock_guard<std::mutex> lk(shape->live_tracker->mu);
        if (shape->demoted.load(std::memory_order_acquire)) {
            raced_demote = true;
        } else {
            shape->live_tracker->inline_objs.insert(self);
        }
    }
    if (__builtin_expect(raced_demote, 0)) {
        if (!ensure_materialized(self, shape)) {
            Py_DECREF(self);
            return nullptr;
        }
    }
    return self;
}

void v16_swar_free(void* self_raw) {
    if (!self_raw) return;
    auto* self = static_cast<PyObject*>(self_raw);
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (shape) {
        const abi::SwarHeader* hdr = swar_header_const(self);
        if (hdr->dv_embedded == abi::SWAR_EMBEDDED_MAGIC && hdr->dv_valid == 0u &&
            (hdr->swar_flags & abi::SWAR_FLAG_DCT8_MANUAL) != 0u) {
            PyObject_Free(reinterpret_cast<char*>(self) - abi::PREHEADER_BYTES);
            return;
        }
        if (shape->orig_free) {
            shape->orig_free(self_raw);
            return;
        }
    }
    PyObject_GC_Del(self_raw);
}

void v16_swar_dealloc(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!shape) {
        // Subclass `Sub(C)`: `Sub`'s `subtype_dealloc` already finalized & cleared Sub's
        // dict/weakrefs/GC and invoked `C->tp_dealloc` as `basedealloc`. Finish via `object`.
        PyBaseObject_Type.tp_dealloc(self);
        return;
    }
    if (!is_swar_instance(self, shape)) {
        // Pre-existing stock instance of `C`: invoke dynamic `__del__` if present, then destroy
        // directly without calling `subtype_dealloc` (which would recurse into `v16_swar_dealloc`).
        if (tp->tp_finalize != nullptr && PyObject_CallFinalizerFromDealloc(self) < 0) {
            return;
        }
        if (PyObject_GC_IsTracked(self)) {
            PyObject_GC_UnTrack(self);
        }
        if (v16::core::has_managed_weakrefs(self)) {
            PyObject_ClearWeakRefs(self);
        }
        PyObject_ClearManagedDict(self);
        tp = Py_TYPE(self);
        tp->tp_free(self);
        Py_DECREF(tp);
        return;
    }

    auto& wl = tls_dealloc_worklist();
    if (wl.active) {
        const size_t prev_len = wl.len;
        wl.push(self);
        if (wl.len > prev_len) return;
        destroy_single_swar_obj(self);
        return;
    }

    wl.active = true;
    destroy_single_swar_obj(self);
    while (PyObject* next = wl.pop()) {
        destroy_single_swar_obj(next);
    }
    wl.release_heap();
    wl.active = false;
}

int v16_swar_traverse(PyObject* self, visitproc visit, void* arg) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!shape) {
        // Subclass `Sub(C)`: `Sub`'s `subtype_traverse` already visited Sub's type, slots, and
        // managed dict before calling `base->tp_traverse`; `C` inherits directly from `object`.
        return 0;
    }
    if (!is_swar_instance(self, shape)) {
        Py_VISIT(tp);
        return PyObject_VisitManagedDict(self, visit, arg);
    }

    Py_VISIT(tp);
    if (PyDictObject* md = v16::core::get_managed_dict(self)) {
        Py_VISIT(md);
    }
    const abi::SwarHeader* hdr = swar_header_const(self);
    if ((hdr->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) != 0u) {
        uint64_t lanes = abi::swar_pyobj_even_bits(swar_slot_tags(self));
        const uint64_t* raw = swar_raw_slots_const(self);
        while (lanes != 0ULL) {
            const uint32_t i = static_cast<uint32_t>(std::countr_zero(lanes)) >> 1u;
            lanes &= (lanes - 1ULL);
            if (i < hdr->num_slots) {
                Py_VISIT(reinterpret_cast<PyObject*>(raw[i]));
            }
        }
    }
    return 0;
}

int v16_swar_clear(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!shape) return 0;
    if (!is_swar_instance(self, shape)) {
        PyObject_ClearManagedDict(self);
        return 0;
    }

    PyDictObject* md = v16::core::take_managed_dict(self);
    PyObject* old_objs[abi::SWAR_MAX_SLOTS];
    uint32_t old_cnt = 0u;
    bool cleared_inline = false;
    with_swar_object_lock(self, [&]() noexcept {
        abi::SwarHeader* hdr = swar_header(self);
        if ((hdr->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) != 0u) {
            uint64_t* raw = swar_raw_slots(self);
            collect_inline_pyobjs(raw, swar_slot_tags(self), hdr->num_slots, old_objs, old_cnt);
            swar_set_slot_tags(self, 0ULL);
            std::memset(raw, 0, static_cast<size_t>(hdr->num_slots) * sizeof(uint64_t));
            hdr->fast_gate = 0u;
            clear_inline_active_release(hdr);
            cleared_inline = true;
        }
        return 0;
    });
    if (cleared_inline) untrack_live_inline(self, shape);

    Py_XDECREF(md);
    for (uint32_t k = 0; k < old_cnt; ++k) {
        Py_DECREF(old_objs[k]);
    }
    return 0;
}

PyObject* v16_swar_getattro(PyObject* self, PyObject* name) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!is_swar_instance(self, shape) || !PyUnicode_Check(name)) {
        const SwarShapeDescriptor* base = shape ? shape : lookup_shape_or_base(tp);
        return (base && base->orig_getattro) ? base->orig_getattro(self, name)
                                             : PyObject_GenericGetAttr(self, name);
    }
    const int32_t slot_idx = shape->find_slot(name);
    if (slot_idx >= 0 && is_class_name_unshadowed(tp, shape)) {
        PyObject* val = nullptr;
        const int rc = read_slot_owned(self, shape, static_cast<uint16_t>(slot_idx), val);
        if (rc > 0) return val;
        if (rc == 0) {
            PyErr_Format(
                PyExc_AttributeError, "'%.100s' object has no attribute '%U'", tp->tp_name, name);
            return nullptr;
        }
        if (!materialize_if_active(self, shape)) return nullptr;
        return PyObject_GenericGetAttr(self, name);
    }

    // Full Python descriptor protocol: data descriptors win over instance attrs!
    PyObject* descr = v16::core::lookup_type_attr_ref(tp, name);
    if (descr && is_data_descriptor(descr)) {
        PyObject* res = Py_TYPE(descr)->tp_descr_get(descr, self, reinterpret_cast<PyObject*>(tp));
        Py_DECREF(descr);
        return res;
    }

    if (slot_idx >= 0) {
        PyObject* val = nullptr;
        const int rc = read_slot_owned(self, shape, static_cast<uint16_t>(slot_idx), val);
        if (rc > 0) {
            Py_XDECREF(descr);
            return val;
        }
        if (rc < 0) {
            const bool mat_ok = materialize_if_active(self, shape);
            Py_XDECREF(descr);
            return mat_ok ? PyObject_GenericGetAttr(self, name) : nullptr;
        }
    } else if (v16::core::get_managed_dict(self) != nullptr) {
        const bool mat_ok = materialize_if_active(self, shape);
        Py_XDECREF(descr);
        return mat_ok ? PyObject_GenericGetAttr(self, name) : nullptr;
    }

    if (descr) {
        if (descrgetfunc f = Py_TYPE(descr)->tp_descr_get) {
            PyObject* res = f(descr, self, reinterpret_cast<PyObject*>(tp));
            Py_DECREF(descr);
            return res;
        }
        return descr;
    }

    PyErr_Format(PyExc_AttributeError, "'%.100s' object has no attribute '%U'", tp->tp_name, name);
    return nullptr;
}

int v16_swar_setattro(PyObject* self, PyObject* name, PyObject* value) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!is_swar_instance(self, shape) || !PyUnicode_Check(name)) {
        const SwarShapeDescriptor* base = shape ? shape : lookup_shape_or_base(tp);
        return (base && base->orig_setattro) ? base->orig_setattro(self, name, value)
                                             : PyObject_GenericSetAttr(self, name, value);
    }

    // Intercept `obj.__class__ = Other`: materialize FIRST so SWAR-to-SWAR reassignment is 100% safe!
    auto& reg = SwarRegistry::instance();
    if (name == reg.str_class || PyUnicode_CompareWithASCIIString(name, "__class__") == 0) {
        if (!materialize_if_active(self, shape)) return -1;
        return PyObject_GenericSetAttr(self, name, value);
    }

    const int32_t slot_idx = shape->find_slot(name);
    if (slot_idx >= 0 && is_class_name_unshadowed(tp, shape)) {
        const int rc =
            (value == nullptr)
                ? delete_swar_slot(self, tp, shape, static_cast<uint16_t>(slot_idx), name)
                : write_slot_obj(self, shape, static_cast<uint16_t>(slot_idx), value);
        if (rc > 0) return 0;
        if (rc == 0) return -1;
        if (!materialize_if_active(self, shape)) return -1;
        return PyObject_GenericSetAttr(self, name, value);
    }

    // Check data descriptor on MRO first (covers `__dict__`, `@property.setter`, etc.)
    if (PyObject* descr = v16::core::lookup_type_attr_ref(tp, name)) {
        descrsetfunc f = Py_TYPE(descr)->tp_descr_set;
        if (f) {
            const int res = f(descr, self, value);
            Py_DECREF(descr);
            return res;
        }
        Py_DECREF(descr);
    }

    if (slot_idx >= 0) {
        const int rc =
            (value == nullptr)
                ? delete_swar_slot(self, tp, shape, static_cast<uint16_t>(slot_idx), name)
                : write_slot_obj(self, shape, static_cast<uint16_t>(slot_idx), value);
        if (rc > 0) return 0;
        if (rc == 0) return -1;
    }

    // Dynamic attribute outside the SWAR shape (or dirty/materialized): materialize then delegate.
    if (!materialize_if_active(self, shape)) return -1;
    return PyObject_GenericSetAttr(self, name, value);
}

PyObject* v16_swar_dict_get(PyObject* self, void* closure) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!is_swar_instance(self, shape)) {
        return PyObject_GenericGetDict(self, closure);
    }
    PyDictObject* md = ensure_materialized(self, shape);
    if (!md) return nullptr;
    return Py_NewRef(reinterpret_cast<PyObject*>(md));
}

int v16_swar_dict_set(PyObject* self, PyObject* value, void* closure) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!is_swar_instance(self, shape)) {
        return PyObject_GenericSetDict(self, value, closure);
    }
    if (value == nullptr) {
        PyErr_SetString(PyExc_TypeError, "cannot delete __dict__");
        return -1;
    }
    if (!PyDict_Check(value)) {
        PyErr_Format(
            PyExc_TypeError, "__dict__ must be set to a dictionary, not a '%.200s'",
            Py_TYPE(value)->tp_name);
        return -1;
    }
    if (!materialize_if_active(self, shape)) return -1;
    return PyObject_GenericSetDict(self, value, closure);
}

PyObject* v16_swar_getstate(PyObject* self, PyObject*) {
    PyTypeObject* tp = Py_TYPE(self);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (is_swar_instance(self, shape) && !materialize_if_active(self, shape)) {
        return nullptr;
    }
    ensure_registry_helpers_init();
    PyObject* base_gs = SwarRegistry::instance().base_getstate_fn;
    if (!base_gs) {
        PyErr_SetString(PyExc_RuntimeError, "object.__getstate__ unavailable");
        return nullptr;
    }
    return PyObject_CallOneArg(base_gs, self);
}

} // namespace

// ----------------------------------------------------------------------------
// Public API Implementations
// ----------------------------------------------------------------------------
SwarShapeDescriptor::SwarShapeDescriptor() noexcept
    : live_tracker(std::make_unique<SwarLiveTracker>()) {}

SwarShapeDescriptor::~SwarShapeDescriptor() noexcept {
    if (Py_IsInitialized() && !Py_IsFinalizing()) {
        PyObject* saved_exc = PyErr_GetRaisedException();
        for (uint8_t i = 0; i < num_slots; ++i) {
            Py_XDECREF(slot_names[i]);
            slot_names[i] = nullptr;
        }
        Py_XDECREF(type_weakref);
        type_weakref = nullptr;
        PyErr_SetRaisedException(saved_exc);
    }
}

int32_t SwarShapeDescriptor::find_slot(PyObject* name) const noexcept {
    if (!name) return -1;
    for (uint8_t i = 0; i < num_slots; ++i) {
        if (slot_names[i] == name) return static_cast<int32_t>(i);
    }
    if (PyUnicode_Check(name)) {
        for (uint8_t i = 0; i < num_slots; ++i) {
            if (PyUnicode_Compare(slot_names[i], name) == 0) {
                return static_cast<int32_t>(i);
            }
        }
        PyErr_Clear();
    }
    return -1;
}

const SwarShapeDescriptor* lookup_shape(PyTypeObject* tp) noexcept {
    // 1-instruction fast reject for every non-SWAR type!
    if (!tp || tp->tp_free != &v16_swar_free) return nullptr;
    auto& reg = SwarRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.shapes.find(tp);
    return (it != reg.shapes.end()) ? it->second.get() : nullptr;
}

std::shared_ptr<const SwarShapeDescriptor> lookup_shape_shared(PyTypeObject* tp) noexcept {
    if (!tp || tp->tp_free != &v16_swar_free) return {};
    auto& reg = SwarRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.shapes.find(tp);
    return (it != reg.shapes.end()) ? it->second : std::shared_ptr<const SwarShapeDescriptor>{};
}

bool has_swar_getattro(PyTypeObject* tp) noexcept {
    if (!tp || tp->tp_getattro != &v16_swar_getattro) return false;
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    return shape != nullptr && !shape->demoted.load(std::memory_order_acquire);
}

bool has_swar_setattro(PyTypeObject* tp) noexcept {
    if (!tp || tp->tp_setattro != &v16_swar_setattro) return false;
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    return shape != nullptr && !shape->demoted.load(std::memory_order_acquire);
}

bool is_swar_instance(const PyObject* self, const SwarShapeDescriptor* shape) noexcept {
    if (!self || !shape || Py_TYPE(self) != shape->exact_type) return false;
    const abi::SwarHeader* hdr = swar_header_const(self);
    return hdr->dv_embedded == abi::SWAR_EMBEDDED_MAGIC && hdr->dv_valid == 0u;
}

bool is_shape_unshadowed(PyTypeObject* tp, const SwarShapeDescriptor* shape) noexcept {
    return is_class_name_unshadowed(tp, shape);
}

bool register_type_with_slots(
    PyTypeObject* tp, PyObject* const* slot_names, uint8_t num_slots,
    bool pure_scalar_hint) noexcept {
    if (!tp || !slot_names || num_slots < 1u || num_slots > abi::SWAR_MAX_SLOTS) return false;
    if (lookup_shape(tp) != nullptr) return true;

    // Admission invariants (v2 locked spec):
    if (Py_TYPE(tp) != &PyType_Type) return false;
    const unsigned long req_flags =
        Py_TPFLAGS_HEAPTYPE | Py_TPFLAGS_MANAGED_DICT | Py_TPFLAGS_MANAGED_WEAKREF |
        Py_TPFLAGS_INLINE_VALUES | Py_TPFLAGS_HAVE_GC;
    if ((tp->tp_flags & req_flags) != req_flags) return false;
    if (tp->tp_base != &PyBaseObject_Type) return false;
    if (tp->tp_basicsize != static_cast<Py_ssize_t>(sizeof(PyObject)) || tp->tp_itemsize != 0) {
        return false;
    }
    if (tp->tp_del != nullptr || tp->tp_finalize != nullptr) return false;
    if (tp->tp_new != PyBaseObject_Type.tp_new) return false;
    if (tp->tp_alloc != &PyType_GenericAlloc || tp->tp_free != &PyObject_GC_Del) return false;
    if (tp->tp_getattro != &PyObject_GenericGetAttr ||
        tp->tp_setattro != &PyObject_GenericSetAttr) {
        return false;
    }
    if (!v16::core::has_default_swar_descriptors(tp)) return false;

    // Validate unique unicode slot names (forbid dunder slots like "__dict__" / "__class__").
    PyObject* interned[abi::SWAR_MAX_SLOTS]{};
    for (uint8_t i = 0; i < num_slots; ++i) {
        PyObject* nm = slot_names[i];
        if (!nm || !PyUnicode_CheckExact(nm) ||
            PyUnicode_CompareWithASCIIString(nm, "__dict__") == 0 ||
            PyUnicode_CompareWithASCIIString(nm, "__class__") == 0 ||
            PyUnicode_CompareWithASCIIString(nm, "__getstate__") == 0) {
            for (uint8_t k = 0; k < i; ++k) Py_DECREF(interned[k]);
            return false;
        }
        PyObject* ik = Py_NewRef(nm);
        PyUnicode_InternInPlace(&ik);
        for (uint8_t j = 0; j < i; ++j) {
            if (interned[j] == ik) {
                Py_DECREF(ik);
                for (uint8_t k = 0; k < i; ++k) Py_DECREF(interned[k]);
                return false;
            }
        }
        interned[i] = ik;
    }

    ensure_registry_helpers_init();
    auto& reg = SwarRegistry::instance();
    if (!reg.type_dead_cb || !reg.base_getstate_fn || !reg.str_getattr || !reg.str_getattribute ||
        !reg.str_setattr || !reg.str_delattr || !reg.str_dict || !reg.str_getstate ||
        !reg.str_reduce || !reg.str_reduce_ex || reg.dict_watcher_id < 0) {
        for (uint8_t i = 0; i < num_slots; ++i) Py_DECREF(interned[i]);
        return false;
    }

    PyObject* wr = PyWeakref_NewRef(reinterpret_cast<PyObject*>(tp), reg.type_dead_cb);
    if (!wr) {
        PyErr_Clear();
        for (uint8_t i = 0; i < num_slots; ++i) Py_DECREF(interned[i]);
        return false;
    }

    // Inject BOTH `"__dict__"` PyGetSetDescrObject AND `"__getstate__"` C descriptor into `tp->tp_dict`!
    PyObject* dict_descr = PyDescr_NewGetSet(tp, &SWAR_DICT_GETSET_DEF);
    PyObject* getstate_descr = PyDescr_NewMethod(tp, &SWAR_GETSTATE_METHOD_DEF);
    if (!dict_descr || !getstate_descr) {
        PyErr_Clear();
        Py_XDECREF(dict_descr);
        Py_XDECREF(getstate_descr);
        Py_DECREF(wr);
        for (uint8_t i = 0; i < num_slots; ++i) Py_DECREF(interned[i]);
        return false;
    }

    auto desc = std::make_shared<SwarShapeDescriptor>();
    desc->exact_type = tp;
    desc->num_slots = num_slots;
    desc->pure_scalar_only.store(pure_scalar_hint, std::memory_order_relaxed);
    desc->orig_alloc = tp->tp_alloc;
    desc->orig_free = tp->tp_free;
    desc->orig_getattro = tp->tp_getattro;
    desc->orig_setattro = tp->tp_setattro;
    desc->type_weakref = wr;
    desc->watched_tp_dict = tp->tp_dict;
    for (uint8_t i = 0; i < num_slots; ++i) {
        desc->slot_names[i] = interned[i];
    }

    bool registered = false;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        if (!reg.shapes.contains(tp) && reg.next_shape_id <= SWAR_MAX_SHAPE_ID) {
            desc->shape_id = reg.next_shape_id++;
            if (PyDict_SetItemString(tp->tp_dict, "__dict__", dict_descr) == 0 &&
                PyDict_SetItemString(tp->tp_dict, "__getstate__", getstate_descr) == 0) {
                reg.dict_to_shape.emplace(tp->tp_dict, desc);
                reg.shapes.emplace(tp, std::move(desc));
                reg.weakref_to_type.emplace(wr, tp);
                tp->tp_alloc = &v16_swar_alloc;
                tp->tp_free = &v16_swar_free;
                tp->tp_dealloc = &v16_swar_dealloc;
                tp->tp_traverse = &v16_swar_traverse;
                tp->tp_clear = &v16_swar_clear;
                tp->tp_getattro = &v16_swar_getattro;
                tp->tp_setattro = &v16_swar_setattro;
                registered = true;
            } else {
                PyErr_Clear();
            }
        }
    }

    Py_DECREF(dict_descr);
    Py_DECREF(getstate_descr);
    if (registered) {
        PyType_Modified(tp);
        (void)PyUnstable_Type_AssignVersionTag(tp);
        if (PyDict_Watch(reg.dict_watcher_id, tp->tp_dict) < 0) {
            PyErr_Clear();
        }
        return true;
    }
    // `desc` destructor releases `wr` and `interned[0..num_slots-1]` on failure/duplicate!
    return lookup_shape(tp) != nullptr;
}

bool register_type(PyTypeObject* tp, bool pure_scalar_hint) noexcept {
    if (!tp) return false;
    if (lookup_shape(tp) != nullptr) return true;
    PyObject* names[abi::SWAR_MAX_SLOTS]{};
    const int n =
        v16::core::extract_inline_keys(tp, names, static_cast<int>(abi::SWAR_MAX_SLOTS));
    if (n < 1 || n > static_cast<int>(abi::SWAR_MAX_SLOTS)) return false;
    return register_type_with_slots(tp, names, static_cast<uint8_t>(n), pure_scalar_hint);
}

// ----------------------------------------------------------------------------
// 3-Phase Lock-Separated Materialization (ALL 3 Locked v2 Micro-Fixes!)
// ----------------------------------------------------------------------------
static PyDictObject* ensure_materialized(
    PyObject* self, const SwarShapeDescriptor* shape) noexcept {
    if (!self || !shape) return nullptr;

    uint64_t snap_tags = 0ULL;
    uint64_t snap_slots[abi::SWAR_MAX_SLOTS]{};
    uint8_t n = 0u;

    for (;;) {
        // === Phase 1: Short snapshot (0 allocs, 0 nested locks -> never suspends ob_mutex) ===
        PyDictObject* done_dict = nullptr;
        bool already_done = false;
        Py_BEGIN_CRITICAL_SECTION(self);
        abi::SwarHeader* hdr = swar_header(self);
        if ((hdr->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) == 0u) {
            done_dict = v16::core::get_managed_dict(self);
            already_done = true;
        } else {
            n = hdr->num_slots;
            snap_tags = swar_slot_tags(self);
            std::memcpy(
                snap_slots, swar_raw_slots_const(self), static_cast<size_t>(n) * sizeof(uint64_t));
            incref_inline_pyobjs(snap_slots, snap_tags, n);
        }
        Py_END_CRITICAL_SECTION();
        if (already_done) return ensure_dict_after_clear(self, done_dict);

        // === Phase 2: Lock-free dict build & scalar boxing (0 locks held!) ===
        PyObject* fresh = _PyDict_NewPresized(static_cast<Py_ssize_t>(n));
        bool ok = (fresh != nullptr);
        for (uint8_t i = 0; ok && i < n; ++i) {
            const auto tag = abi::swar_get_tag(snap_tags, i);
            if (tag == abi::SwarTag::Empty) continue;
            PyObject* val = nullptr;
            if (tag == abi::SwarTag::Int64) {
                val = box_i64_canonical(static_cast<int64_t>(snap_slots[i]));
            } else if (tag == abi::SwarTag::Float64) {
                double d = 0.0;
                std::memcpy(&d, &snap_slots[i], sizeof(double));
                val = PyFloat_FromDouble(d);
            } else {
                val = Py_NewRef(reinterpret_cast<PyObject*>(snap_slots[i]));
            }
            if (!val || PyDict_SetItem(fresh, shape->slot_names[i], val) < 0) ok = false;
            Py_XDECREF(val);
        }
        // Release Phase-1 temporary strong refs strictly outside locks
        decref_inline_pyobjs(snap_slots, snap_tags, n);
        if (!ok) {
            Py_XDECREF(fresh);
            return nullptr;
        }

        // === Phase 3: Atomic compare & zero-exception commit (ALL Py_DECREFs outside locks!) ===
        PyObject* old_pyobjs[abi::SWAR_MAX_SLOTS];
        uint32_t old_pyobj_cnt = 0u;
        bool committed = false;
        bool need_retry = false;
        bool need_dirty_merge = false;
        PyDictObject* dirty_ex = nullptr;

        auto snapshot_matches = [&]() noexcept -> bool {
            return swar_slot_tags(self) == snap_tags &&
                   std::memcmp(
                       swar_raw_slots_const(self), snap_slots,
                       static_cast<size_t>(n) * sizeof(uint64_t)) == 0;
        };

        Py_BEGIN_CRITICAL_SECTION(self);
        abi::SwarHeader* hdr2 = swar_header(self);
        PyDictObject* existing = v16::core::get_managed_dict(self);
        if ((hdr2->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) == 0u) {
            done_dict = existing;
        } else if (!snapshot_matches()) {
            need_retry = true;
        } else if (existing == nullptr) {
            uint64_t* raw = swar_raw_slots(self);
            collect_inline_pyobjs(raw, snap_tags, n, old_pyobjs, old_pyobj_cnt);
            swar_set_slot_tags(self, 0ULL);
            std::memset(raw, 0, static_cast<size_t>(n) * sizeof(uint64_t));
            hdr2->fast_gate = 0u;
            // Publish managed_dict BEFORE release-clearing INLINE_ACTIVE so unlocked acquire-readers
            // on ARM64/3.15t always observe the published dict once INLINE_ACTIVE == 0!
            // Micro-fix (iii): ZERO unexported _PyDict_EnablePerThreadRefcounting!
            v16::core::publish_managed_dict(self, reinterpret_cast<PyDictObject*>(fresh));
            clear_inline_active_release(hdr2);
            done_dict = reinterpret_cast<PyDictObject*>(fresh);
            fresh = nullptr; // Ownership transferred to managed_dict
            committed = true;
        } else {
            // Micro-fix (i): Py_INCREF(ex) strictly INSIDE Py_BEGIN_CRITICAL_SECTION(self)!
            dirty_ex = existing;
            Py_INCREF(dirty_ex);
            need_dirty_merge = true;
        }
        Py_END_CRITICAL_SECTION();

        if (need_dirty_merge) {
            bool merge_failed = false;
            Py_BEGIN_CRITICAL_SECTION2(self, reinterpret_cast<PyObject*>(dirty_ex));
            abi::SwarHeader* hdr3 = swar_header(self);
            if ((hdr3->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) == 0u) {
                done_dict = v16::core::get_managed_dict(self);
            } else if (v16::core::get_managed_dict(self) != dirty_ex || !snapshot_matches()) {
                need_retry = true;
            } else if (PyDict_Merge(reinterpret_cast<PyObject*>(dirty_ex), fresh, /*override=*/0) == 0) {
                // Micro-fix (ii): Re-verify ALL invariants after PyDict_Merge (may suspend locks on 3.15t!)
                if ((hdr3->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) != 0u &&
                    v16::core::get_managed_dict(self) == dirty_ex && snapshot_matches()) {
                    uint64_t* raw = swar_raw_slots(self);
                    collect_inline_pyobjs(raw, snap_tags, n, old_pyobjs, old_pyobj_cnt);
                    swar_set_slot_tags(self, 0ULL);
                    std::memset(raw, 0, static_cast<size_t>(n) * sizeof(uint64_t));
                    hdr3->fast_gate = 0u;
                    clear_inline_active_release(hdr3);
                    done_dict = dirty_ex;
                    committed = true;
                } else if ((hdr3->swar_flags & abi::SWAR_FLAG_INLINE_ACTIVE) == 0u) {
                    done_dict = v16::core::get_managed_dict(self);
                } else {
                    need_retry = true;
                }
            } else {
                // Micro-fix (ii): NEVER return inside CRITICAL_SECTION2!
                merge_failed = true;
            }
            Py_END_CRITICAL_SECTION2();
            Py_DECREF(dirty_ex);
            if (merge_failed) {
                Py_XDECREF(fresh);
                return nullptr;
            }
        }

        // === Outside all locks: drop unused fresh dict, decref old PyObj slots, ensure GC tracking ===
        Py_XDECREF(fresh);
        for (uint32_t k = 0; k < old_pyobj_cnt; ++k) {
            Py_DECREF(old_pyobjs[k]);
        }
        if (committed) {
            untrack_live_inline(self, shape);
            if (!PyObject_GC_IsTracked(self)) PyObject_GC_Track(self);
            return done_dict;
        }
        if (!need_retry) return ensure_dict_after_clear(self, done_dict);
    }
}

static int read_slot_owned(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx,
    PyObject*& out_val) noexcept {
    out_val = nullptr;
    if (!self || !shape || slot_idx >= shape->num_slots) return -1;

    struct Snap {
        int status = -1; // -1 = fallback, 0 = empty, 1 = scalar/obj read
        abi::SwarTag tag = abi::SwarTag::Empty;
        uint64_t raw = 0ULL;
    };

    const Snap s = with_swar_object_lock(self, [&]() noexcept -> Snap {
        // GIL dual-gate: BOTH fast_gate == shape_id AND managed_dict == nullptr!
        if (!is_active_gate_locked(self, shape)) return {-1, abi::SwarTag::Empty, 0ULL};
        const auto tag = abi::swar_get_tag(swar_slot_tags(self), slot_idx);
        if (tag == abi::SwarTag::Empty) return {0, abi::SwarTag::Empty, 0ULL};
        const uint64_t raw = swar_raw_slots_const(self)[slot_idx];
        if (tag == abi::SwarTag::PyObj) {
            Py_INCREF(reinterpret_cast<PyObject*>(raw));
        }
        return {1, tag, raw};
    });

    if (s.status <= 0) return s.status;
    if (s.tag == abi::SwarTag::PyObj) {
        out_val = reinterpret_cast<PyObject*>(s.raw);
        return 1;
    }
    if (s.tag == abi::SwarTag::Int64) {
        out_val = box_i64_canonical(static_cast<int64_t>(s.raw));
        return out_val ? 1 : -1;
    }
    double d = 0.0;
    std::memcpy(&d, &s.raw, sizeof(double));
    out_val = PyFloat_FromDouble(d);
    return out_val ? 1 : -1;
}

PyObject* read_slot_for_pic(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx,
    PyObject** fallback_slot, bool& out_miss) noexcept {
    out_miss = false;
    if (!self || !shape || slot_idx >= shape->num_slots) {
        out_miss = true;
        return nullptr;
    }

#if !defined(Py_GIL_DISABLED)
    // GIL dual-gate: BOTH fast_gate == shape_id AND managed_dict == nullptr!
    if (__builtin_expect(is_active_gate_locked(self, shape), 1)) {
        const auto tag = abi::swar_get_tag(swar_slot_tags(self), slot_idx);
        if (tag == abi::SwarTag::PyObj) {
            // Borrowed PyObj hit directly from slot (zero refcount ops!)
            return reinterpret_cast<PyObject*>(swar_raw_slots_const(self)[slot_idx]);
        }
        if (tag == abi::SwarTag::Empty) {
            out_miss = true;
            return nullptr;
        }
        const uint64_t raw = swar_raw_slots_const(self)[slot_idx];
        PyObject* owned = nullptr;
        if (tag == abi::SwarTag::Int64) {
            owned = box_i64_canonical(static_cast<int64_t>(raw));
        } else {
            double d = 0.0;
            std::memcpy(&d, &raw, sizeof(double));
            owned = PyFloat_FromDouble(d);
        }
        if (!owned) return nullptr; // MemoryError
        if (fallback_slot) {
            PyObject* prev = *fallback_slot;
            *fallback_slot = owned;
            Py_XDECREF(prev);
            return owned;
        }
        out_miss = true;
        Py_DECREF(owned);
        return nullptr;
    }
    out_miss = true;
    return nullptr;
#else
    PyObject* owned = nullptr;
    const int rc = read_slot_owned(self, shape, slot_idx, owned);
    if (rc <= 0 || !owned) {
        out_miss = true;
        return nullptr;
    }
    if (fallback_slot) {
        PyObject* prev = *fallback_slot;
        *fallback_slot = owned;
        Py_XDECREF(prev);
        return owned;
    }
    out_miss = true;
    Py_DECREF(owned);
    return nullptr;
#endif
}

int write_slot_obj(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, PyObject* val) noexcept {
    if (!self || !shape || !val || slot_idx >= shape->num_slots) return -1;

    abi::SwarTag new_tag = abi::SwarTag::PyObj;
    uint64_t new_raw = 0ULL;
    bool new_is_gc = false;

    if (PyFloat_CheckExact(val)) {
        new_tag = abi::SwarTag::Float64;
        const double d = PyFloat_AS_DOUBLE(val);
        std::memcpy(&new_raw, &d, sizeof(double));
    } else if (PyLong_CheckExact(val) && !PyBool_Check(val)) {
        int ovf = 0;
        const long long iv = PyLong_AsLongLongAndOverflow(val, &ovf);
        if (ovf == 0 && !(iv == -1 && PyErr_Occurred())) {
            new_tag = abi::SwarTag::Int64;
            new_raw = static_cast<uint64_t>(static_cast<int64_t>(iv));
        } else {
            PyErr_Clear();
            new_raw = reinterpret_cast<uint64_t>(val);
        }
    } else {
        new_raw = reinterpret_cast<uint64_t>(val);
        new_is_gc = (PyObject_IS_GC(val) != 0);
    }

    if (new_tag == abi::SwarTag::PyObj) Py_INCREF(val);

    PyObject* old_obj = nullptr;
    const int rc = write_swar_slot_tagged(self, shape, slot_idx, new_tag, new_raw, old_obj);
    if (rc < 0) {
        if (new_tag == abi::SwarTag::PyObj) Py_DECREF(val);
        return -1;
    }

    // Strictly outside lock: drop old PyObj ref and uphold GC tracking invariant!
    Py_XDECREF(old_obj);
    if (new_is_gc) {
        shape->pure_scalar_only.store(false, std::memory_order_release);
        if (!PyObject_GC_IsTracked(self)) PyObject_GC_Track(self);
    }
    return 1;
}

int write_slot_f64(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, double val) noexcept {
    if (!self || !shape || slot_idx >= shape->num_slots) return -1;
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &val, sizeof(double));
    PyObject* old_obj = nullptr;
    const int rc = write_swar_slot_tagged(self, shape, slot_idx, abi::SwarTag::Float64, bits, old_obj);
    Py_XDECREF(old_obj);
    return rc;
}

int write_slot_i64(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, int64_t val) noexcept {
    if (!self || !shape || slot_idx >= shape->num_slots) return -1;
    PyObject* old_obj = nullptr;
    const int rc = write_swar_slot_tagged(
        self, shape, slot_idx, abi::SwarTag::Int64, static_cast<uint64_t>(val), old_obj);
    Py_XDECREF(old_obj);
    return rc;
}

bool instance_slot_unshadowed(
    PyObject* self, const SwarShapeDescriptor* shape, int32_t slot_idx) noexcept {
    if (!self || !shape) return false;
    return with_swar_object_lock(self, [&]() noexcept -> bool {
        if (!is_active_gate_locked(self, shape)) return false;
        if (slot_idx < 0) return true;
        return abi::swar_get_tag(swar_slot_tags(self), static_cast<uint32_t>(slot_idx)) ==
               abi::SwarTag::Empty;
    });
}

SwarInspectInfo inspect_object(PyObject* obj) noexcept {
    SwarInspectInfo out{};
    if (!obj) return out;
    PyTypeObject* tp = Py_TYPE(obj);
    const SwarShapeDescriptor* shape = lookup_shape(tp);
    if (!shape) return out;
    out.is_swar_type = true;
    out.shape_id = shape->shape_id;
    out.gc_tracked = (PyObject_GC_IsTracked(obj) != 0);
    out.has_managed_dict = (v16::core::get_managed_dict(obj) != nullptr);
    const abi::SwarHeader* hdr = swar_header_const(obj);
    out.dv_embedded = hdr->dv_embedded;
    out.dv_valid = hdr->dv_valid;
    if (hdr->dv_embedded == abi::SWAR_EMBEDDED_MAGIC && hdr->dv_valid == 0u) {
        out.is_swar_instance = true;
        out.num_slots = hdr->num_slots;
        out.inline_active = is_inline_active_acquire(obj);
        out.dct8_manual = (hdr->swar_flags & abi::SWAR_FLAG_DCT8_MANUAL) != 0u;
        out.fast_gate = hdr->fast_gate;
        out.slot_tags = swar_slot_tags(obj);
    }
    return out;
}

} // namespace v16::swar
