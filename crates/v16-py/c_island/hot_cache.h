// SPDX-License-Identifier: MIT
#ifndef V16_HOT_CACHE_H
#define V16_HOT_CACHE_H

// Version-independent C11 direct-mapped L1 hot dispatch table.
//
// Keeps the 16 KiB 256 x 64B slot array zero-initialized in .bss while pairing it
// with a monotonic non-zero epoch scalar (starts at 1u; wraparound clears slots).
// Supports both O(1) global epoch invalidation and per-function slot eviction, with
// zero Python or pycore_* header dependencies. Callers must keep referenced native
// code and counter allocations alive until their slot is evicted or bumped.

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define V16_HOT_SLOTS 256u

#if defined(__GNUC__) || defined(__clang__)
#define V16_HOT_INLINE static inline __attribute__((always_inline))
#else
#define V16_HOT_INLINE static inline
#endif

typedef int32_t (*V16HotEntry)(const uint64_t *args, const void *rt, uint64_t *out);

typedef struct V16HotSlot {
    uint64_t           epoch;
    uintptr_t          func_key;
    V16HotEntry        entry;
    _Atomic(uint64_t) *counters;
    uint64_t           sig_bits;
    uint16_t           ret_tags;
    uint8_t            arity;
    uint8_t            ret_arity;
    uint8_t            has_safepoint;
    uint8_t            _padding[19];
} V16HotSlot;

_Static_assert(sizeof(V16HotSlot) == 64, "V16HotSlot must fit one 64B cache line");

V16_HOT_INLINE size_t v16_hot_slot_idx(uintptr_t key, uint64_t sig, uint8_t arity) {
    uint64_t h = sig ^ (sig >> 32);
    return ((key >> 6) ^ (key >> 14) ^ (size_t)h ^ (size_t)(h >> 16) ^ ((size_t)arity << 3))
           & (V16_HOT_SLOTS - 1u);
}

// Requires `epoch >= 1u` so zero-initialized .bss slots (`s->epoch == 0u`) never match.
V16_HOT_INLINE const V16HotSlot *v16_hot_cache_lookup(
    const V16HotSlot *slots, uint64_t epoch, uintptr_t key, uint64_t sig, uint8_t arity
) {
    const V16HotSlot *s = &slots[v16_hot_slot_idx(key, sig, arity)];
    return (s->epoch == epoch && s->func_key == key && s->arity == arity && s->sig_bits == sig)
               ? s
               : NULL;
}

static inline void v16_hot_cache_bump(V16HotSlot *slots, uint64_t *epoch) {
    if (++(*epoch) == 0u) {
        memset(slots, 0, V16_HOT_SLOTS * sizeof(V16HotSlot));
        *epoch = 1u;
    }
}

static inline void v16_hot_cache_evict(V16HotSlot *slots, uint64_t epoch, uintptr_t key) {
    for (size_t i = 0u; i < V16_HOT_SLOTS; ++i) {
        if (slots[i].epoch == epoch && slots[i].func_key == key) {
            slots[i].epoch = 0u;
        }
    }
}

static inline uint32_t v16_hot_cache_count(const V16HotSlot *slots, uint64_t epoch, uintptr_t key) {
    uint32_t n = 0u;
    for (size_t i = 0u; i < V16_HOT_SLOTS; ++i) {
        if (slots[i].epoch == epoch && slots[i].func_key == key) {
            ++n;
        }
    }
    return n;
}

static inline void v16_hot_cache_put(V16HotSlot *slots, uint64_t epoch, V16HotSlot slot) {
    slot.epoch = epoch;
    slots[v16_hot_slot_idx(slot.func_key, slot.sig_bits, slot.arity)] = slot;
}

#endif // V16_HOT_CACHE_H
