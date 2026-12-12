// SPDX-License-Identifier: MIT
#include "manifest.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "compat.hpp"

namespace v16::py {
namespace {

// The ABI carries an owned or pinned PyObject pointer in a 64-bit slot.
void incref_cabi(uint64_t raw_obj) noexcept { Py_INCREF(reinterpret_cast<PyObject*>(raw_obj)); }
void decref_cabi(uint64_t raw_obj) noexcept { Py_DECREF(reinterpret_cast<PyObject*>(raw_obj)); }
void V16_PRESERVE_MOST incref_pmost(uint64_t raw_obj) noexcept { incref_cabi(raw_obj); }

uint32_t V16_PRESERVE_MOST decref_pmost(uint64_t raw_obj) noexcept {
    auto* obj = reinterpret_cast<PyObject*>(raw_obj);
    if (is_immortal_obj(obj)) return 0u;
#if defined(Py_DEBUG) || defined(Py_REF_DEBUG)
    return 1u;
#elif defined(Py_GIL_DISABLED)
    const auto tid = _Py_atomic_load_uintptr_relaxed(&obj->ob_tid);
    if (tid == _Py_ThreadId()) {
        const auto local = _Py_atomic_load_uint32_relaxed(&obj->ob_ref_local);
        if (local <= 1) return 1u;
        _Py_atomic_store_uint32_relaxed(&obj->ob_ref_local, local - 1);
        return 0u;
    }
    // Even a non-final foreign Py_DECREF can drain the owner's BRC queue.
    if (tid != 0) return 1u;
    auto shared = _Py_atomic_load_ssize_relaxed(&obj->ob_ref_shared);
    while ((shared & _Py_REF_SHARED_FLAG_MASK) == _Py_REF_MERGED
           && shared >= _Py_REF_SHARED(2, _Py_REF_MERGED)) {
        const auto next = shared - (1 << _Py_REF_SHARED_SHIFT);
        if (_Py_atomic_compare_exchange_ssize(&obj->ob_ref_shared, &shared, next)) return 0u;
    }
    return 1u;
#else
    if (obj->ob_refcnt <= 1) return 1u;
    --obj->ob_refcnt;
    return 0u;
#endif
}

bool matches_layout(const v16_int_layout_desc& desc, PyObject* obj, long long val) noexcept {
    // Read at the offsets the generated code will use. Zero has no initialized digits.
    const auto* base = reinterpret_cast<const std::byte*>(obj);
    uintptr_t   tag;
    std::memcpy(&tag, base + desc.lv_tag_offset, sizeof(tag));
    const auto     bits      = static_cast<uint64_t>(val);
    auto           magnitude = val < 0 ? 0 - bits : bits;
    const auto     count = (std::bit_width(magnitude) + desc.digit_shift - 1) / desc.digit_shift;
    const unsigned sign  = val < 0 ? 2 : val == 0 ? 1 : 0;
    if ((tag & desc.sign_mask) != sign
        || (tag >> desc.non_size_bits) != static_cast<uintptr_t>(count))
        return false;
    for (int i = 0; i < count; ++i) {
        digit limb;
        std::memcpy(&limb, base + desc.ob_digit0_offset + i * sizeof(digit), sizeof(limb));
        if (limb != (magnitude & PyLong_MASK)) return false;
        magnitude >>= desc.digit_shift;
    }
    return true;
}

// Six payload bits per byte, most significant group first. Bit 7 marks entry starts.
bool read_varint(const unsigned char*& p, const unsigned char* end, uint32_t& val, bool start) {
    val = 0;
    for (;;) {
        if (p == end || val > (UINT32_MAX >> 6)) return false;
        const auto byte = *p++;
        if (((byte & 0x80) != 0) != start) return false;
        start = false;
        val   = (val << 6) | (byte & 0x3f);
        if (!(byte & 0x40)) return true;
        if (!val) return false;   // Noncanonical leading zero group.
    }
}

}   // namespace

const v16_rc_contract& host_rc_contract() noexcept {
    static constexpr auto contract = [] {
        v16_rc_contract rc{};
#ifdef Py_GIL_DISABLED
        rc.is_free_threaded = 1;
#elif !defined(Py_DEBUG) && !defined(Py_REF_DEBUG)
        rc.inline_binding = V16_BIND_INLINE_OFFSET;
        rc.refcnt_offset  = offsetof(PyObject, ob_refcnt);
        rc.refcnt_width   = sizeof(PyObject::ob_refcnt);
        // The high bit of the low 32 bits marks immortals on 64-bit GIL builds.
        rc.immortal_bit_check = UINT32_C(1) << 31;
#endif
        rc.incref_pmost = incref_pmost;
        rc.decref_pmost = decref_pmost;
        rc.incref_cabi  = incref_cabi;
        rc.decref_cabi  = decref_cabi;
        return rc;
    }();
    return contract;
}

v16_int_layout_desc probe_int_layout_desc() noexcept {
    v16_int_layout_desc desc{
        offsetof(PyLongObject, long_value.lv_tag),
        offsetof(PyLongObject, long_value.ob_digit),
        _PyLong_NON_SIZE_BITS,
        _PyLong_SIGN_MASK,
        PyLong_SHIFT,
        0
    };
    if (desc.non_size_bits != 3 || desc.sign_mask != 3) return desc;
    for (auto val : {0LL, 1LL, -1LL, (1LL << 30) - 1, -(1LL << 30), 1LL << 45, -(1LL << 45)}) {
        auto* obj = PyLong_FromLongLong(val);
        if (!obj) return desc;
        const bool matches = matches_layout(desc, obj, val);
        Py_DECREF(obj);
        if (!matches) return desc;
    }
    desc.enabled = 1;
    return desc;
}

bool decode_exception_table(PyCodeObject* code, std::vector<v16_exc_range>& out) {
    auto* table = code->co_exceptiontable;
    if (!PyBytes_Check(table)) return false;
    auto*       p     = reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(table));
    const auto* end   = p + PyBytes_GET_SIZE(table);
    const auto  units = Py_SIZE(code);

    std::vector<v16_exc_range> ranges;
    while (p != end) {
        uint32_t start, length, target, flags;
        if (!read_varint(p, end, start, true) || !read_varint(p, end, length, false)
            || !read_varint(p, end, target, false) || !read_varint(p, end, flags, false))
            return false;
        const auto depth = flags >> 1;
        const auto lasti = static_cast<uint8_t>(flags & 1);
        if (!length || start > UINT32_MAX / 2 || length > UINT32_MAX / 2 - start
            || start + length > units || target >= units || target > UINT32_MAX / 2
            || depth > UINT16_MAX || depth + lasti + 1 > static_cast<uint32_t>(code->co_stacksize))
            return false;
        if (!ranges.empty() && 2 * start < ranges.back().start_bc_offset) return false;
        ranges.push_back(
            {2 * start, 2 * (start + length), 2 * target, static_cast<uint16_t>(depth), lasti, 0}
        );
    }
    out.swap(ranges);
    return true;
}

}   // namespace v16::py
