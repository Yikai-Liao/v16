// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "external_span.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace v16 {

// Standard Apache Arrow C Data & C Stream ABI (zero libarrow dependency).
struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    ArrowSchema** children;
    ArrowSchema* dictionary;
    void (*release)(ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    ArrowArray** children;
    ArrowArray* dictionary;
    void (*release)(ArrowArray*);
    void* private_data;
};

struct ArrowArrayStream {
    int (*get_schema)(ArrowArrayStream*, ArrowSchema* out);
    int (*get_next)(ArrowArrayStream*, ArrowArray* out);
    const char* (*get_last_error)(ArrowArrayStream*);
    void (*release)(ArrowArrayStream*);
    void* private_data;
};

struct ArrowStreamHandle {
    PyObject* stream_cap = nullptr;
    ArrowArrayStream* stream = nullptr;
    ArrowSchema stream_schema{};
    ArrowArray batch{};
    uint32_t req_flags = 0u;
    bool released = false;

    void teardown() noexcept {
        if (released) return;
        released = true;
        if (batch.release) {
            batch.release(&batch);
            batch.release = nullptr;
        }
        if (stream_schema.release) {
            stream_schema.release(&stream_schema);
            stream_schema.release = nullptr;
        }
        if (stream_cap) {
            Py_DECREF(stream_cap);
            stream_cap = nullptr;
        }
        stream = nullptr;
    }

    ~ArrowStreamHandle() noexcept { teardown(); }
};

namespace {

using v16::substrate::ExternalSpanView;
using v16::substrate::SPAN_FLAG_ARROW;
using v16::substrate::SPAN_FLAG_CONTIGUOUS;
using v16::substrate::SPAN_FLAG_NONE;
using v16::substrate::SPAN_FLAG_STRUCT_CHILD;
using v16::substrate::SPAN_FLAG_WRITABLE;
using v16::substrate::SPAN_REQ_CONTIGUOUS_1D;
using v16::substrate::SPAN_REQ_REJECT_NULLS;
using v16::substrate::SPAN_REQ_WRITABLE;
using v16::substrate::SpanDType;
using v16::substrate::span_dtype_elem_bytes;

inline constexpr size_t INLINE_TICKET_CAPACITY = 8u;

enum class TicketKind : uint8_t {
    None = 0,
    Pep3118,
    ArrowCapsules,
    ArrowStream,
    CustomProtocol,
};

struct SpanTicket {
    TicketKind kind = TicketKind::None;
    ExternalSpanView view{};
    Py_buffer py_buf{};
    PyObject* cap_a = nullptr;
    PyObject* cap_b = nullptr;
    const V16SpanProtocolV1* proto = nullptr;
    void* proto_token = nullptr;
    std::unique_ptr<ArrowStreamHandle> stream_handle;

    void release() noexcept {
        switch (kind) {
            case TicketKind::None: break;
            case TicketKind::Pep3118:
                PyBuffer_Release(&py_buf);
                break;
            case TicketKind::ArrowCapsules:
                // PyCapsule destructors own ArrowArray::release and ArrowSchema::release!
                Py_XDECREF(cap_b);
                Py_XDECREF(cap_a);
                cap_a = nullptr;
                cap_b = nullptr;
                break;
            case TicketKind::ArrowStream:
                if (stream_handle) {
                    stream_handle->teardown();
                    stream_handle.reset();
                }
                break;
            case TicketKind::CustomProtocol:
                if (proto && proto->release_span) {
                    proto->release_span(cap_a, proto_token);
                }
                Py_XDECREF(cap_a);
                Py_XDECREF(cap_b);
                cap_a = nullptr;
                cap_b = nullptr;
                proto = nullptr;
                proto_token = nullptr;
                break;
        }
        kind = TicketKind::None;
        view = ExternalSpanView{};
    }
};

class TlsSpanNursery {
public:
    TlsSpanNursery() noexcept = default;
    ~TlsSpanNursery() noexcept {
        if (Py_IsInitialized() && !Py_IsFinalizing()) {
            unwind_to(0u);
        }
    }

    [[nodiscard]] uint64_t depth() const noexcept { return count_; }

    [[nodiscard]] SpanTicket* push_slot() noexcept {
        if (count_ < INLINE_TICKET_CAPACITY) {
            SpanTicket& slot = inline_[count_++];
            slot = SpanTicket{};
            return &slot;
        }
        try {
            overflow_.emplace_back();
            ++count_;
            return &overflow_.back();
        } catch (...) {
            return nullptr;
        }
    }

    void pop_one_uninitialized() noexcept {
        if (count_ == 0u) return;
        --count_;
        if (count_ >= INLINE_TICKET_CAPACITY && !overflow_.empty()) {
            overflow_.pop_back();
        }
    }

    void unwind_to(uint64_t mark) noexcept {
        if (mark >= count_) return;
        // ABI Fix #6: preserve in-flight Python exception across all release callbacks!
        PyObject* saved_exc = PyErr_GetRaisedException();
        while (count_ > mark) {
            --count_;
            if (count_ >= INLINE_TICKET_CAPACITY) {
                overflow_.back().release();
                overflow_.pop_back();
            } else {
                inline_[count_].release();
            }
        }
        PyErr_SetRaisedException(saved_exc);
    }

private:
    SpanTicket inline_[INLINE_TICKET_CAPACITY]{};
    std::vector<SpanTicket> overflow_;
    uint64_t count_ = 0u;
};

TlsSpanNursery& tls_span_nursery() noexcept {
    thread_local TlsSpanNursery nursery;
    return nursery;
}

bool checked_add_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = static_cast<size_t>(a * b);
    return true;
}

template <typename OffT>
bool validate_arrow_utf8_offsets(const OffT* offs, int64_t len, const void* chars) noexcept {
    if (!offs || len < 0) return false;
    OffT prev = offs[0];
    if (prev < 0) return false;
    const uint64_t max_py_ssize = static_cast<uint64_t>(std::numeric_limits<Py_ssize_t>::max());
    for (int64_t i = 0; i < len; ++i) {
        const OffT cur = offs[i + 1];
        if (cur < prev) return false;
        if (static_cast<uint64_t>(cur - prev) > max_py_ssize) return false;
        prev = cur;
    }
    const uint64_t total_bytes = static_cast<uint64_t>(prev - offs[0]);
    if (total_bytes > max_py_ssize) return false;
    if (!chars && total_bytes > 0u) return false;
    return true;
}

SpanDType parse_pep3118_format(const char* fmt, Py_ssize_t itemsize) noexcept {
    if (!fmt || fmt[0] == '\0') {
        // PEP 3118: format == nullptr defaults to unsigned byte 'B'.
        return (itemsize == 1) ? SpanDType::U8 : SpanDType::Invalid;
    }
    const char* p = fmt;
    const bool host_le = (std::endian::native == std::endian::little);
    if (*p == '@' || *p == '=') {
        ++p;
    } else if (*p == '<') {
        if (!host_le) return SpanDType::Invalid;
        ++p;
    } else if (*p == '>' || *p == '!') {
        if (host_le) return SpanDType::Invalid;
        ++p;
    }
    if (p[0] == '\0' || p[1] != '\0') return SpanDType::Invalid;

    SpanDType dt = SpanDType::Invalid;
    switch (p[0]) {
        case 'd': dt = SpanDType::F64; break;
        case 'f': dt = SpanDType::F32; break;
        case 'q': dt = SpanDType::I64; break;
        case 'l': dt = (sizeof(long) == 8u) ? SpanDType::I64 : SpanDType::I32; break;
        case 'n': dt = (sizeof(Py_ssize_t) == 8u) ? SpanDType::I64 : SpanDType::I32; break;
        case 'i': dt = SpanDType::I32; break;
        case 'h': dt = SpanDType::I16; break;
        case 'b': dt = SpanDType::I8; break;
        case 'Q': dt = SpanDType::U64; break;
        case 'L': dt = (sizeof(unsigned long) == 8u) ? SpanDType::U64 : SpanDType::U32; break;
        case 'N': dt = (sizeof(size_t) == 8u) ? SpanDType::U64 : SpanDType::U32; break;
        case 'I': dt = SpanDType::U32; break;
        case 'H': dt = SpanDType::U16; break;
        case 'B': dt = SpanDType::U8; break;
        case '?': dt = SpanDType::BoolByte; break;
        default: return SpanDType::Invalid;
    }
    return (span_dtype_elem_bytes(dt) == static_cast<int64_t>(itemsize)) ? dt : SpanDType::Invalid;
}

SpanDType parse_arrow_leaf_format(const char* fmt, int64_t& min_buffers) noexcept {
    min_buffers = 0;
    if (!fmt || fmt[0] == '\0' || fmt[1] != '\0') return SpanDType::Invalid;
    switch (fmt[0]) {
        case 'g': min_buffers = 2; return SpanDType::F64;
        case 'f': min_buffers = 2; return SpanDType::F32;
        case 'l': min_buffers = 2; return SpanDType::I64;
        case 'L': min_buffers = 2; return SpanDType::U64;
        case 'i': min_buffers = 2; return SpanDType::I32;
        case 'I': min_buffers = 2; return SpanDType::U32;
        case 's': min_buffers = 2; return SpanDType::I16;
        case 'S': min_buffers = 2; return SpanDType::U16;
        case 'c': min_buffers = 2; return SpanDType::I8;
        case 'C': min_buffers = 2; return SpanDType::U8;
        case 'b': min_buffers = 2; return SpanDType::BoolBitArrow;
        case 'u': min_buffers = 3; return SpanDType::Utf8Arrow32;
        case 'U': min_buffers = 3; return SpanDType::Utf8Arrow64;
        default: return SpanDType::Invalid;
    }
}

bool parse_arrow_array_view(
    const ArrowSchema* schema, const ArrowArray* arr, uint32_t req_flags,
    int32_t struct_field_idx, ExternalSpanView& out) noexcept {
    out = ExternalSpanView{};
    // ABI Fix #3: validate release pointers before reading any field!
    if (!schema || !schema->release || !arr || !arr->release) return false;
    if (!schema->format || schema->dictionary != nullptr || arr->dictionary != nullptr) return false;
    if (arr->length < 0 || arr->offset < 0) return false;
    if ((req_flags & SPAN_REQ_WRITABLE) != 0u) return false;

    const ArrowSchema* leaf_schema = schema;
    const ArrowArray* leaf = arr;
    int64_t len = arr->length;
    int64_t total_offset = arr->offset;
    uint8_t flags = SPAN_FLAG_ARROW | SPAN_FLAG_CONTIGUOUS;

    const uint8_t* parent_val_bits = nullptr;
    uint8_t parent_bit_off = 0u;

    if (std::strcmp(schema->format, "+s") == 0) {
        // Depth-1 StructArray extraction (reject nested "+s" or out-of-range child index).
        if (struct_field_idx < 0 || struct_field_idx >= schema->n_children ||
            struct_field_idx >= arr->n_children || !schema->children || !arr->children) {
            return false;
        }
        const ArrowSchema* child_schema = schema->children[struct_field_idx];
        const ArrowArray* child = arr->children[struct_field_idx];
        if (!child_schema || !child || !child_schema->format) return false;
        if (std::strcmp(child_schema->format, "+s") == 0) return false;
        if (child_schema->dictionary != nullptr || child->dictionary != nullptr) return false;
        if (child->length < 0 || child->offset < 0) return false;

        // ABI Fix #2: validate child->length >= parent->offset + parent->length,
        // index parent->buffers[0] by parent->offset ONLY, and child by parent->offset + child->offset!
        int64_t parent_end = 0;
        if (!checked_add_i64(arr->offset, arr->length, parent_end)) return false;
        if (child->length < parent_end) return false;
        if (!checked_add_i64(arr->offset, child->offset, total_offset)) return false;

        if (len > 0 && arr->null_count != 0) {
            if (arr->n_buffers >= 1 && arr->buffers && arr->buffers[0] != nullptr) {
                if ((req_flags & SPAN_REQ_REJECT_NULLS) != 0u) return false;
                // ABI Fix #1: dedicated parent_validity_bits (NEVER alias aux_data!).
                parent_val_bits = static_cast<const uint8_t*>(arr->buffers[0]) +
                                  (static_cast<uint64_t>(arr->offset) >> 3u);
                parent_bit_off = static_cast<uint8_t>(arr->offset & 7);
            } else if (arr->null_count > 0) {
                return false;
            }
        }

        leaf_schema = child_schema;
        leaf = child;
        flags |= SPAN_FLAG_STRUCT_CHILD;
    } else if (struct_field_idx >= 0) {
        // Caller explicitly asked for a struct field on a non-struct array.
        return false;
    }

    int64_t min_buffers = 0;
    const SpanDType dt = parse_arrow_leaf_format(leaf_schema->format, min_buffers);
    if (dt == SpanDType::Invalid || leaf->n_buffers < min_buffers) return false;
    if (leaf->n_buffers > 0 && !leaf->buffers) return false;

    out.dtype = dt;
    out.len = len;
    out.total_elem_offset = total_offset;
    out.byte_stride = span_dtype_elem_bytes(dt);
    out.flags = flags;

    // ABI Fix #5: guard null-pointer arithmetic when len == 0 (buffers[1] may be NULL!).
    if (len == 0) {
        out.data = nullptr;
        out.aux_data = nullptr;
        out.validity_bits = nullptr;
        out.parent_validity_bits = nullptr;
        out.bit_offset = 0u;
        out.parent_bit_offset = 0u;
        return true;
    }

    out.parent_validity_bits = parent_val_bits;
    out.parent_bit_offset = parent_bit_off;

    // Child/array validity bitmap indexed by total_offset.
    if (leaf->null_count != 0) {
        if (leaf->buffers[0] != nullptr) {
            if ((req_flags & SPAN_REQ_REJECT_NULLS) != 0u) return false;
            out.validity_bits = static_cast<const uint8_t*>(leaf->buffers[0]) +
                                (static_cast<uint64_t>(total_offset) >> 3u);
            out.bit_offset = static_cast<uint8_t>(total_offset & 7);
        } else if (leaf->null_count > 0) {
            return false;
        }
    }

    if (!leaf->buffers[1]) return false;

    if (dt == SpanDType::BoolBitArrow) {
        out.data = const_cast<uint8_t*>(
            static_cast<const uint8_t*>(leaf->buffers[1]) +
            (static_cast<uint64_t>(total_offset) >> 3u));
        out.bit_offset = static_cast<uint8_t>(total_offset & 7);
        out.byte_stride = 0;
        return true;
    }

    const int64_t elem_bytes = span_dtype_elem_bytes(dt);
    size_t byte_off = 0u;
    if (!checked_mul_u64(static_cast<uint64_t>(total_offset), static_cast<uint64_t>(elem_bytes),
                         byte_off)) {
        out = ExternalSpanView{};
        return false;
    }
    out.data = const_cast<uint8_t*>(static_cast<const uint8_t*>(leaf->buffers[1]) + byte_off);

    if (dt == SpanDType::Utf8Arrow32 || dt == SpanDType::Utf8Arrow64) {
        // ABI Fix #1 & #5 + monotonicity validation: aux_data is UNSHIFTED buffers[2] and is
        // legally nullptr ONLY when all offsets in [0..len] are non-negative, non-decreasing,
        // and span 0 total bytes (`offsets[0] == offsets[len]`).
        out.aux_data = leaf->buffers[2];
        const bool valid_offs =
            (dt == SpanDType::Utf8Arrow32)
                ? validate_arrow_utf8_offsets(static_cast<const int32_t*>(out.data), len, out.aux_data)
                : validate_arrow_utf8_offsets(static_cast<const int64_t*>(out.data), len, out.aux_data);
        if (!valid_offs) {
            out = ExternalSpanView{};
            return false;
        }
    }
    return true;
}

const ExternalSpanView* try_acquire_custom_protocol(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx) noexcept {
    if (struct_field_idx >= 0) return nullptr;
    PyObject* cap = nullptr;
    const int rc =
        PyObject_GetOptionalAttrString(reinterpret_cast<PyObject*>(Py_TYPE(obj)),
                                       "__v16_span_protocol__", &cap);
    if (rc <= 0 || !cap) {
        if (rc < 0) PyErr_Clear();
        return nullptr;
    }
    const auto* proto =
        PyCapsule_IsValid(cap, "v16.span_protocol.v1")
            ? static_cast<const V16SpanProtocolV1*>(
                  PyCapsule_GetPointer(cap, "v16.span_protocol.v1"))
            : nullptr;
    if (!proto || proto->abi_version != SPAN_PROTOCOL_ABI_V1 || !proto->acquire_span) {
        Py_DECREF(cap);
        return nullptr;
    }
    SpanTicket* ticket = tls_span_nursery().push_slot();
    if (!ticket) {
        Py_DECREF(cap);
        return nullptr;
    }
    ExternalSpanView view{};
    void* token = nullptr;
    if (proto->acquire_span(obj, req_flags, &view, &token) != 0 || !view.ok()) {
        tls_span_nursery().pop_one_uninitialized();
        Py_DECREF(cap);
        return nullptr;
    }
    ticket->kind = TicketKind::CustomProtocol;
    ticket->view = view;
    ticket->cap_a = Py_NewRef(obj);
    ticket->cap_b = cap; // Keep protocol capsule alive until after `proto->release_span()`.
    ticket->proto = proto;
    ticket->proto_token = token;
    return &ticket->view;
}

const ExternalSpanView* try_acquire_arrow_array(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx) noexcept {
    PyObject* method = nullptr;
    const int has_attr = PyObject_GetOptionalAttrString(obj, "__arrow_c_array__", &method);
    if (has_attr <= 0 || !method) {
        if (has_attr < 0) PyErr_Clear();
        return nullptr;
    }
    PyObject* res = PyObject_CallNoArgs(method);
    Py_DECREF(method);
    if (!res) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyTuple_Check(res) || PyTuple_GET_SIZE(res) != 2) {
        Py_DECREF(res);
        return nullptr;
    }
    PyObject* schema_cap = Py_NewRef(PyTuple_GET_ITEM(res, 0));
    PyObject* array_cap = Py_NewRef(PyTuple_GET_ITEM(res, 1));
    Py_DECREF(res);

    if (!PyCapsule_IsValid(schema_cap, "arrow_schema") ||
        !PyCapsule_IsValid(array_cap, "arrow_array")) {
        Py_DECREF(array_cap);
        Py_DECREF(schema_cap);
        return nullptr;
    }
    const auto* schema =
        static_cast<const ArrowSchema*>(PyCapsule_GetPointer(schema_cap, "arrow_schema"));
    const auto* arr =
        static_cast<const ArrowArray*>(PyCapsule_GetPointer(array_cap, "arrow_array"));
    if (!schema || !arr) {
        PyErr_Clear();
        Py_DECREF(array_cap);
        Py_DECREF(schema_cap);
        return nullptr;
    }

    ExternalSpanView view{};
    if (!parse_arrow_array_view(schema, arr, req_flags, struct_field_idx, view)) {
        Py_DECREF(array_cap);
        Py_DECREF(schema_cap);
        return nullptr;
    }

    SpanTicket* ticket = tls_span_nursery().push_slot();
    if (!ticket) {
        Py_DECREF(array_cap);
        Py_DECREF(schema_cap);
        return nullptr;
    }
    ticket->kind = TicketKind::ArrowCapsules;
    ticket->view = view;
    ticket->cap_a = schema_cap;
    ticket->cap_b = array_cap;
    return &ticket->view;
}

const ExternalSpanView* try_acquire_pep3118(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx) noexcept {
    if (struct_field_idx >= 0 || !PyObject_CheckBuffer(obj)) return nullptr;

    const bool want_writable = (req_flags & SPAN_REQ_WRITABLE) != 0u;
    const int buf_flags = PyBUF_STRIDES | PyBUF_FORMAT | (want_writable ? PyBUF_WRITABLE : 0);
    Py_buffer view{};
    if (PyObject_GetBuffer(obj, &view, buf_flags) != 0) {
        PyErr_Clear();
        return nullptr;
    }

    auto reject = [&]() noexcept -> const ExternalSpanView* {
        PyBuffer_Release(&view);
        return nullptr;
    };

    if (view.ndim != 1 || view.suboffsets != nullptr || view.itemsize <= 0) return reject();
    const SpanDType dt = parse_pep3118_format(view.format, view.itemsize);
    if (dt == SpanDType::Invalid) return reject();

    const int64_t elem_bytes = span_dtype_elem_bytes(dt);
    const int64_t len = view.shape ? static_cast<int64_t>(view.shape[0])
                                   : static_cast<int64_t>(view.len / view.itemsize);
    if (len < 0) return reject();

    const int64_t byte_stride =
        view.strides ? static_cast<int64_t>(view.strides[0]) : static_cast<int64_t>(view.itemsize);

    if (want_writable) {
        // Reject readonly, negative-stride, 0-stride broadcast, or overlapping writable views!
        if (view.readonly != 0 || byte_stride <= 0 || byte_stride < elem_bytes) {
            return reject();
        }
    }
    if ((req_flags & SPAN_REQ_CONTIGUOUS_1D) != 0u) {
        if (len > 1 && byte_stride != elem_bytes) return reject();
        if (want_writable && byte_stride != elem_bytes) return reject();
    }
    if (len > 0 && view.buf == nullptr) return reject();

    SpanTicket* ticket = tls_span_nursery().push_slot();
    if (!ticket) return reject();

    ExternalSpanView out{};
    out.data = (len == 0) ? nullptr : view.buf;
    out.aux_data = nullptr;
    out.validity_bits = nullptr;
    out.parent_validity_bits = nullptr;
    out.len = len;
    out.byte_stride = byte_stride;
    out.total_elem_offset = 0;
    out.dtype = dt;
    out.bit_offset = 0u;
    out.parent_bit_offset = 0u;
    out.flags = SPAN_FLAG_NONE;
    if (want_writable && view.readonly == 0) out.flags |= SPAN_FLAG_WRITABLE;
    if (byte_stride == elem_bytes) out.flags |= SPAN_FLAG_CONTIGUOUS;

    ticket->kind = TicketKind::Pep3118;
    ticket->py_buf = view;
    ticket->view = out;
    return &ticket->view;
}

} // namespace

uint64_t span_nursery_enter() noexcept { return tls_span_nursery().depth(); }

uint64_t span_nursery_depth() noexcept { return tls_span_nursery().depth(); }

void span_nursery_leave(uint64_t mark) noexcept { tls_span_nursery().unwind_to(mark); }

const ExternalSpanView* acquire_external_span(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx) noexcept {
    if (!obj) return nullptr;
    if (const auto* custom = try_acquire_custom_protocol(obj, req_flags, struct_field_idx)) {
        return custom;
    }
    if (const auto* arrow = try_acquire_arrow_array(obj, req_flags, struct_field_idx)) {
        return arrow;
    }
    return try_acquire_pep3118(obj, req_flags, struct_field_idx);
}

ArrowStreamHandle* acquire_arrow_stream(PyObject* obj, uint32_t req_flags) noexcept {
    if (!obj || (req_flags & SPAN_REQ_WRITABLE) != 0u) return nullptr;
    PyObject* method = nullptr;
    const int has_attr = PyObject_GetOptionalAttrString(obj, "__arrow_c_stream__", &method);
    if (has_attr <= 0 || !method) {
        if (has_attr < 0) PyErr_Clear();
        return nullptr;
    }
    PyObject* cap = PyObject_CallNoArgs(method);
    Py_DECREF(method);
    if (!cap) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyCapsule_IsValid(cap, "arrow_array_stream")) {
        Py_DECREF(cap);
        return nullptr;
    }
    auto* stream =
        static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(cap, "arrow_array_stream"));
    // ABI Fix #3: validate stream->release != nullptr before calling any callback!
    if (!stream || !stream->release || !stream->get_schema || !stream->get_next) {
        PyErr_Clear();
        Py_DECREF(cap);
        return nullptr;
    }

    auto handle = std::make_unique<ArrowStreamHandle>();
    handle->stream_cap = cap;
    handle->stream = stream;
    handle->req_flags = req_flags;

    if (stream->get_schema(stream, &handle->stream_schema) != 0 ||
        handle->stream_schema.release == nullptr) {
        handle->teardown();
        return nullptr;
    }

    SpanTicket* ticket = tls_span_nursery().push_slot();
    if (!ticket) {
        handle->teardown();
        return nullptr;
    }
    ticket->kind = TicketKind::ArrowStream;
    ticket->stream_handle = std::move(handle);
    return ticket->stream_handle.get();
}

int64_t advance_arrow_stream_batch(
    ArrowStreamHandle* handle, ExternalSpanView* out_view, int32_t struct_field_idx) noexcept {
    if (!handle || handle->released || !handle->stream || !out_view) return -1;
    *out_view = ExternalSpanView{};

    if (handle->batch.release) {
        handle->batch.release(&handle->batch);
        handle->batch.release = nullptr;
    }
    std::memset(&handle->batch, 0, sizeof(ArrowArray));

    const int rc = handle->stream->get_next(handle->stream, &handle->batch);
    if (rc != 0) {
        if (handle->batch.release) {
            handle->batch.release(&handle->batch);
            handle->batch.release = nullptr;
        }
        return -1;
    }
    if (handle->batch.release == nullptr) {
        // End-of-stream marker per Arrow C Stream specification.
        return 0;
    }
    if (!parse_arrow_array_view(
            &handle->stream_schema, &handle->batch, handle->req_flags, struct_field_idx,
            *out_view)) {
        handle->batch.release(&handle->batch);
        handle->batch.release = nullptr;
        return -1;
    }
    return 1;
}

} // namespace v16

extern "C" {

uint64_t v16_span_nursery_enter() noexcept { return v16::span_nursery_enter(); }

int64_t v16_acquire_external_span(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx,
    v16::substrate::ExternalSpanView* out_view) noexcept {
    if (!out_view) return 0;
    *out_view = v16::substrate::ExternalSpanView{};
    const auto* view = v16::acquire_external_span(obj, req_flags, struct_field_idx);
    if (!view || !view->ok()) return 0;
    *out_view = *view;
    return 1;
}

void v16_release_external_span(uint64_t mark) noexcept { v16::span_nursery_leave(mark); }

} // extern "C"
