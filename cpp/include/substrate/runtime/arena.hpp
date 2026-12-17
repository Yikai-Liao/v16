// SPDX-License-Identifier: MIT
#pragma once

// Compile-time zero-malloc linear arena and flat vector backed by dct8::lexical_scope.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <dct8/lexical_arena.hpp>

namespace v16::substrate {

/// Linear compile-time arena with overflow-checked alignment accounting and sticky OOM latch.
class compile_arena {
public:
    static constexpr size_t DEFAULT_MAX_BYTES = 64ULL << 20;

    explicit compile_arena(
        dct8::lexical_scope& scope, size_t max_bytes = DEFAULT_MAX_BYTES
    ) noexcept : scope_(&scope), max_bytes_(max_bytes) {}

    compile_arena(const compile_arena&)            = delete;
    compile_arena& operator=(const compile_arena&) = delete;
    compile_arena(compile_arena&&)                 = delete;
    compile_arena& operator=(compile_arena&&)      = delete;
    ~compile_arena()                               = default;

    [[nodiscard]] bool   oom() const noexcept { return oom_; }
    [[nodiscard]] size_t bytes_used() const noexcept { return used_bytes_; }
    void                 mark_oom() noexcept { oom_ = true; }

    /// Allocate aligned bytes from the underlying lexical scope, latching OOM on failure.
    [[nodiscard]] void* alloc_bytes(size_t bytes, size_t align = 64) noexcept {
        if (align == 0 || (align & (align - 1u)) != 0) {
            oom_ = true;
            return nullptr;
        }
        if (bytes == 0 || oom_) return nullptr;
        constexpr size_t MAX_SZ = std::numeric_limits<size_t>::max();
        const size_t     pad    = (align > 64u) ? (align - 64u) : 0u;
        if (bytes > MAX_SZ - 63u) {
            oom_ = true;
            return nullptr;
        }
        const size_t rounded = (bytes + 63u) & ~size_t{63u};
        if (pad > MAX_SZ - rounded || pad + rounded > max_bytes_
            || used_bytes_ > max_bytes_ - (pad + rounded)) {
            oom_ = true;
            return nullptr;
        }
        void* p = scope_->alloc(bytes, align);
        if (!p) {
            oom_ = true;
            return nullptr;
        }
        used_bytes_ += pad + rounded;
        return p;
    }

    /// Allocate an aligned array of trivially destructible elements.
    template<typename T>
        requires std::is_trivially_destructible_v<T>
    [[nodiscard]] std::span<T> alloc_array(size_t count) noexcept {
        if (count == 0) return {};
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            oom_ = true;
            return {};
        }
        void* p = alloc_bytes(count * sizeof(T), alignof(T) > 64u ? alignof(T) : 64u);
        return p ? std::span<T>(static_cast<T*>(p), count) : std::span<T>{};
    }

    /// Duplicate a string_view into a null-terminated C string inside the arena.
    [[nodiscard]] const char* dup_cstr(std::string_view sv) noexcept {
        if (sv.size() == std::numeric_limits<size_t>::max()) {
            oom_ = true;
            return nullptr;
        }
        auto* dst = static_cast<char*>(alloc_bytes(sv.size() + 1u, 1u));
        if (!dst) return nullptr;
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        dst[sv.size()] = '\0';
        return dst;
    }

private:
    dct8::lexical_scope* scope_;
    size_t               used_bytes_ = 0;
    size_t               max_bytes_  = DEFAULT_MAX_BYTES;
    bool                 oom_        = false;
};

static_assert(std::is_trivially_destructible_v<compile_arena>);

/// Arena-backed contiguous vector for trivially copyable and destructible elements.
template<typename T>
class arena_vec {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);

public:
    arena_vec() noexcept = default;
    explicit arena_vec(compile_arena& arena) noexcept : arena_(&arena) {}

    [[nodiscard]] static arena_vec from_frozen_span(T* ptr, size_t count) noexcept {
        arena_vec out;
        out.data_ = ptr;
        out.size_ = count;
        out.cap_  = count;
        return out;
    }

    arena_vec(const arena_vec&)            = delete;
    arena_vec& operator=(const arena_vec&) = delete;

    arena_vec(arena_vec&& o) noexcept :
        arena_(o.arena_), data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)),
        cap_(std::exchange(o.cap_, 0)) {}

    arena_vec& operator=(arena_vec&& o) noexcept {
        if (this != &o) {
            arena_ = o.arena_;
            data_  = std::exchange(o.data_, nullptr);
            size_  = std::exchange(o.size_, 0);
            cap_   = std::exchange(o.cap_, 0);
        }
        return *this;
    }

    ~arena_vec() = default;

    [[nodiscard]] bool reserve(size_t n) noexcept { return n <= cap_ || grow_to(n); }

    [[nodiscard]] bool resize_uninit(size_t n) noexcept {
        if (n > size_ && n > cap_ && !grow_to(n)) return false;
        size_ = n;
        return true;
    }

    [[nodiscard]] bool resize(size_t n, const T& fill_val = T{}) noexcept {
        const size_t old = size_;
        if (!resize_uninit(n)) return false;
        for (size_t i = old; i < n; ++i) data_[i] = fill_val;
        return true;
    }

    [[nodiscard]] bool resize_zeroed(size_t n) noexcept {
        const size_t old = size_;
        if (!resize_uninit(n)) return false;
        if (n > old) std::memset(data_ + old, 0, (n - old) * sizeof(T));
        return true;
    }

    [[nodiscard]] bool push_back(const T& v) noexcept {
        if (size_ == cap_) {
            const size_t next = cap_ == 0 ? 8u : (cap_ <= MAX_ELEMS / 2u ? cap_ * 2u : MAX_ELEMS);
            if (size_ >= next || !grow_to(next)) return false;
        }
        data_[size_++] = v;
        return true;
    }

    [[nodiscard]] bool append(const T* src, size_t n) noexcept {
        if (n == 0) return true;
        if (n > MAX_ELEMS - size_) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        if (size_ + n > cap_ && !grow_to(size_ + n)) return false;
        std::memcpy(data_ + size_, src, n * sizeof(T));
        size_ += n;
        return true;
    }

    [[nodiscard]] bool append(std::span<const T> s) noexcept { return append(s.data(), s.size()); }

    [[nodiscard]] bool insert_at(size_t pos, std::span<const T> s) noexcept {
        if (pos > size_ || s.size() > MAX_ELEMS - size_) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        if (s.empty()) return true;
        if (size_ + s.size() > cap_ && !grow_to(size_ + s.size())) return false;
        if (pos < size_) {
            std::memmove(data_ + pos + s.size(), data_ + pos, (size_ - pos) * sizeof(T));
        }
        std::memcpy(data_ + pos, s.data(), s.size() * sizeof(T));
        size_ += s.size();
        return true;
    }

    void clear() noexcept { size_ = 0; }
    void pop_back() noexcept {
        if (size_ > 0) --size_;
    }

    [[nodiscard]] T&                 operator[](size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T&           operator[](size_t i) const noexcept { return data_[i]; }
    [[nodiscard]] T&                 back() noexcept { return data_[size_ - 1u]; }
    [[nodiscard]] const T&           back() const noexcept { return data_[size_ - 1u]; }
    [[nodiscard]] T*                 data() noexcept { return data_; }
    [[nodiscard]] const T*           data() const noexcept { return data_; }
    [[nodiscard]] size_t             size() const noexcept { return size_; }
    [[nodiscard]] bool               empty() const noexcept { return size_ == 0; }
    [[nodiscard]] T*                 begin() noexcept { return data_; }
    [[nodiscard]] T*                 end() noexcept { return data_ + size_; }
    [[nodiscard]] const T*           begin() const noexcept { return data_; }
    [[nodiscard]] const T*           end() const noexcept { return data_ + size_; }
    [[nodiscard]] std::span<T>       span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

private:
    static constexpr size_t MAX_ELEMS = std::numeric_limits<size_t>::max() / sizeof(T);

    [[nodiscard]] bool grow_to(size_t min_cap) noexcept {
        if (!arena_) return false;
        if (min_cap > MAX_ELEMS) {
            arena_->mark_oom();
            return false;
        }
        size_t target = cap_ ? cap_ : 8u;
        while (target < min_cap) {
            if (target > MAX_ELEMS / 2u) {
                target = min_cap;
                break;
            }
            target *= 2u;
        }
        auto sp = arena_->alloc_array<T>(target);
        if (sp.empty()) return false;
        if (size_ > 0) std::memcpy(sp.data(), data_, size_ * sizeof(T));
        data_ = sp.data();
        cap_  = target;
        return true;
    }

    compile_arena* arena_ = nullptr;
    T*             data_  = nullptr;
    size_t         size_  = 0;
    size_t         cap_   = 0;
};

}   // namespace v16::substrate
