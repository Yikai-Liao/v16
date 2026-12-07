// SPDX-License-Identifier: MIT
#pragma once

/**
 * Compile-time zero-malloc arena primitives backed by one `dct8::lexical_scope`.
 *
 * Hides:
 *   - Overflow-safe, alignment-aware budget accounting (`max_bytes_`) and sticky OOM latching;
 *   - Trivially destructible contiguous growth buffers (`ArenaVec<T>`);
 *   - Arena-native open-addressing hash tables (`ArenaHashMap<K, V>` / `ArenaHashSet<K>`).
 *
 * Caller contract:
 *   - Must not outlive the `dct8::lexical_scope&` passed to `CompileArena`.
 *   - Never dereference arena-backed spans or pointers after the enclosing `lexical_scope` exits.
 *   - All types stored in `ArenaVec`, `ArenaHashMap`, and `ArenaHashSet` must be trivially
 *     copyable and trivially destructible; bulk reclamation occurs in O(1) at scope exit.
 *
 * Failure semantics:
 *   - Strictly `noexcept` with zero heap allocations and zero exceptions.
 *   - Invalid alignment, arithmetic overflow, budget exhaustion, or underlying arena failure
 *     latches sticky `oom()` and returns `nullptr` / empty span / `false`.
 *   - Zero-byte or zero-count allocations short-circuit without latching `oom()`.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>

#include <dct8/lexical_arena.hpp>

namespace v16::substrate {

class CompileArena {
public:
    static constexpr size_t kDefaultMaxBytes = 64ULL << 20;

    explicit CompileArena(dct8::lexical_scope& scope, size_t max_bytes = kDefaultMaxBytes) noexcept
        : scope_(&scope), max_bytes_(max_bytes) {}

    CompileArena(const CompileArena&) = delete;
    CompileArena& operator=(const CompileArena&) = delete;
    CompileArena(CompileArena&&) = delete;
    CompileArena& operator=(CompileArena&&) = delete;
    ~CompileArena() = default;

    [[nodiscard]] bool oom() const noexcept { return oom_; }
    [[nodiscard]] size_t bytes_used() const noexcept { return used_bytes_; }
    [[nodiscard]] size_t max_bytes() const noexcept { return max_bytes_; }
    void mark_oom() noexcept { oom_ = true; }

    /**
     * Allocate `bytes` aligned to power-of-two `align` bytes from the enclosing lexical scope.
     *
     * Parameters
     * ----------
     * bytes : size_t
     *     Number of bytes requested. Zero returns `nullptr` without latching `oom()`.
     * align : size_t
     *     Required power-of-two alignment in bytes (default 64).
     *
     * Returns
     * -------
     * void*
     *     Aligned pointer within the lexical arena, or `nullptr` on zero request or failure.
     */
    [[nodiscard]] void* alloc_bytes(size_t bytes, size_t align = 64) noexcept {
        if (align == 0 || (align & (align - 1u)) != 0) {
            oom_ = true;
            return nullptr;
        }
        if (bytes == 0) return nullptr;
        if (oom_) return nullptr;

        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        const size_t pad = (align > 64u) ? (align - 64u) : 0u;
        if (bytes > kMax - 63u) {
            oom_ = true;
            return nullptr;
        }
        const size_t rounded = (bytes + 63u) & ~size_t{63u};
        if (pad > kMax - rounded) {
            oom_ = true;
            return nullptr;
        }
        const size_t charge = pad + rounded;
        if (charge > max_bytes_ || used_bytes_ > max_bytes_ - charge) {
            oom_ = true;
            return nullptr;
        }
        void* p = scope_->alloc(bytes, align);
        if (!p) {
            oom_ = true;
            return nullptr;
        }
        used_bytes_ += charge;
        return p;
    }

    template <typename T>
    requires std::is_trivially_destructible_v<T>
    [[nodiscard]] std::span<T> alloc_array(size_t count) noexcept {
        if (count == 0) return {};
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            oom_ = true;
            return {};
        }
        constexpr size_t kAlign = alignof(T) > 64u ? alignof(T) : 64u;
        void* p = alloc_bytes(count * sizeof(T), kAlign);
        if (!p) return {};
        return std::span<T>(static_cast<T*>(p), count);
    }

    template <typename T>
    requires(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>)
    [[nodiscard]] std::span<T> alloc_zeroed(size_t count) noexcept {
        auto sp = alloc_array<T>(count);
        if (!sp.empty()) std::memset(sp.data(), 0, sp.size_bytes());
        return sp;
    }

    [[nodiscard]] const char* dup_cstr(std::string_view sv) noexcept {
        if (sv.size() == std::numeric_limits<size_t>::max()) {
            oom_ = true;
            return nullptr;
        }
        void* p = alloc_bytes(sv.size() + 1u, 1u);
        if (!p) return nullptr;
        char* dst = static_cast<char*>(p);
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        dst[sv.size()] = '\0';
        return dst;
    }

private:
    dct8::lexical_scope* scope_;
    size_t used_bytes_ = 0;
    size_t max_bytes_ = kDefaultMaxBytes;
    bool oom_ = false;
};

static_assert(std::is_trivially_destructible_v<CompileArena>,
              "CompileArena must be trivially destructible");

template <typename T>
class ArenaVec {
    static_assert(std::is_trivially_copyable_v<T>, "ArenaVec<T> requires trivially copyable T");
    static_assert(std::is_trivially_destructible_v<T>,
                  "ArenaVec<T> requires trivially destructible T");

public:
    ArenaVec() noexcept = default;
    explicit ArenaVec(CompileArena& arena) noexcept : arena_(&arena) {}

    ArenaVec(const ArenaVec&) = delete;
    ArenaVec& operator=(const ArenaVec&) = delete;

    ArenaVec(ArenaVec&& other) noexcept
        : arena_(other.arena_), data_(other.data_), size_(other.size_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }

    ArenaVec& operator=(ArenaVec&& other) noexcept {
        if (this != &other) {
            arena_ = other.arena_;
            data_ = other.data_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    ~ArenaVec() = default;

    [[nodiscard]] bool reserve(size_t new_cap) noexcept {
        if (new_cap <= cap_) return true;
        return grow_to(new_cap);
    }

    [[nodiscard]] bool resize(size_t n, const T& val = T{}) noexcept {
        if (n <= size_) {
            size_ = n;
            return true;
        }
        if (n > cap_ && !grow_to(n)) return false;
        for (size_t i = size_; i < n; ++i) data_[i] = val;
        size_ = n;
        return true;
    }

    [[nodiscard]] bool resize_uninit(size_t n) noexcept {
        if (n <= size_) {
            size_ = n;
            return true;
        }
        if (n > cap_ && !grow_to(n)) return false;
        size_ = n;
        return true;
    }

    [[nodiscard]] bool resize_zeroed(size_t n) noexcept {
        if (n <= size_) {
            size_ = n;
            return true;
        }
        if (n > cap_ && !grow_to(n)) return false;
        std::memset(data_ + size_, 0, (n - size_) * sizeof(T));
        size_ = n;
        return true;
    }

    [[nodiscard]] bool push_back(const T& v) noexcept {
        if (size_ == cap_) {
            const size_t next = (cap_ == 0) ? 8u : (cap_ <= (kMaxElems / 2u) ? cap_ * 2u : kMaxElems);
            if (size_ >= next || !grow_to(next)) return false;
        }
        data_[size_++] = v;
        return true;
    }

    [[nodiscard]] bool append(const T* src, size_t n) noexcept {
        if (n == 0) return true;
        if (n > kMaxElems - size_) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        const size_t need = size_ + n;
        if (need > cap_ && !grow_to(need)) return false;
        std::memcpy(data_ + size_, src, n * sizeof(T));
        size_ = need;
        return true;
    }

    [[nodiscard]] bool append(std::span<const T> s) noexcept { return append(s.data(), s.size()); }

    [[nodiscard]] bool insert_at(size_t pos, std::span<const T> s) noexcept {
        if (pos > size_) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        if (s.empty()) return true;
        if (s.size() > kMaxElems - size_) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        const size_t need = size_ + s.size();
        if (need > cap_ && !grow_to(need)) return false;
        if (pos < size_) {
            std::memmove(data_ + pos + s.size(), data_ + pos, (size_ - pos) * sizeof(T));
        }
        std::memcpy(data_ + pos, s.data(), s.size() * sizeof(T));
        size_ = need;
        return true;
    }

    void clear() noexcept { size_ = 0; }
    void pop_back() noexcept {
        if (size_ > 0) --size_;
    }

    [[nodiscard]] T& operator[](size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T& operator[](size_t i) const noexcept { return data_[i]; }
    [[nodiscard]] T& back() noexcept { return data_[size_ - 1u]; }
    [[nodiscard]] const T& back() const noexcept { return data_[size_ - 1u]; }
    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] T* begin() noexcept { return data_; }
    [[nodiscard]] T* end() noexcept { return data_ + size_; }
    [[nodiscard]] const T* begin() const noexcept { return data_; }
    [[nodiscard]] const T* end() const noexcept { return data_ + size_; }

    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

private:
    static constexpr size_t kMaxElems = std::numeric_limits<size_t>::max() / sizeof(T);

    [[nodiscard]] bool grow_to(size_t min_cap) noexcept {
        if (!arena_) return false;
        if (min_cap > kMaxElems) {
            arena_->mark_oom();
            return false;
        }
        size_t target = cap_ ? cap_ : 8u;
        while (target < min_cap) {
            if (target > kMaxElems / 2u) {
                target = min_cap;
                break;
            }
            target *= 2u;
        }
        auto sp = arena_->alloc_array<T>(target);
        if (sp.empty()) return false;
        if (size_ > 0) std::memcpy(sp.data(), data_, size_ * sizeof(T));
        data_ = sp.data();
        cap_ = target;
        return true;
    }

    CompileArena* arena_ = nullptr;
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

namespace detail {

[[nodiscard]] inline uint64_t arena_mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

template <typename K>
struct ArenaKeyHash {
    [[nodiscard]] uint64_t operator()(const K& k) const noexcept {
        if constexpr (std::is_same_v<K, std::string_view>) {
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : k) h = (h ^ c) * 1099511628211ULL;
            return arena_mix64(h);
        } else if constexpr (std::is_pointer_v<K>) {
            return arena_mix64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k)));
        } else if constexpr (std::is_integral_v<K>) {
            return arena_mix64(static_cast<uint64_t>(k));
        } else {
            static_assert(!sizeof(K), "Provide custom Hash functor for ArenaHashMap key type");
            return 0;
        }
    }
};

} // namespace detail

template <typename K, typename V, typename Hash = detail::ArenaKeyHash<K>>
class ArenaHashMap {
    static_assert(std::is_trivially_copyable_v<K> && std::is_trivially_destructible_v<K>,
                  "ArenaHashMap key must be trivially copyable and destructible");
    static_assert(std::is_trivially_copyable_v<V> && std::is_trivially_destructible_v<V>,
                  "ArenaHashMap value must be trivially copyable and destructible");

    struct Slot {
        K key;
        V val;
        uint8_t occupied;
    };

public:
    ArenaHashMap() noexcept = default;
    explicit ArenaHashMap(CompileArena& arena) noexcept : arena_(&arena) {}

    ArenaHashMap(const ArenaHashMap&) = delete;
    ArenaHashMap& operator=(const ArenaHashMap&) = delete;

    ArenaHashMap(ArenaHashMap&& other) noexcept
        : arena_(other.arena_), slots_(other.slots_), size_(other.size_), cap_(other.cap_) {
        other.slots_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }

    ArenaHashMap& operator=(ArenaHashMap&& other) noexcept {
        if (this != &other) {
            arena_ = other.arena_;
            slots_ = other.slots_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.slots_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    ~ArenaHashMap() = default;

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    void clear() noexcept {
        if (slots_ && cap_ > 0) std::memset(slots_, 0, cap_ * sizeof(Slot));
        size_ = 0;
    }

    [[nodiscard]] V* find(const K& key) noexcept {
        if (size_ == 0 || cap_ == 0) return nullptr;
        const size_t mask = cap_ - 1u;
        size_t idx = static_cast<size_t>(Hash{}(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    [[nodiscard]] const V* find(const K& key) const noexcept {
        if (size_ == 0 || cap_ == 0) return nullptr;
        const size_t mask = cap_ - 1u;
        size_t idx = static_cast<size_t>(Hash{}(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    [[nodiscard]] bool contains(const K& key) const noexcept { return find(key) != nullptr; }

    [[nodiscard]] V* insert_or_assign(const K& key, const V& val) noexcept {
        if (V* existing = find(key)) {
            *existing = val;
            return existing;
        }
        if (cap_ == 0 || (size_ + 1u) > (cap_ >> 1u)) {
            if (cap_ > (std::numeric_limits<size_t>::max() >> 1u)) {
                if (arena_) arena_->mark_oom();
                return nullptr;
            }
            if (!rehash(cap_ == 0 ? 16u : (cap_ << 1u))) return nullptr;
        }
        const size_t mask = cap_ - 1u;
        size_t idx = static_cast<size_t>(Hash{}(key)) & mask;
        while (slots_[idx].occupied) {
            idx = (idx + 1u) & mask;
        }
        slots_[idx].key = key;
        slots_[idx].val = val;
        slots_[idx].occupied = 1u;
        ++size_;
        return &slots_[idx].val;
    }

    [[nodiscard]] bool insert(const K& key, const V& val) noexcept {
        return insert_or_assign(key, val) != nullptr;
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        if (!slots_) return;
        for (size_t i = 0; i < cap_; ++i) {
            if (slots_[i].occupied) fn(slots_[i].key, slots_[i].val);
        }
    }

private:
    [[nodiscard]] bool rehash(size_t new_cap) noexcept {
        if (!arena_ || new_cap == 0 || (new_cap & (new_cap - 1u)) != 0) {
            if (arena_) arena_->mark_oom();
            return false;
        }
        auto sp = arena_->alloc_zeroed<Slot>(new_cap);
        if (sp.empty()) return false;
        const size_t mask = new_cap - 1u;
        if (slots_) {
            for (size_t i = 0; i < cap_; ++i) {
                if (!slots_[i].occupied) continue;
                size_t idx = static_cast<size_t>(Hash{}(slots_[i].key)) & mask;
                while (sp[idx].occupied) idx = (idx + 1u) & mask;
                sp[idx] = slots_[i];
            }
        }
        slots_ = sp.data();
        cap_ = new_cap;
        return true;
    }

    CompileArena* arena_ = nullptr;
    Slot* slots_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

template <typename K, typename Hash = detail::ArenaKeyHash<K>>
class ArenaHashSet {
public:
    ArenaHashSet() noexcept = default;
    explicit ArenaHashSet(CompileArena& arena) noexcept : map_(arena) {}

    [[nodiscard]] bool insert(const K& key) noexcept { return map_.insert(key, 1u); }
    [[nodiscard]] bool contains(const K& key) const noexcept { return map_.contains(key); }
    [[nodiscard]] size_t size() const noexcept { return map_.size(); }
    [[nodiscard]] bool empty() const noexcept { return map_.empty(); }
    void clear() noexcept { map_.clear(); }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        map_.for_each([&](const K& k, uint8_t) { fn(k); });
    }

private:
    ArenaHashMap<K, uint8_t, Hash> map_;
};

} // namespace v16::substrate
