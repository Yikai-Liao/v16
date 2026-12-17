// SPDX-License-Identifier: MIT
#pragma once

// Compile-time zero-malloc linear arena and flat containers backed by dct8::lexical_scope.
// Hides overflow-safe alignment budget accounting, sticky OOM latching, contiguous growth
// buffers (arena_vec<T>), and arena-backed hash tables (arena_hash_map / arena_hash_set).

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

class compile_arena {
public:
    static constexpr size_t DEFAULT_MAX_BYTES = 64ULL << 20;

    explicit compile_arena(dct8::lexical_scope& scope,
                           size_t max_bytes = DEFAULT_MAX_BYTES) noexcept
        : scope_(&scope), max_bytes_(max_bytes) {}

    compile_arena(const compile_arena&) = delete;
    compile_arena& operator=(const compile_arena&) = delete;
    compile_arena(compile_arena&&) = delete;
    compile_arena& operator=(compile_arena&&) = delete;
    ~compile_arena() = default;

    [[nodiscard]] bool oom() const noexcept { return oom_; }
    [[nodiscard]] size_t bytes_used() const noexcept { return used_bytes_; }
    void mark_oom() noexcept { oom_ = true; }

    [[nodiscard]] void* alloc_bytes(size_t bytes, size_t align = 64) noexcept {
        if (align == 0 || (align & (align - 1u)) != 0) {
            oom_ = true;
            return nullptr;
        }
        if (bytes == 0 || oom_) return nullptr;

        constexpr size_t MAX_SIZE = std::numeric_limits<size_t>::max();
        const size_t pad = (align > 64u) ? (align - 64u) : 0u;
        if (bytes > MAX_SIZE - 63u) {
            oom_ = true;
            return nullptr;
        }
        const size_t rounded = (bytes + 63u) & ~size_t{63u};
        if (pad > MAX_SIZE - rounded) {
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
        constexpr size_t ALIGN = alignof(T) > 64u ? alignof(T) : 64u;
        void* p = alloc_bytes(count * sizeof(T), ALIGN);
        if (!p) return {};
        return std::span<T>(static_cast<T*>(p), count);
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
    size_t max_bytes_ = DEFAULT_MAX_BYTES;
    bool oom_ = false;
};

static_assert(std::is_trivially_destructible_v<compile_arena>,
              "compile_arena must be trivially destructible");

template <typename T>
class arena_vec {
    static_assert(std::is_trivially_copyable_v<T>, "arena_vec<T> requires trivially copyable T");
    static_assert(std::is_trivially_destructible_v<T>,
                  "arena_vec<T> requires trivially destructible T");

public:
    arena_vec() noexcept = default;
    [[nodiscard]] static arena_vec from_frozen_span(T* ptr, size_t count) noexcept {
        arena_vec out;
        out.data_ = ptr;
        out.size_ = count;
        out.cap_  = count;
        return out;
    }
    explicit arena_vec(compile_arena& arena) noexcept : arena_(&arena) {}

    arena_vec(const arena_vec&) = delete;
    arena_vec& operator=(const arena_vec&) = delete;

    arena_vec(arena_vec&& other) noexcept
        : arena_(other.arena_),
          data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          cap_(std::exchange(other.cap_, 0)) {}

    arena_vec& operator=(arena_vec&& other) noexcept {
        if (this != &other) {
            arena_ = other.arena_;
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
            cap_ = std::exchange(other.cap_, 0);
        }
        return *this;
    }

    ~arena_vec() = default;

    [[nodiscard]] bool reserve(size_t new_cap) noexcept {
        return new_cap <= cap_ || grow_to(new_cap);
    }

    [[nodiscard]] bool resize(size_t n, const T& fill_val = T{}) noexcept {
        if (n <= size_) {
            size_ = n;
            return true;
        }
        if (n > cap_ && !grow_to(n)) return false;
        for (size_t i = size_; i < n; ++i) data_[i] = fill_val;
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
            const size_t next =
                (cap_ == 0) ? 8u : (cap_ <= (MAX_ELEMS / 2u) ? cap_ * 2u : MAX_ELEMS);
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
        if (s.size() > MAX_ELEMS - size_) {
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
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] T* begin() noexcept { return data_; }
    [[nodiscard]] T* end() noexcept { return data_ + size_; }
    [[nodiscard]] const T* begin() const noexcept { return data_; }
    [[nodiscard]] const T* end() const noexcept { return data_ + size_; }

    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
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
        cap_ = target;
        return true;
    }

    compile_arena* arena_ = nullptr;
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
struct arena_key_hash {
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
            static_assert(!sizeof(K), "Provide custom Hash functor for arena_hash_map key type");
            return 0;
        }
    }
};

struct empty_val {};

template <typename K, typename V>
struct arena_slot {
    K key;
    V val;
    uint8_t occupied;
};

template <typename K>
struct arena_slot<K, empty_val> {
    K key;
    uint8_t occupied;
};

} // namespace detail

template <typename K, typename V, typename Hash = detail::arena_key_hash<K>>
class arena_hash_map {
    static_assert(std::is_trivially_copyable_v<K> && std::is_trivially_destructible_v<K>,
                  "arena_hash_map key must be trivially copyable and destructible");
    static_assert(std::is_trivially_copyable_v<V> && std::is_trivially_destructible_v<V>,
                  "arena_hash_map val must be trivially copyable and destructible");
    using slot_type = detail::arena_slot<K, V>;

public:
    arena_hash_map() noexcept = default;
    explicit arena_hash_map(compile_arena& arena) noexcept : arena_(&arena) {}

    arena_hash_map(const arena_hash_map&) = delete;
    arena_hash_map& operator=(const arena_hash_map&) = delete;

    arena_hash_map(arena_hash_map&& other) noexcept
        : arena_(other.arena_),
          slots_(std::exchange(other.slots_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          cap_(std::exchange(other.cap_, 0)) {}

    arena_hash_map& operator=(arena_hash_map&& other) noexcept {
        if (this != &other) {
            arena_ = other.arena_;
            slots_ = std::exchange(other.slots_, nullptr);
            size_ = std::exchange(other.size_, 0);
            cap_ = std::exchange(other.cap_, 0);
        }
        return *this;
    }

    ~arena_hash_map() = default;

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] V* find(const K& key) noexcept
        requires(!std::is_same_v<V, detail::empty_val>)
    {
        slot_type* s = find_slot(key);
        return s ? &s->val : nullptr;
    }

    [[nodiscard]] const V* find(const K& key) const noexcept
        requires(!std::is_same_v<V, detail::empty_val>)
    {
        const slot_type* s = find_slot(key);
        return s ? &s->val : nullptr;
    }

    [[nodiscard]] bool contains(const K& key) const noexcept { return find_slot(key) != nullptr; }

    [[nodiscard]] bool insert(const K& key, [[maybe_unused]] const V& val) noexcept {
        slot_type* dst = find_slot(key);
        if (!dst) {
            if (cap_ == 0 || (size_ + 1u) > (cap_ >> 1u)) {
                if (cap_ > (std::numeric_limits<size_t>::max() >> 1u)) {
                    if (arena_) arena_->mark_oom();
                    return false;
                }
                if (!rehash(cap_ == 0 ? 16u : (cap_ << 1u))) return false;
            }
            dst = probe(slots_, cap_, key);
            dst->key = key;
            dst->occupied = 1u;
            ++size_;
        }
        if constexpr (!std::is_same_v<V, detail::empty_val>) dst->val = val;
        return true;
    }

    template <typename Fn>
    void for_each(Fn&& fn) const
        requires(!std::is_same_v<V, detail::empty_val>)
    {
        for (size_t i = 0; i < cap_; ++i) {
            if (slots_[i].occupied) fn(slots_[i].key, slots_[i].val);
        }
    }

private:
    template <typename SlotT>
    [[nodiscard]] static SlotT* probe(SlotT* base, size_t cap, const K& key) noexcept {
        const size_t mask = cap - 1u;
        size_t idx = static_cast<size_t>(Hash{}(key)) & mask;
        while (base[idx].occupied && !(base[idx].key == key)) idx = (idx + 1u) & mask;
        return &base[idx];
    }

    [[nodiscard]] slot_type* find_slot(const K& key) noexcept {
        if (size_ == 0 || cap_ == 0) return nullptr;
        slot_type* s = probe(slots_, cap_, key);
        return s->occupied ? s : nullptr;
    }

    [[nodiscard]] const slot_type* find_slot(const K& key) const noexcept {
        if (size_ == 0 || cap_ == 0) return nullptr;
        const slot_type* s = probe(static_cast<const slot_type*>(slots_), cap_, key);
        return s->occupied ? s : nullptr;
    }

    [[nodiscard]] bool rehash(size_t new_cap) noexcept {
        if (!arena_) return false;
        auto sp = arena_->alloc_array<slot_type>(new_cap);
        if (sp.empty()) return false;
        std::memset(sp.data(), 0, sp.size_bytes());
        for (size_t i = 0; i < cap_; ++i) {
            if (slots_[i].occupied) *probe(sp.data(), new_cap, slots_[i].key) = slots_[i];
        }
        slots_ = sp.data();
        cap_ = new_cap;
        return true;
    }

    compile_arena* arena_ = nullptr;
    slot_type* slots_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

template <typename K, typename Hash = detail::arena_key_hash<K>>
class arena_hash_set {
public:
    arena_hash_set() noexcept = default;
    explicit arena_hash_set(compile_arena& arena) noexcept : map_(arena) {}

    [[nodiscard]] bool insert(const K& key) noexcept { return map_.insert(key, {}); }
    [[nodiscard]] bool contains(const K& key) const noexcept { return map_.contains(key); }
    [[nodiscard]] size_t size() const noexcept { return map_.size(); }
    [[nodiscard]] bool empty() const noexcept { return map_.empty(); }

private:
    arena_hash_map<K, detail::empty_val, Hash> map_;
};

} // namespace v16::substrate
