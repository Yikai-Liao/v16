#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {

int64_t cpp_bitmix_loop(int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; ++i) {
        acc += (i * 3) ^ (i >> 1);
    }
    return acc;
}

int64_t cpp_nested_grid(int64_t n, int64_t m) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            if ((i + j) & 1) {
                total += i * j;
            } else {
                total -= i + j;
            }
        }
    }
    return total;
}

double cpp_trig_energy(int64_t n, double step) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double x = static_cast<double>(i) * step + 0.1;
        acc += std::sin(x) * std::cos(x) + std::sqrt(x);
    }
    return acc;
}

double cpp_dot_f64_scalar(const double* a, const double* b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

size_t cpp_count_byte_scalar(const uint8_t* buf, size_t n, uint8_t needle) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        if (buf[i] == needle) ++c;
    }
    return c;
}

struct CppOrder {
    double score;
    double bonus;
    int64_t tag;
};

using KeyCallbackFn = double (*)(const CppOrder*);

__attribute__((noinline)) double default_order_key(const CppOrder* o) {
    return o->score * 0.8 + o->bonus;
}

void cpp_init_order_ptrs(const CppOrder* src, const CppOrder** dst_ptrs, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst_ptrs[i] = &src[i];
    }
}

// Mirrors a precompiled C++/V8 sort taking an opaque runtime key callback per comparison
void cpp_stable_sort_with_callback(const CppOrder** ptrs, size_t n) {
    volatile KeyCallbackFn cb = &default_order_key;
    KeyCallbackFn key_fn = cb;
    std::stable_sort(ptrs, ptrs + n, [key_fn](const CppOrder* a, const CppOrder* b) {
        return key_fn(a) < key_fn(b);
    });
}

} // extern "C"
