// SPDX-License-Identifier: MIT
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace {

std::int64_t bitmix_loop(std::int64_t n, std::int64_t seed_bias = 0) noexcept {
    std::int64_t acc = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        acc += ((i + seed_bias) * 3) ^ (i >> 1);
    }
    return acc;
}

std::int64_t nested_grid(std::int64_t n, std::int64_t m, std::int64_t seed_bias = 0) noexcept {
    std::int64_t total = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t j = 0; j < m; ++j) {
            if ((i + j) & 1) {
                total += (i + seed_bias) * j;
            } else {
                total -= i + j + seed_bias;
            }
        }
    }
    return total;
}

double trig_energy(std::int64_t n, double step) noexcept {
    double acc = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i) * step + 0.1;
        acc += std::sin(x) * std::cos(x) + std::sqrt(x);
    }
    return acc;
}

double dot_f64_scalar(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> a,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> b) noexcept {
    const std::size_t n = std::min(a.shape(0), b.shape(0));
    const double* pa = a.data();
    const double* pb = b.data();
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += pa[i] * pb[i];
    }
    return acc;
}

std::size_t count_byte_scalar(nb::bytes buf, std::uint8_t needle) noexcept {
    const auto* p = reinterpret_cast<const std::uint8_t*>(buf.c_str());
    const std::size_t n = buf.size();
    std::size_t c = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] == needle) ++c;
    }
    return c;
}

struct CppOrder {
    double score;
    double bonus;
    std::int64_t tag;
};

using KeyCallbackFn = double (*)(const CppOrder*);

[[gnu::noinline]] double default_order_key(const CppOrder* o) {
    return o->score * 0.8 + o->bonus;
}

class OrderBatch {
public:
    OrderBatch(const std::vector<std::tuple<double, double, std::int64_t>>& items, std::size_t copies)
        : items_(items.size()) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            items_[i] = CppOrder{std::get<0>(items[i]), std::get<1>(items[i]), std::get<2>(items[i])};
        }
        reset(copies);
    }

    void reset(std::size_t copies) {
        batches_.resize(copies);
        for (auto& vec : batches_) {
            vec.resize(items_.size());
            for (std::size_t i = 0; i < items_.size(); ++i) {
                vec[i] = &items_[i];
            }
        }
    }

    void sort_all() {
        volatile KeyCallbackFn cb = &default_order_key;
        KeyCallbackFn key_fn = cb;
        for (auto& vec : batches_) {
            std::stable_sort(vec.begin(), vec.end(), [key_fn](const CppOrder* a, const CppOrder* b) {
                return key_fn(a) < key_fn(b);
            });
        }
    }

    std::vector<std::int64_t> summary_tags() const {
        if (batches_.empty() || batches_.back().empty()) return {};
        const auto& arr = batches_.back();
        const std::size_t n = arr.size();
        const std::size_t k = std::min<std::size_t>(n, 128);
        std::int64_t acc = 0;
        for (std::size_t i = 0; i < k; ++i) {
            acc += arr[i]->tag * static_cast<std::int64_t>(i + 1);
        }
        return {arr.front()->tag, arr[n / 2]->tag, arr.back()->tag, acc};
    }

private:
    std::vector<CppOrder> items_;
    std::vector<std::vector<const CppOrder*>> batches_;
};

}  // namespace

NB_MODULE(_bench_ref, m) {
    m.doc() = "C++20 -O3 nanobind peer baseline for V16 benchmarks";
    m.def("bitmix_loop", &bitmix_loop, nb::arg("n"), nb::arg("seed_bias") = 0);
    m.def("nested_grid", &nested_grid, nb::arg("n"), nb::arg("m"), nb::arg("seed_bias") = 0);
    m.def("trig_energy", &trig_energy, nb::arg("n"), nb::arg("step"));
    m.def("dot_f64_scalar", &dot_f64_scalar, nb::arg("a"), nb::arg("b"));
    m.def("count_byte_scalar", &count_byte_scalar, nb::arg("buf"), nb::arg("needle"));
    nb::class_<OrderBatch>(m, "OrderBatch")
        .def(nb::init<const std::vector<std::tuple<double, double, std::int64_t>>&, std::size_t>(),
             nb::arg("items"), nb::arg("copies") = 1)
        .def("reset", &OrderBatch::reset)
        .def("sort_all", &OrderBatch::sort_all)
        .def("summary_tags", &OrderBatch::summary_tags);
}
