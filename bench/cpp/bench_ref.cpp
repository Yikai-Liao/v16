// SPDX-License-Identifier: MIT
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <limits>
#include <queue>
#include <string>
#include <nanobind/stl/string.h>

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

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=off")]]
#endif
double dot_f64_scalar(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> a,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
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

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::noinline, gnu::optimize("fp-contract=off")]]
#else
[[gnu::noinline]]
#endif
double default_order_key(const CppOrder* o) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return o->score * 0.8 + o->bonus;
}

class OrderBatch {
public:
    OrderBatch(const std::vector<std::tuple<double, double, std::int64_t>>& items,
               std::size_t copies)
        : items_(items.size()), decorated_(items.size()) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            items_[i] = CppOrder{
                std::get<0>(items[i]), std::get<1>(items[i]), std::get<2>(items[i])};
        }
        reset_epoch(copies, 0U);
    }

    void reset(std::size_t copies) { reset_epoch(copies, 0U); }

    void reset_epoch(std::size_t copies, std::size_t seq_base) {
        const std::size_t n = items_.size();
        batch_storage_.resize(copies);
        batches_.resize(copies);
        decorated_.resize(n);
        for (std::size_t b = 0; b < copies; ++b) {
            auto& store = batch_storage_[b];
            store = items_;
            const std::size_t seq = seq_base + b;
            if (n > 0U && seq > 0U) {
                const std::size_t slot = (seq * 131U) % n;
                const double delta =
                    static_cast<double>(((seq * 17U) % 97U) + 1U) * 0.125;
                store[slot].bonus += delta;
            }
            auto& vec = batches_[b];
            vec.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                vec[i] = &store[i];
            }
        }
    }

    void sort_all() {
        volatile KeyCallbackFn cb = &default_order_key;
        KeyCallbackFn key_fn = cb;
        for (auto& vec : batches_) {
            const std::size_t n = vec.size();
            for (std::size_t i = 0; i < n; ++i) {
                decorated_[i] = {key_fn(vec[i]), vec[i]};
            }
            std::stable_sort(
                decorated_.begin(),
                decorated_.begin() + static_cast<std::ptrdiff_t>(n),
                [](const KeyPair& a, const KeyPair& b) { return a.first < b.first; });
            for (std::size_t i = 0; i < n; ++i) {
                vec[i] = decorated_[i].second;
            }
        }
    }

    std::vector<std::int64_t> summary_tags_at(std::size_t copy_idx) const {
        if (copy_idx >= batches_.size() || batches_[copy_idx].empty()) return {};
        const auto& arr = batches_[copy_idx];
        std::uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (std::size_t i = 0; i < arr.size(); ++i) {
            const auto term =
                static_cast<std::uint64_t>(arr[i]->tag) + static_cast<std::uint64_t>(i + 1U);
            h = ((h * 1315423911ULL) ^ term) & 0x7FFFFFFFFFFFFFFFULL;
        }
        const std::size_t n = arr.size();
        return {arr.front()->tag,
                arr[n / 2]->tag,
                arr.back()->tag,
                static_cast<std::int64_t>(h)};
    }

    std::vector<std::int64_t> summary_tags() const {
        if (batches_.empty()) return {};
        return summary_tags_at(batches_.size() - 1U);
    }

private:
    using KeyPair = std::pair<double, const CppOrder*>;
    std::vector<CppOrder> items_;
    std::vector<std::vector<CppOrder>> batch_storage_;
    std::vector<std::vector<const CppOrder*>> batches_;
    std::vector<KeyPair> decorated_;
};

// ----------------------------------------------------------------------------
// Isomorphic C++20 -O3 SMF Format-1 Roundtrip Peer (symusic-style)
// ----------------------------------------------------------------------------
struct CppMidiNote {
    std::int32_t velocity;
    std::int32_t pitch;
    std::int32_t start;
    std::int32_t end;
};

struct CppMidiControl {
    std::int32_t time;
    std::int32_t number;
    std::int32_t value;
};

struct CppMidiTempo {
    std::int32_t time;
    double tempo;
};

struct CppMidiPitchBend {
    std::int32_t time;
    std::int32_t value;
};

struct CppMidiWireEvent {
    std::int32_t tick;
    std::uint8_t priority;
    std::uint8_t status;
    std::uint16_t data;
};

struct CppMidiTrack {
    std::uint8_t channel = 0;
    std::vector<CppMidiNote> notes;
    std::vector<CppMidiControl> controls;
    std::vector<CppMidiPitchBend> bends;
};

inline std::uint32_t read_be32(const std::uint8_t* p) noexcept {
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

inline std::uint16_t read_be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(
        (static_cast<std::uint16_t>(p[0]) << 8) | static_cast<std::uint16_t>(p[1]));
}

inline void write_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

inline void write_be16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

inline void write_vlq(std::vector<std::uint8_t>& out, std::uint32_t delta) {
    if (delta < 0x80U) {
        out.push_back(static_cast<std::uint8_t>(delta));
    } else if (delta < 0x4000U) {
        out.push_back(static_cast<std::uint8_t>(((delta >> 7) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(delta & 0x7FU));
    } else if (delta < 0x200000U) {
        out.push_back(static_cast<std::uint8_t>(((delta >> 14) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(((delta >> 7) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(delta & 0x7FU));
    } else {
        out.push_back(static_cast<std::uint8_t>(((delta >> 21) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(((delta >> 14) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(((delta >> 7) & 0x7FU) | 0x80U));
        out.push_back(static_cast<std::uint8_t>(delta & 0x7FU));
    }
}

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=off")]]
#endif
std::tuple<nb::bytes, std::int64_t, std::uint64_t, double> midi_smf_roundtrip(nb::bytes smf_data) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto* data = reinterpret_cast<const std::uint8_t*>(smf_data.c_str());
    const std::size_t total_len = smf_data.size();
    if (total_len < 14 || std::memcmp(data, "MThd", 4) != 0) {
        return {nb::bytes("", 0), 0, 0ULL, 0.0};
    }

    const std::uint32_t hlen = read_be32(data + 4);
    const std::uint16_t fmt = read_be16(data + 8);
    const std::uint16_t ntracks = read_be16(data + 10);
    const std::uint16_t tpq = read_be16(data + 12);
    if (hlen < 6U || tpq == 0U || 8U + static_cast<std::size_t>(hlen) > total_len) {
        return {nb::bytes("", 0), 0, 0ULL, 0.0};
    }
    std::size_t pos = 8U + static_cast<std::size_t>(hlen);

    std::vector<CppMidiTempo> tempos;
    tempos.reserve(32);
    std::vector<CppMidiTrack> tracks;
    if (ntracks > 1) tracks.reserve(ntracks - 1);

    std::array<std::vector<std::pair<std::int32_t, std::int32_t>>, 16 * 128> active;
    std::vector<std::uint16_t> touched_keys;
    touched_keys.reserve(256);

    for (std::uint16_t t_idx = 0; t_idx < ntracks && pos + 8 <= total_len; ++t_idx) {
        if (std::memcmp(data + pos, "MTrk", 4) != 0) break;
        const std::uint32_t trk_len = read_be32(data + pos + 4);
        pos += 8;
        const std::size_t end_pos = std::min(total_len, pos + static_cast<std::size_t>(trk_len));

        std::int32_t tick = 0;
        std::uint8_t running_status = 0;
        int track_ch = -1;

        CppMidiTrack trk;
        if (t_idx > 0) {
            trk.notes.reserve(1536);
            trk.controls.reserve(384);
            trk.bends.reserve(192);
        }

        for (const std::uint16_t k : touched_keys) {
            active[k].clear();
        }
        touched_keys.clear();

        while (pos < end_pos) {
            std::uint32_t delta = 0;
            while (pos < end_pos) {
                const std::uint8_t b = data[pos++];
                delta = (delta << 7) | (b & 0x7FU);
                if ((b & 0x80U) == 0U) break;
            }
            tick += static_cast<std::int32_t>(delta);
            if (pos >= end_pos) break;

            std::uint8_t st = data[pos];
            if (st < 0x80U) {
                st = running_status;
            } else {
                ++pos;
                if (st < 0xF0U) {
                    running_status = st;
                }
            }

            if (st == 0xFFU) {
                if (pos >= end_pos) break;
                const std::uint8_t mtype = data[pos++];
                std::uint32_t mlen = 0;
                while (pos < end_pos) {
                    const std::uint8_t b = data[pos++];
                    mlen = (mlen << 7) | (b & 0x7FU);
                    if ((b & 0x80U) == 0U) break;
                }
                if (mtype == 0x51U && mlen == 3U && pos + 3 <= end_pos) {
                    const std::uint32_t mpq = (static_cast<std::uint32_t>(data[pos]) << 16) |
                                              (static_cast<std::uint32_t>(data[pos + 1]) << 8) |
                                              static_cast<std::uint32_t>(data[pos + 2]);
                    if (mpq > 0U) {
                        tempos.push_back(CppMidiTempo{tick, 60000000.0 / static_cast<double>(mpq)});
                    }
                }
                pos = std::min(end_pos, pos + static_cast<std::size_t>(mlen));
                if (mtype == 0x2FU) break;
            } else if (st == 0xF0U || st == 0xF7U) {
                std::uint32_t slen = 0;
                while (pos < end_pos) {
                    const std::uint8_t b = data[pos++];
                    slen = (slen << 7) | (b & 0x7FU);
                    if ((b & 0x80U) == 0U) break;
                }
                pos = std::min(end_pos, pos + static_cast<std::size_t>(slen));
            } else {
                const std::uint8_t msg = static_cast<std::uint8_t>(st & 0xF0U);
                const std::uint8_t ch = static_cast<std::uint8_t>(st & 0x0FU);
                if (track_ch < 0) track_ch = static_cast<int>(ch);

                if (msg == 0x90U) {
                    if (pos + 2 > end_pos) break;
                    const std::uint8_t pitch = data[pos++];
                    const std::uint8_t vel = data[pos++];
                    const std::uint16_t key = static_cast<std::uint16_t>((static_cast<std::uint16_t>(ch) << 7) | (pitch & 0x7FU));
                    auto& stk = active[key];
                    if (vel > 0U) {
                        if (stk.empty()) touched_keys.push_back(key);
                        stk.emplace_back(tick, static_cast<std::int32_t>(vel));
                    } else if (!stk.empty()) {
                        const auto [s_tick, s_vel] = stk.back();
                        stk.pop_back();
                        trk.notes.push_back(CppMidiNote{s_vel, static_cast<std::int32_t>(pitch), s_tick, tick});
                    }
                } else if (msg == 0x80U) {
                    if (pos + 2 > end_pos) break;
                    const std::uint8_t pitch = data[pos++];
                    ++pos;  // release velocity
                    const std::uint16_t key = static_cast<std::uint16_t>((static_cast<std::uint16_t>(ch) << 7) | (pitch & 0x7FU));
                    auto& stk = active[key];
                    if (!stk.empty()) {
                        const auto [s_tick, s_vel] = stk.back();
                        stk.pop_back();
                        trk.notes.push_back(CppMidiNote{s_vel, static_cast<std::int32_t>(pitch), s_tick, tick});
                    }
                } else if (msg == 0xB0U) {
                    if (pos + 2 > end_pos) break;
                    const std::int32_t num = static_cast<std::int32_t>(data[pos++]);
                    const std::int32_t val = static_cast<std::int32_t>(data[pos++]);
                    trk.controls.push_back(CppMidiControl{tick, num, val});
                } else if (msg == 0xE0U) {
                    if (pos + 2 > end_pos) break;
                    const std::int32_t lsb = static_cast<std::int32_t>(data[pos++]);
                    const std::int32_t msb = static_cast<std::int32_t>(data[pos++]);
                    trk.bends.push_back(CppMidiPitchBend{tick, ((msb << 7) | lsb) - 8192});
                } else if (msg == 0xC0U || msg == 0xD0U) {
                    pos = std::min(end_pos, pos + 1);
                } else {
                    pos = std::min(end_pos, pos + 2);
                }
            }
        }
        pos = end_pos;
        if (t_idx > 0) {
            trk.channel = static_cast<std::uint8_t>(track_ch < 0 ? 0 : track_ch);
            tracks.push_back(std::move(trk));
        }
    }

    if (tempos.empty()) {
        tempos.push_back(CppMidiTempo{0, 120.0});
    }
    std::stable_sort(tempos.begin(), tempos.end(), [](const CppMidiTempo& a, const CppMidiTempo& b) {
        return a.time < b.time;
    });

    const std::size_t n_segs = tempos.size();
    std::vector<std::int32_t> seg_ticks(n_segs);
    std::vector<double> seg_spt(n_segs);
    std::vector<double> seg_secs(n_segs, 0.0);
    const double tpq_d = static_cast<double>(tpq);
    for (std::size_t k = 0; k < n_segs; ++k) {
        seg_ticks[k] = tempos[k].time;
        seg_spt[k] = 60.0 / (tempos[k].tempo * tpq_d);
        if (k > 0) {
            seg_secs[k] = seg_secs[k - 1] + static_cast<double>(seg_ticks[k] - seg_ticks[k - 1]) * seg_spt[k - 1];
        }
    }

    std::vector<std::uint8_t> out;
    out.reserve(total_len + 256);
    out.insert(out.end(), {'M', 'T', 'h', 'd'});
    write_be32(out, 6U);
    write_be16(out, fmt);
    write_be16(out, static_cast<std::uint16_t>(tracks.size() + 1));
    write_be16(out, tpq);

    // Track 0: tempo conductor track
    std::vector<std::uint8_t> trk_buf;
    trk_buf.reserve(4096);
    std::int32_t prev_tempo_tick = 0;
    for (const auto& t : tempos) {
        const std::uint32_t delta = static_cast<std::uint32_t>(t.time - prev_tempo_tick);
        prev_tempo_tick = t.time;
        write_vlq(trk_buf, delta);
        const std::uint32_t mpq = static_cast<std::uint32_t>(60000000.0 / t.tempo + 0.5);
        trk_buf.push_back(0xFFU);
        trk_buf.push_back(0x51U);
        trk_buf.push_back(0x03U);
        trk_buf.push_back(static_cast<std::uint8_t>((mpq >> 16) & 0xFFU));
        trk_buf.push_back(static_cast<std::uint8_t>((mpq >> 8) & 0xFFU));
        trk_buf.push_back(static_cast<std::uint8_t>(mpq & 0xFFU));
    }
    trk_buf.insert(trk_buf.end(), {0x00U, 0xFFU, 0x2FU, 0x00U});
    out.insert(out.end(), {'M', 'T', 'r', 'k'});
    write_be32(out, static_cast<std::uint32_t>(trk_buf.size()));
    out.insert(out.end(), trk_buf.begin(), trk_buf.end());

    std::int64_t total_notes = 0;
    std::uint64_t note_hash = 0;
    double total_dur_sec = 0.0;
    std::vector<CppMidiWireEvent> events;

    for (auto& trk : tracks) {
        std::stable_sort(trk.notes.begin(), trk.notes.end(), [](const CppMidiNote& a, const CppMidiNote& b) {
            if (a.start != b.start) return a.start < b.start;
            if (a.pitch != b.pitch) return a.pitch < b.pitch;
            if (a.end != b.end) return a.end < b.end;
            return a.velocity < b.velocity;
        });

        std::size_t seg_idx = 0;
        for (const auto& n : trk.notes) {
            while (seg_idx + 1 < n_segs && seg_ticks[seg_idx + 1] <= n.start) {
                ++seg_idx;
            }
            const double start_sec = seg_secs[seg_idx] +
                                     static_cast<double>(n.start - seg_ticks[seg_idx]) * seg_spt[seg_idx];
            std::size_t e_idx = seg_idx;
            while (e_idx + 1 < n_segs && seg_ticks[e_idx + 1] <= n.end) {
                ++e_idx;
            }
            const double end_sec = seg_secs[e_idx] +
                                   static_cast<double>(n.end - seg_ticks[e_idx]) * seg_spt[e_idx];
            total_dur_sec += (end_sec - start_sec);
            const std::uint64_t term = static_cast<std::uint64_t>(n.start) ^
                                       (static_cast<std::uint64_t>(n.end) << 1) ^
                                       (static_cast<std::uint64_t>(n.pitch) << 8) ^
                                       static_cast<std::uint64_t>(n.velocity);
            note_hash = note_hash * 1315423911ULL + term;
            ++total_notes;
        }

        events.clear();
        events.reserve(trk.notes.size() * 2 + trk.controls.size() + trk.bends.size());
        const std::uint8_t ch = trk.channel;
        const std::uint8_t st_on = static_cast<std::uint8_t>(0x90U | ch);
        const std::uint8_t st_off = static_cast<std::uint8_t>(0x80U | ch);
        const std::uint8_t st_cc = static_cast<std::uint8_t>(0xB0U | ch);
        const std::uint8_t st_pb = static_cast<std::uint8_t>(0xE0U | ch);

        for (const auto& n : trk.notes) {
            events.push_back(CppMidiWireEvent{
                n.start, 3U, st_on, static_cast<std::uint16_t>((n.pitch << 8) | n.velocity)});
            events.push_back(CppMidiWireEvent{
                n.end, 0U, st_off, static_cast<std::uint16_t>(n.pitch << 8)});
        }
        for (const auto& c : trk.controls) {
            events.push_back(CppMidiWireEvent{
                c.time, 1U, st_cc, static_cast<std::uint16_t>((c.number << 8) | c.value)});
        }
        for (const auto& pb : trk.bends) {
            const std::int32_t raw = pb.value + 8192;
            const std::uint16_t packed = static_cast<std::uint16_t>(((raw & 0x7F) << 8) | ((raw >> 7) & 0x7F));
            events.push_back(CppMidiWireEvent{pb.time, 2U, st_pb, packed});
        }

        std::stable_sort(events.begin(), events.end(), [](const CppMidiWireEvent& a, const CppMidiWireEvent& b) {
            if (a.tick != b.tick) return a.tick < b.tick;
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.data < b.data;
        });

        trk_buf.clear();
        std::int32_t prev_tick = 0;
        int prev_status = -1;
        for (const auto& ev : events) {
            const std::uint32_t delta = static_cast<std::uint32_t>(ev.tick - prev_tick);
            prev_tick = ev.tick;
            write_vlq(trk_buf, delta);
            if (static_cast<int>(ev.status) != prev_status) {
                trk_buf.push_back(ev.status);
                prev_status = static_cast<int>(ev.status);
            }
            trk_buf.push_back(static_cast<std::uint8_t>((ev.data >> 8) & 0xFFU));
            trk_buf.push_back(static_cast<std::uint8_t>(ev.data & 0xFFU));
        }
        trk_buf.insert(trk_buf.end(), {0x00U, 0xFFU, 0x2FU, 0x00U});

        out.insert(out.end(), {'M', 'T', 'r', 'k'});
        write_be32(out, static_cast<std::uint32_t>(trk_buf.size()));
        out.insert(out.end(), trk_buf.begin(), trk_buf.end());
    }

    return {nb::bytes(reinterpret_cast<const char*>(out.data()), out.size()), total_notes, note_hash, total_dur_sec};
}

// ----------------------------------------------------------------------------
// Isomorphic C++20 -O3 Narrow-Int Piano-Roll + Arrow Validity Bitmap RMW Peer
// ----------------------------------------------------------------------------
std::int64_t pianoroll_arrow_rmw(
    nb::ndarray<const std::int16_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> starts,
    nb::ndarray<const std::int16_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ends,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> pitches,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> velocities,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> note_valid,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> frame_valid,
    nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> roll_vel,
    nb::ndarray<std::int16_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> roll_acc,
    std::size_t note_offset,
    std::size_t n_notes,
    std::size_t n_pitches,
    std::size_t stride,
    std::size_t frame_offset,
    std::size_t active_frames) {
    if (n_notes > starts.shape(0) || note_offset > starts.shape(0) - n_notes) {
        throw std::invalid_argument("pianoroll_arrow_rmw: note slice out of bounds");
    }
    const std::size_t max_note_idx = note_offset + n_notes;
    if (ends.shape(0) < max_note_idx || pitches.shape(0) < max_note_idx ||
        velocities.shape(0) < max_note_idx || note_valid.shape(0) < (max_note_idx + 7U) / 8U) {
        throw std::invalid_argument("pianoroll_arrow_rmw: input note arrays too short");
    }
    if (active_frames > stride || frame_offset > stride - active_frames) {
        throw std::invalid_argument("pianoroll_arrow_rmw: frame slice exceeds stride");
    }
    const std::size_t end_frame = frame_offset + active_frames;
    if (frame_valid.shape(0) < (end_frame + 7U) / 8U) {
        throw std::invalid_argument("pianoroll_arrow_rmw: frame_valid bitmap too short");
    }
    if (stride > 0U && n_pitches > roll_vel.shape(0) / stride) {
        throw std::invalid_argument("pianoroll_arrow_rmw: roll_vel buffer too short");
    }
    const std::size_t roll_cells = n_pitches * stride;
    if (roll_vel.shape(0) < roll_cells || roll_acc.shape(0) < roll_cells) {
        throw std::invalid_argument("pianoroll_arrow_rmw: roll buffers too short");
    }

    const std::int16_t* p_starts = starts.data();
    const std::int16_t* p_ends = ends.data();
    const std::uint8_t* p_pitches = pitches.data();
    const std::uint8_t* p_vels = velocities.data();
    const std::uint8_t* p_nvalid = note_valid.data();
    const std::uint8_t* p_fvalid = frame_valid.data();
    std::uint8_t* p_rvel = roll_vel.data();
    std::int16_t* p_racc = roll_acc.data();

    std::memset(p_rvel, 0, roll_vel.shape(0) * sizeof(std::uint8_t));
    std::memset(p_racc, 0, roll_acc.shape(0) * sizeof(std::int16_t));

    // Phase A: Arrow-masked sparse piano-roll rasterization (uint8 max + int16 saturating RMW)
    for (std::size_t i = 0; i < n_notes; ++i) {
        const std::size_t idx_n = note_offset + i;
        if ((p_nvalid[idx_n >> 3] >> (idx_n & 7U)) & 1U) {
            const std::int16_t s_raw = p_starts[idx_n];
            const std::int16_t e_raw = p_ends[idx_n];
            const std::size_t pitch = static_cast<std::size_t>(p_pitches[idx_n]);
            if (s_raw < 0 || e_raw < s_raw || static_cast<std::size_t>(e_raw) > stride ||
                pitch >= n_pitches) {
                throw std::invalid_argument("pianoroll_arrow_rmw: note coordinates out of bounds");
            }
            const std::size_t s = static_cast<std::size_t>(s_raw);
            const std::size_t e = static_cast<std::size_t>(e_raw);
            const std::size_t row = pitch * stride;
            const std::uint8_t v = p_vels[idx_n];
            for (std::size_t t = s; t < e; ++t) {
                const std::size_t cell = row + t;
                if (v > p_rvel[cell]) {
                    p_rvel[cell] = v;
                }
                const std::int32_t cur = static_cast<std::int32_t>(p_racc[cell]) + static_cast<std::int32_t>(v);
                p_racc[cell] = static_cast<std::int16_t>(cur < 32000 ? cur : 32000);
            }
        }
    }

    // Phase B: Strided narrow-integer RMW accumulation with Arrow frame validity bitmap
    std::int64_t chk = 0;
    for (std::size_t p = 0; p < n_pitches; ++p) {
        const std::size_t row = p * stride;
        const std::int64_t w = static_cast<std::int64_t>((p & 15U) + 1U);
        for (std::size_t t = frame_offset; t < end_frame; ++t) {
            if ((p_fvalid[t >> 3] >> (t & 7U)) & 1U) {
                const std::size_t cell = row + t;
                const std::int32_t nv =
                    (static_cast<std::int32_t>(p_racc[cell]) + static_cast<std::int32_t>(p_rvel[cell])) >> 1;
                p_racc[cell] = static_cast<std::int16_t>(nv);
                chk += static_cast<std::int64_t>(nv) * w;
            }
        }
    }
    return chk;
}

// ----------------------------------------------------------------------------
// Thin Thread-Safe C-Extension Boundary Helper for interop/c_boundary_mix
// ----------------------------------------------------------------------------
std::int64_t c_boundary_mix_window(
    nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> buf,
    std::size_t start,
    std::size_t count,
    std::int64_t acc) noexcept {
    const std::size_t n = buf.shape(0);
    if (start >= n) return acc;
    const std::size_t end = std::min(n, start + count);
    const std::int64_t* p = buf.data();
    std::uint64_t u = static_cast<std::uint64_t>(acc);
    for (std::size_t i = start; i < end; ++i) {
        u = (u * 6364136223846793005ULL + static_cast<std::uint64_t>(p[i]) + 1442695040888963407ULL) &
            0x7FFFFFFFFFFFFFFFULL;
    }
    return static_cast<std::int64_t>(u);
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("fp-contract=off")
#endif

std::int64_t int64_multiword_mix(std::int64_t seed, std::int64_t n) {
    std::int64_t acc = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const auto x = (std::int64_t{1} << 32) + seed + i;
        acc += ((x * 3) ^ (x >> 1)) & ((std::int64_t{1} << 50) - 1);
    }
    return acc;
}

nb::tuple floor_divmod_int_and_f64(std::int64_t seed, std::int64_t n) {
    std::int64_t acc = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const auto x = i - seed;
        for (const std::int64_t d : {7, -8}) {
            auto q = x / d;
            auto r = x % d;
            if (r != 0 && (r < 0) != (d < 0)) { --q; r += d; }
            acc += q + r;
        }
    }
    return nb::make_tuple(acc, 9.0, -0.0);
}

nb::tuple f64_ieee_signed_zero_nan(std::int64_t seed, std::int64_t n) {
    double total = static_cast<double>(seed);
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (std::int64_t i = 0; i < n; ++i) total += -0.0;
    return nb::make_tuple(total, -1.0, true, tiny);
}

double libm_frame_pure(std::int64_t seed, std::int64_t n) {
    double acc = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(seed % 4093 + i + 1) * 0.0001;
        acc += std::sqrt(x) + std::sin(x) + std::cos(x) + std::exp(-x) + std::hypot(x, 0.5);
    }
    return acc;
}

nb::tuple slotted_dataclass(std::int64_t seed) {
    double x = static_cast<double>(seed) * 0.125, y = 0.5;
    for (int i = 0; i < 256; ++i) { x += y; y = i * 0.125; }
    return nb::make_tuple(x, y);
}

double virtual_obj_zero_escape(std::int64_t seed) {
    double acc = 0;
    for (int i = 0; i < 256; ++i) {
        const double x = static_cast<double>(seed + i) * 0.125, y = i * 0.25;
        acc += x * x + y * y;
    }
    return acc;
}

nb::bytes bytes_bytearray_bitstream(std::int64_t seed) {
    std::array<unsigned char, 1024> dest{};
    for (std::size_t i = 0; i < dest.size(); ++i) {
        const auto x = static_cast<unsigned char>(seed + static_cast<std::int64_t>(i * 13));
        dest[i] = static_cast<unsigned char>((x << 1) | (x >> 7));
    }
    return nb::bytes(dest.data(), dest.size());
}

template <typename T>
nb::bytes stream_t(std::int64_t seed, std::size_t n, const std::string& regime) {
    std::vector<T> output(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto index = regime == "strided_2d" ? i * 2 : i;
        const T x = static_cast<T>(static_cast<double>(seed % 4093 + static_cast<std::int64_t>(index % 97)) * 0.125);
        output[i] = static_cast<T>(static_cast<double>(x) * 1.25 + 0.5);
    }
    return nb::bytes(output.data(), output.size() * sizeof(T));
}

nb::bytes pep3118_stream(std::int64_t seed, std::size_t n, const std::string& code, const std::string& regime) {
    return code == "f" ? stream_t<float>(seed, n, regime) : stream_t<double>(seed, n, regime);
}

template <typename T>
nb::bytes narrow_t(std::int64_t seed, bool sign) {
    std::vector<T> data(1024);
    for (std::int64_t i = 0; i < 1024; ++i) {
        const auto x = (seed + i) % 61 - (sign ? 30 : 0);
        auto y = (x * 3 + 7) % 61;
        if (y < 0) y += 61;
        data[static_cast<std::size_t>(i)] = static_cast<T>(y);
    }
    return nb::bytes(data.data(), data.size() * sizeof(T));
}

nb::tuple pep3118_narrow_ints_bitmap(std::int64_t seed) {
    std::array<unsigned char, 128> bitmap{};
    for (std::size_t i = 0; i < 1024; ++i) if ((seed + static_cast<std::int64_t>(i)) % 3)
        bitmap[i >> 3] |= static_cast<unsigned char>(1U << (i & 7));
    return nb::make_tuple(nb::make_tuple(narrow_t<std::int8_t>(seed, true), narrow_t<std::uint8_t>(seed, false),
                          narrow_t<std::int16_t>(seed, true), narrow_t<std::int32_t>(seed, true)),
                          nb::bytes(bitmap.data(), bitmap.size()));
}

struct AccurateSum {
    double hi = 0.0, lo = 0.0;
    void add(double x) {
        const double t = hi + x;
        lo += std::abs(hi) >= std::abs(x) ? (hi - t) + x : (x - t) + hi;
        hi = t;
    }
    double value() const { return hi + lo; }
};

nb::tuple pylist_f64_map_seq_sum(std::int64_t seed) {
    AccurateSum a, b;
    b.add(1e16); b.add(1.0); b.add(-1e16);
    for (int i = 0; i < 1024; ++i) {
        const double x = ((i % 17) - 8) * 0.125 + static_cast<double>(seed) * 0.0001;
        const double y = x * 1.25 + 0.5;
        a.add(y); b.add(y);
    }
    return nb::make_tuple(a.value(), b.value());
}

nb::tuple awfy_mandelbrot(std::int64_t seed) {
    const int size = 32 + static_cast<int>(seed % 13);
    int sum = 0, byte = 0, bits = 0;
    for (int y = 0; y < size; ++y) {
        const double ci = 2.0 * y / size - 1.0;
        for (int x = 0; x < size; ++x) {
            double zrzr = 0, zi = 0, zizi = 0;
            const double cr = 2.0 * x / size - 1.5;
            int escape = 0;
            for (int z = 0; z < 50; ++z) {
                const double zr = zrzr - zizi + cr;
                zi = 2.0 * zr * zi + ci;
                zrzr = zr * zr; zizi = zi * zi;
                if (zrzr + zizi > 4.0) { escape = 1; break; }
            }
            byte = (byte << 1) + escape; ++bits;
            if (bits == 8) { sum ^= byte; byte = 0; bits = 0; }
            else if (x == size - 1) { byte <<= 8 - bits; sum ^= byte; byte = 0; bits = 0; }
        }
    }
    return nb::make_tuple(sum, seed);
}

nb::tuple clbg_fannkuch(std::int64_t seed) {
    constexpr int n = 6;
    std::array<int, n> perm1{}, count{};
    const int s0 = static_cast<int>((seed % n + n) % n);
    for (int i = 0; i < n; ++i) perm1[i] = (i + s0) % n;
    const int s1 = (s0 + 1 + static_cast<int>(((seed >> 3) % (n - 1) + n - 1) % (n - 1))) % n;
    std::swap(perm1[s0], perm1[s1]);
    const auto weight = static_cast<std::uint64_t>(seed * 17 + 3);
    int max_flips = 0, checksum = 0, visited = 0, r = n, sign = 1;
    std::uint64_t prefix_trace = 0;
    for (;;) {
        while (r != 1) { count[r - 1] = r; --r; }
        auto perm = perm1;
        int f = perm[0], flips = 0;
        if (f != 0) {
            while (f != 0) { std::reverse(perm.begin(), perm.begin() + f + 1); ++flips; f = perm[0]; }
            max_flips = std::max(max_flips, flips);
            checksum += sign > 0 ? flips : -flips;
        }
        if (visited < 64) prefix_trace = (prefix_trace * 131 + flips * weight + perm1[s1]) & 0x3fffffffffffffffULL;
        ++visited;
        for (;;) {
            if (r == n) return nb::make_tuple(checksum, prefix_trace, max_flips);
            const int p0 = perm1[0];
            for (int i = 0; i < r; ++i) perm1[i] = perm1[i + 1];
            perm1[r] = p0;
            --count[r];
            if (count[r] > 0) break;
            ++r;
        }
        sign = -sign;
    }
}

nb::tuple clbg_nbody(std::int64_t seed) {
    struct Body { double x, y, z, vx, vy, vz, mass; };
    std::array<Body, 5> bodies{{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0},
        {4.84143144246472090e00, -1.16032004402742839e00, -1.03622044471123109e-01, 1.66007664274403694e-03, 7.69901118419740425e-03, -6.90460016972063023e-05, 9.54791938424326609e-04},
        {8.34336671824457987e00, 4.12479856412430479e00, -4.03523417114321381e-01, -2.76742510726862411e-03, 4.99852801234917238e-03, 2.30417297573763929e-05, 2.85885980666130812e-04},
        {1.28943695621391310e01, -1.51111514016986312e01, -2.23307578892655734e-01, 2.96460137564761618e-03, 2.37847173959480950e-03, -2.96589568540237556e-05, 4.36624404335156298e-05},
        {1.53796971148509165e01, -2.59193146099879641e01, 1.79258772950371181e-01, 2.68067772490389322e-03, 1.62824170038242295e-03, -9.51592254519715870e-05, 5.15138902046611451e-05}}};
    constexpr double solar_mass = 4 * 3.141592653589793 * 3.141592653589793;
    double px = 0, py = 0, pz = 0;
    for (auto& b : bodies) {
        b.vx *= 365.24; b.vy *= 365.24; b.vz *= 365.24; b.mass *= solar_mass;
        px += b.vx * b.mass; py += b.vy * b.mass; pz += b.vz * b.mass;
    }
    bodies[0].vx = -(px / solar_mass); bodies[0].vy = -(py / solar_mass); bodies[0].vz = -(pz / solar_mass);
    const double dt = 0.01 + static_cast<double>(seed % 17) * 0.00001;
    for (int step = 0; step < 64; ++step) {
        for (std::size_t i = 0; i < bodies.size(); ++i) for (std::size_t j = i + 1; j < bodies.size(); ++j) {
            auto& a = bodies[i]; auto& b = bodies[j];
            const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double mag = dt / (d2 * std::sqrt(d2));
            a.vx -= dx * b.mass * mag; a.vy -= dy * b.mass * mag; a.vz -= dz * b.mass * mag;
            b.vx += dx * a.mass * mag; b.vy += dy * a.mass * mag; b.vz += dz * a.mass * mag;
        }
        for (auto& b : bodies) { b.x += dt * b.vx; b.y += dt * b.vy; b.z += dt * b.vz; }
    }
    double energy = 0;
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        const auto& a = bodies[i];
        energy += 0.5 * a.mass * (a.vx * a.vx + a.vy * a.vy + a.vz * a.vz);
        for (std::size_t j = i + 1; j < bodies.size(); ++j) {
            const auto& b = bodies[j];
            const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            energy -= (a.mass * b.mass) / std::sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    return nb::make_tuple(energy, seed);
}

double eval_a(std::size_t i, std::size_t j) {
    return 1.0 / static_cast<double>((i + j) * (i + j + 1) / 2 + i + 1);
}

nb::tuple clbg_spectral_norm(std::int64_t seed) {
    constexpr std::size_t n = 24;
    std::vector<double> u(n, 1.0 + static_cast<double>(seed) * 0.0001), v(n), tmp(n);
    for (std::size_t i = 0; i < n; ++i) u[i] += (i & 7) * 0.03125;
    const auto multiply = [&](const std::vector<double>& in, std::vector<double>& out) {
        for (std::size_t i = 0; i < n; ++i) {
            tmp[i] = 0;
            for (std::size_t j = 0; j < n; ++j) tmp[i] += eval_a(i, j) * in[j];
        }
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = 0;
            for (std::size_t j = 0; j < n; ++j) out[i] += eval_a(j, i) * tmp[j];
        }
    };
    for (int i = 0; i < 4; ++i) { multiply(u, v); multiply(v, u); }
    double vbv = 0, vv = 0;
    for (std::size_t i = 0; i < n; ++i) { vbv += u[i] * v[i]; vv += v[i] * v[i]; }
    return nb::make_tuple(std::sqrt(vbv / vv), vbv);
}

nb::tuple polybench_jacobi2d(std::int64_t seed) {
    constexpr std::size_t n = 18;
    std::vector<std::vector<double>> a(n, std::vector<double>(n)), b = a;
    for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < n; ++j) {
        a[i][j] = (static_cast<double>(i) * (static_cast<double>(j) + 2.0) + static_cast<double>(seed) * 0.0001) / n;
        b[i][j] = (static_cast<double>(i) * (static_cast<double>(j) + 3.0) + static_cast<double>(seed) * 0.0002) / n;
    }
    for (int step = 0; step < 4; ++step) {
        for (std::size_t i = 1; i < n - 1; ++i) for (std::size_t j = 1; j < n - 1; ++j)
            b[i][j] = 0.2 * (a[i][j] + a[i][j-1] + a[i][j+1] + a[i+1][j] + a[i-1][j]);
        for (std::size_t i = 1; i < n - 1; ++i) for (std::size_t j = 1; j < n - 1; ++j)
            a[i][j] = 0.2 * (b[i][j] + b[i][j-1] + b[i][j+1] + b[i+1][j] + b[i-1][j]);
    }
    return nb::make_tuple(nb::tuple(nb::cast(a)), nb::tuple(nb::cast(b)));
}

std::int64_t tessera_keyed_sort(std::int64_t seed) {
    std::vector<CppOrder> data;
    for (std::int64_t i = 0; i < 15000; ++i) data.push_back({static_cast<double>((seed + i * 17) % 4093) * 0.125,
        static_cast<double>((seed + i * 7) % 53) * 0.25, i});
    std::stable_sort(data.begin(), data.end(), [](const auto& a, const auto& b) { return a.score * 1.0000001 + a.bonus < b.score * 1.0000001 + b.bonus; });
    std::uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < data.size(); ++i) h = ((h * 1315423911ULL) ^ (static_cast<std::uint64_t>(data[i].tag) + i + 1)) & 0x7fffffffffffffffULL;
    return static_cast<std::int64_t>(h);
}

std::vector<std::int64_t> csr_graph_dijkstra(std::int64_t seed) {
    constexpr std::size_t n = 128;
    std::vector<std::int64_t> dist(n, std::int64_t{1} << 60);
    using Item = std::pair<std::int64_t, std::size_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> queue;
    dist[0] = 0; queue.push({0, 0});
    while (!queue.empty()) {
        const auto [cost, node] = queue.top(); queue.pop();
        if (cost != dist[node]) continue;
        for (std::size_t k = 1; k < 5; ++k) {
            const auto target = (node + k * 17) % n;
            const auto candidate = cost + 1 + (seed + static_cast<std::int64_t>(node * 13 + k * 7)) % 97;
            if (candidate < dist[target]) { dist[target] = candidate; queue.push({candidate, target}); }
        }
    }
    return dist;
}

}  // namespace

NB_MODULE(_bench_ref, m) {
    m.def("int64_multiword_mix", &int64_multiword_mix);
    m.def("floor_divmod_int_and_f64", &floor_divmod_int_and_f64);
    m.def("f64_ieee_signed_zero_nan", &f64_ieee_signed_zero_nan);
    m.def("libm_frame_pure", &libm_frame_pure);
    m.def("slotted_dataclass", &slotted_dataclass);
    m.def("virtual_obj_zero_escape", &virtual_obj_zero_escape);
    m.def("bytes_bytearray_bitstream", &bytes_bytearray_bitstream);
    m.def("pep3118_stream", &pep3118_stream);
    m.def("pep3118_narrow_ints_bitmap", &pep3118_narrow_ints_bitmap);
    m.def("pylist_f64_map_seq_sum", &pylist_f64_map_seq_sum);
    m.def("awfy_mandelbrot", &awfy_mandelbrot);
    m.def("clbg_spectral_norm", &clbg_spectral_norm);
    m.def("clbg_nbody", &clbg_nbody);
    m.def("clbg_fannkuch", &clbg_fannkuch);
    m.def("polybench_jacobi2d", &polybench_jacobi2d);
    m.def("tessera_keyed_sort", &tessera_keyed_sort);
    m.def("csr_graph_dijkstra", &csr_graph_dijkstra);

    m.doc() = "C++20 -O3 nanobind peer baseline for V16 benchmarks";
    m.def("bitmix_loop", &bitmix_loop, nb::arg("n"), nb::arg("seed_bias") = 0);
    m.def("nested_grid", &nested_grid, nb::arg("n"), nb::arg("m"), nb::arg("seed_bias") = 0);
    m.def("trig_energy", &trig_energy, nb::arg("n"), nb::arg("step"));
    m.def("dot_f64_scalar", &dot_f64_scalar, nb::arg("a"), nb::arg("b"));
    m.def("count_byte_scalar", &count_byte_scalar, nb::arg("buf"), nb::arg("needle"));
    m.def("midi_smf_roundtrip", &midi_smf_roundtrip, nb::arg("smf_data"));
    m.def("pianoroll_arrow_rmw",
          &pianoroll_arrow_rmw,
          nb::arg("starts"),
          nb::arg("ends"),
          nb::arg("pitches"),
          nb::arg("velocities"),
          nb::arg("note_valid"),
          nb::arg("frame_valid"),
          nb::arg("roll_vel"),
          nb::arg("roll_acc"),
          nb::arg("note_offset"),
          nb::arg("n_notes"),
          nb::arg("n_pitches"),
          nb::arg("stride"),
          nb::arg("frame_offset"),
          nb::arg("active_frames"));
    m.def("c_boundary_mix_window",
          &c_boundary_mix_window,
          nb::arg("buf"),
          nb::arg("start"),
          nb::arg("count"),
          nb::arg("acc"));
    nb::class_<OrderBatch>(m, "OrderBatch")
        .def(nb::init<const std::vector<std::tuple<double, double, std::int64_t>>&, std::size_t>(),
             nb::arg("items"), nb::arg("copies") = 1)
        .def("reset", &OrderBatch::reset)
        .def("reset_epoch", &OrderBatch::reset_epoch)
        .def("sort_all", &OrderBatch::sort_all)
        .def("summary_tags", &OrderBatch::summary_tags)
        .def("summary_tags_at", &OrderBatch::summary_tags_at);
}
