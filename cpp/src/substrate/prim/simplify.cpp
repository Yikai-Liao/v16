// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

namespace v16::prim {

namespace {

void write_varint(substrate::arena_vec<uint8_t>& out, uint32_t v) noexcept {
    uint32_t cur = v;
    while (cur >= 0x80u) {
        (void)out.push_back(static_cast<uint8_t>((cur & 0x7Fu) | 0x80u));
        cur >>= 7u;
    }
    (void)out.push_back(static_cast<uint8_t>(cur));
}

[[nodiscard]] bool read_varint(std::span<const uint8_t> buf,
                               size_t& pos,
                               uint32_t& out) noexcept {
    uint32_t result = 0u;
    uint32_t shift = 0u;
    while (pos < buf.size() && shift <= 28u) {
        const uint8_t byte = buf[pos];
        pos += 1u;
        result |= static_cast<uint32_t>(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0u) {
            out = result;
            return true;
        }
        shift += 7u;
    }
    return false;
}

template <typename T>
[[nodiscard]] bool clone_pod_list(substrate::compile_arena& arena,
                                  const pod_list<T>& src,
                                  pod_list<T>& dst) noexcept {
    dst = {};
    for (uint32_t i = 0; i < src.size; i += 1u) {
        if (!dst.push(arena, src.data[i])) return false;
    }
    return true;
}

template <typename T>
[[nodiscard]] bool clone_vec(const substrate::arena_vec<T>& src,
                             substrate::arena_vec<T>& dst) noexcept {
    return src.empty() || dst.append(src.data(), src.size());
}

template <scalar_val T>
[[nodiscard]] T read_slot_scalar(const val_slot& s) noexcept {
    if constexpr (std::same_as<T, bool>) {
        return (s.u64 & 1ULL) != 0ULL;
    } else if constexpr (std::same_as<T, float>) {
        return std::bit_cast<float>(static_cast<uint32_t>(s.u64));
    } else if constexpr (std::same_as<T, double>) {
        return s.f64;
    } else if constexpr (std::is_signed_v<T>) {
        return static_cast<T>(s.i64);
    } else {
        return static_cast<T>(s.u64);
    }
}

template <scalar_val T>
[[nodiscard]] val_slot make_slot_scalar(T v) noexcept {
    val_slot s{};
    if constexpr (std::same_as<T, bool>) {
        s.u64 = v ? 1ULL : 0ULL;
    } else if constexpr (std::same_as<T, float>) {
        s.u64 = static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
    } else if constexpr (std::same_as<T, double>) {
        s.f64 = v;
    } else if constexpr (std::is_signed_v<T>) {
        s.i64 = static_cast<int64_t>(v);
    } else {
        s.u64 = static_cast<uint64_t>(v);
    }
    return s;
}

template <typename T>
[[nodiscard]] bool signed_add_ovf(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr unsigned SHIFT = sizeof(T) * 8u - 1u;
    const U ua = static_cast<U>(a);
    const U ub = static_cast<U>(b);
    const U ur = static_cast<U>(ua + ub);
    out = static_cast<T>(ur);
    return (((ua ^ static_cast<U>(~ub)) & (ua ^ ur)) >> SHIFT) != 0u;
}

template <typename T>
[[nodiscard]] bool signed_sub_ovf(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr unsigned SHIFT = sizeof(T) * 8u - 1u;
    const U ua = static_cast<U>(a);
    const U ub = static_cast<U>(b);
    const U ur = static_cast<U>(ua - ub);
    out = static_cast<T>(ur);
    return (((ua ^ ub) & (ua ^ ur)) >> SHIFT) != 0u;
}

template <typename T>
[[nodiscard]] bool signed_mul_ovf(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    const T min_v = std::numeric_limits<T>::min();
    if ((a == min_v && b == T{-1}) || (b == min_v && a == T{-1})) {
        return true;
    }
    const U ur = static_cast<U>(static_cast<U>(a) * static_cast<U>(b));
    out = static_cast<T>(ur);
    return b != T{0} && (out / b) != a;
}

struct val_subst {
    substrate::arena_vec<uint32_t> next;
    substrate::arena_vec<uint32_t> retired;

    explicit val_subst(substrate::compile_arena& a) noexcept : next(a), retired(a) {}

    [[nodiscard]] uint32_t cur(uint32_t id) const noexcept {
        uint32_t v = id;
        while (v < next.size() && next[v] != v) {
            v = next[v];
        }
        return v;
    }

    [[nodiscard]] bool replace(uint32_t old_id, uint32_t new_id) noexcept {
        const uint32_t src = cur(old_id);
        const uint32_t dst = cur(new_id);
        if (src == dst || src == UINT32_MAX || dst == UINT32_MAX) return true;
        const uint32_t need = (src > dst ? src : dst) + 1u;
        while (next.size() < need) {
            const auto k = static_cast<uint32_t>(next.size());
            if (!next.push_back(k)) return false;
        }
        next[src] = dst;
        return retired.push_back(src);
    }

    void compress_and_apply(prim_graph& g) noexcept {
        if (retired.empty()) return;
        size_t i = retired.size();
        while (i > 0u) {
            i -= 1u;
            const uint32_t u = retired[i];
            const uint32_t mid = next[u];
            if (mid < next.size()) {
                next[u] = next[mid];
            }
        }
        auto map_v = [&](uint32_t& v) noexcept {
            if (v < next.size()) v = next[v];
        };

        for (size_t k = 0; k < g.arg_pool.size(); k += 1u) map_v(g.arg_pool[k]);
        for (size_t b = 0; b < g.blocks.size(); b += 1u) {
            for (uint8_t arm = 0; arm < 2u; arm += 1u) {
                auto& ea = g.blocks[b].edge_args[arm];
                for (uint32_t k = 0; k < ea.size; k += 1u) map_v(ea.data[k]);
            }
        }
        for (size_t k = 0; k < g.nodes.size(); k += 1u) {
            auto& n = g.nodes[k];
            switch (static_cast<prim_op>(n.op)) {
                case prim_op::constant:
                case prim_op::depend_watch:
                case prim_op::safepoint_poll:
                case prim_op::deopt_continue:
                case prim_op::alloc_virt:
                case prim_op::region_jump:
                case prim_op::call_direct:
                case prim_op::call_frame_pure:
                    break;
                case prim_op::unary:
                case prim_op::cast:
                case prim_op::unbox:
                case prim_op::box:
                case prim_op::guard_pred:
                case prim_op::guard_epoch:
                case prim_op::commit_virt:
                case prim_op::retain_ref:
                case prim_op::release_ref:
                case prim_op::critical_exit:
                case prim_op::region_branch:
                case prim_op::span_acquire:
                case prim_op::span_release:
                case prim_op::store_indexed:
                    map_v(n.lhs);
                    break;
                case prim_op::binary:
                case prim_op::divmod_floor:
                case prim_op::compare:
                case prim_op::load_field:
                case prim_op::borrow_pin:
                case prim_op::critical_enter:
                    map_v(n.lhs);
                    map_v(n.rhs);
                    break;
                case prim_op::select: {
                    uint32_t c = unpack_node_aux_u32(n);
                    map_v(c);
                    pack_node_aux_u32(n, c);
                    map_v(n.lhs);
                    map_v(n.rhs);
                    break;
                }
                case prim_op::store_field:
                case prim_op::load_indexed:
                    map_v(n.lhs);
                    if (n.extra_u16 == 0u) map_v(n.rhs);
                    break;
                case prim_op::stream_kernel:
                    map_v(n.rhs);
                    break;
            }
        }
        // Update non-object payload bindings in cutpoint slot_maps without merging obj_ref handles.
        for (size_t c = 0; c < g.cutpoints.size(); c += 1u) {
            auto& cp = g.cutpoints[c];
            if (cp.slot_count == 0u) continue;
            auto tmp = g.arena->alloc_array<slot_binding>(cp.slot_count);
            if (tmp.empty()) continue;
            if (!decode_slot_map(
                    {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                    cp.slot_map_offset,
                    cp.slot_count,
                    tmp)) {
                continue;
            }
            bool changed = false;
            for (uint16_t s = 0; s < cp.slot_count; s += 1u) {
                if (tmp[s].rep == val_rep::obj_ref) continue;
                uint32_t mapped = tmp[s].ssa_val_id;
                map_v(mapped);
                if (mapped != tmp[s].ssa_val_id &&
                    mapped < g.nodes.size() &&
                    g.nodes[mapped].rep == tmp[s].rep) {
                    tmp[s].ssa_val_id = mapped;
                    changed = true;
                }
            }
            if (changed) {
                cp.slot_map_offset = encode_slot_map(g, tmp);
            }
        }
    }
};

} // namespace

uint32_t encode_slot_map(prim_graph& g, std::span<const slot_binding> bindings) noexcept {
    if (g.oom()) return 0u;
    const auto start = static_cast<uint32_t>(g.slot_map_bytes.size());
    for (const auto& b : bindings) {
        write_varint(g.slot_map_bytes, b.ssa_val_id);
        write_varint(g.slot_map_bytes, b.slot_idx);
        write_varint(g.slot_map_bytes, static_cast<uint8_t>(b.rep));
    }
    return start;
}

bool decode_slot_map(std::span<const uint8_t> stream,
                     uint32_t offset,
                     uint16_t count,
                     std::span<slot_binding> out) noexcept {
    if (out.size() < count || offset > stream.size()) return false;
    size_t pos = offset;
    for (uint16_t i = 0; i < count; i += 1u) {
        uint32_t vid = 0u;
        uint32_t sidx = 0u;
        uint32_t rtag = 0u;
        if (!read_varint(stream, pos, vid) ||
            !read_varint(stream, pos, sidx) ||
            !read_varint(stream, pos, rtag)) {
            return false;
        }
        if (sidx > UINT16_MAX || rtag >= V16_REP_COUNT) return false;
        out[i] = {vid, static_cast<uint16_t>(sidx), static_cast<val_rep>(rtag)};
    }
    return true;
}

prim_graph* clone_opt_graph(const prim_graph& resume_g) noexcept {
    if (resume_g.oom()) return nullptr;
    auto* a = resume_g.arena;
    void* mem = a->alloc_bytes(sizeof(prim_graph), alignof(prim_graph));
    if (!mem) return nullptr;
    auto* dst = new (mem) prim_graph(*a, resume_g.local_count);
    dst->virt_count = resume_g.virt_count;

    if (!clone_vec(resume_g.nodes, dst->nodes) ||
        !clone_vec(resume_g.locs, dst->locs) ||
        !clone_vec(resume_g.consts, dst->consts) ||
        !clone_vec(resume_g.const_reps, dst->const_reps) ||
        !clone_vec(resume_g.arg_pool, dst->arg_pool) ||
        !clone_vec(resume_g.rep_pairs, dst->rep_pairs) ||
        !clone_vec(resume_g.local_events, dst->local_events) ||
        !clone_vec(resume_g.cutpoints, dst->cutpoints) ||
        !clone_vec(resume_g.slot_map_bytes, dst->slot_map_bytes) ||
        !clone_vec(resume_g.exc_ranges, dst->exc_ranges)) {
        return nullptr;
    }
    if (!dst->blocks.resize(resume_g.blocks.size(), prim_block{})) return nullptr;
    for (size_t b = 0; b < resume_g.blocks.size(); b += 1u) {
        const auto& sb = resume_g.blocks[b];
        auto& db = dst->blocks[b];
        db.ev_begin = sb.ev_begin;
        db.ev_end = sb.ev_end;
        db.flags = sb.flags;
        db.host_act_id = sb.host_act_id;
        if (!clone_pod_list(*a, sb.params, db.params) ||
            !clone_pod_list(*a, sb.insts, db.insts) ||
            !clone_pod_list(*a, sb.in_edges, db.in_edges) ||
            !clone_pod_list(*a, sb.edge_args[0], db.edge_args[0]) ||
            !clone_pod_list(*a, sb.edge_args[1], db.edge_args[1])) {
            return nullptr;
        }
    }
    return dst->oom() ? nullptr : dst;
}

namespace {

[[nodiscard]] uint32_t emit_const_replacement(prim_graph& g,
                                              uint32_t bb_id,
                                              val_rep rep,
                                              const val_slot& slot,
                                              prim_loc loc) noexcept {
    const uint32_t cidx = g.intern_const(slot, rep);
    prim_node cn{};
    cn.op = static_cast<uint8_t>(prim_op::constant);
    cn.rep = rep;
    cn.subop = static_cast<uint8_t>(const_kind::literal);
    cn.lhs = cidx;
    return g.insert_before_term(bb_id, cn, loc);
}

[[nodiscard]] bool try_eval_scalar(prim_graph& g,
                                   const prim_node& n,
                                   const substrate::arena_vec<uint32_t>& lit_const,
                                   val_slot& out_slot,
                                   val_rep& out_rep) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (op == prim_op::unary && is_scalar_rep(n.rep)) {
        if (n.lhs >= lit_const.size() || lit_const[n.lhs] == UINT32_MAX) return false;
        const val_slot& a_slot = g.consts[lit_const[n.lhs]];
        const auto kind = static_cast<unary_kind>(n.subop);
        const bool trap_ovf = static_cast<ovf_policy>(n.policy) == ovf_policy::deopt_on_ovf;
        return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
            const T a = read_slot_scalar<T>(a_slot);
            if constexpr (std::same_as<T, bool>) {
                if (kind == unary_kind::bit_not) {
                    out_slot = make_slot_scalar<bool>(!a);
                    out_rep = val_rep::bool_;
                    return true;
                }
                return false;
            } else if constexpr (std::floating_point<T>) {
                if (kind == unary_kind::neg) {
                    out_slot = make_slot_scalar<T>(-a);
                } else if (kind == unary_kind::abs) {
                    out_slot = make_slot_scalar<T>(std::abs(a));
                } else if (kind == unary_kind::sqrt) {
                    if (std::signbit(a) && a != T{0}) return false;
                    out_slot = make_slot_scalar<T>(std::sqrt(a));
                } else {
                    return false;
                }
                out_rep = n.rep;
                return true;
            } else if constexpr (std::is_signed_v<T>) {
                if (kind == unary_kind::neg) {
                    if (a == std::numeric_limits<T>::min()) {
                        if (trap_ovf) return false;
                        out_slot = make_slot_scalar<T>(a);
                    } else {
                        out_slot = make_slot_scalar<T>(static_cast<T>(-a));
                    }
                } else if (kind == unary_kind::abs) {
                    if (a == std::numeric_limits<T>::min()) {
                        if (trap_ovf) return false;
                        out_slot = make_slot_scalar<T>(a);
                    } else {
                        out_slot = make_slot_scalar<T>(a < 0 ? static_cast<T>(-a) : a);
                    }
                } else if (kind == unary_kind::bit_not) {
                    using U = std::make_unsigned_t<T>;
                    out_slot = make_slot_scalar<T>(static_cast<T>(~static_cast<U>(a)));
                } else {
                    return false;
                }
                out_rep = n.rep;
                return true;
            } else {
                if (kind == unary_kind::bit_not) {
                    out_slot = make_slot_scalar<T>(static_cast<T>(~a));
                    out_rep = n.rep;
                    return true;
                }
                return false;
            }
        });
    }

    if ((op == prim_op::binary || op == prim_op::divmod_floor) && is_scalar_rep(n.rep)) {
        if (n.lhs >= lit_const.size() || n.rhs >= lit_const.size() ||
            lit_const[n.lhs] == UINT32_MAX || lit_const[n.rhs] == UINT32_MAX) {
            return false;
        }
        const val_slot& ls = g.consts[lit_const[n.lhs]];
        const val_slot& rs = g.consts[lit_const[n.rhs]];
        const bool trap_ovf = static_cast<ovf_policy>(n.policy) == ovf_policy::deopt_on_ovf;
        return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
            const T a = read_slot_scalar<T>(ls);
            const T b = read_slot_scalar<T>(rs);
            if constexpr (std::same_as<T, bool>) {
                if (op != prim_op::binary) return false;
                const auto k = static_cast<binary_kind>(n.subop);
                if (k == binary_kind::bit_and) out_slot = make_slot_scalar<bool>(a && b);
                else if (k == binary_kind::bit_or) out_slot = make_slot_scalar<bool>(a || b);
                else if (k == binary_kind::bit_xor) out_slot = make_slot_scalar<bool>(a != b);
                else return false;
                out_rep = val_rep::bool_;
                return true;
            } else if constexpr (std::floating_point<T>) {
                if (op == prim_op::divmod_floor) return false;
                const auto k = static_cast<binary_kind>(n.subop);
                if (k == binary_kind::add) out_slot = make_slot_scalar<T>(a + b);
                else if (k == binary_kind::sub) out_slot = make_slot_scalar<T>(a - b);
                else if (k == binary_kind::mul) out_slot = make_slot_scalar<T>(a * b);
                else if (k == binary_kind::div_ieee) {
                    if (b == T{0} && static_cast<ovf_policy>(n.policy) != ovf_policy::wrap) {
                        return false;
                    }
                    out_slot = make_slot_scalar<T>(a / b);
                } else {
                    return false;
                }
                out_rep = n.rep;
                return true;
            } else {
                using U = std::make_unsigned_t<T>;
                if (op == prim_op::divmod_floor) {
                    if (b == T{0}) return false;
                    if constexpr (std::is_signed_v<T>) {
                        if (a == std::numeric_limits<T>::min() && b == T{-1}) return false;
                        T q = static_cast<T>(a / b);
                        T r = static_cast<T>(a % b);
                        if (r != T{0} && ((r < T{0}) != (b < T{0}))) {
                            q = static_cast<T>(q - T{1});
                            r = static_cast<T>(r + b);
                        }
                        out_slot = make_slot_scalar<T>(
                            static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div ? q : r);
                    } else {
                        out_slot = make_slot_scalar<T>(
                            static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div
                                ? static_cast<T>(a / b)
                                : static_cast<T>(a % b));
                    }
                    out_rep = n.rep;
                    return true;
                }
                const auto k = static_cast<binary_kind>(n.subop);
                T res{};
                if constexpr (std::is_signed_v<T>) {
                    if (k == binary_kind::add) {
                        if (signed_add_ovf(a, b, res) && trap_ovf) return false;
                    } else if (k == binary_kind::sub) {
                        if (signed_sub_ovf(a, b, res) && trap_ovf) return false;
                    } else if (k == binary_kind::mul) {
                        if (signed_mul_ovf(a, b, res) && trap_ovf) return false;
                    } else if (k == binary_kind::bit_and) {
                        res = static_cast<T>(static_cast<U>(a) & static_cast<U>(b));
                    } else if (k == binary_kind::bit_or) {
                        res = static_cast<T>(static_cast<U>(a) | static_cast<U>(b));
                    } else if (k == binary_kind::bit_xor) {
                        res = static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b));
                    } else if (k == binary_kind::shl) {
                        if (b < T{0} || static_cast<size_t>(b) >= sizeof(T) * 8u || trap_ovf) {
                            return false;
                        }
                        res = static_cast<T>(static_cast<U>(a) << static_cast<unsigned>(b));
                    } else if (k == binary_kind::shr) {
                        if (b < T{0} || static_cast<size_t>(b) >= sizeof(T) * 8u) return false;
                        res = static_cast<T>(a >> static_cast<unsigned>(b));
                    } else {
                        return false;
                    }
                } else {
                    if (k == binary_kind::add) res = static_cast<T>(a + b);
                    else if (k == binary_kind::sub) res = static_cast<T>(a - b);
                    else if (k == binary_kind::mul) res = static_cast<T>(a * b);
                    else if (k == binary_kind::bit_and) res = static_cast<T>(a & b);
                    else if (k == binary_kind::bit_or) res = static_cast<T>(a | b);
                    else if (k == binary_kind::bit_xor) res = static_cast<T>(a ^ b);
                    else if (k == binary_kind::shl) {
                        if (static_cast<size_t>(b) >= sizeof(T) * 8u) return false;
                        res = static_cast<T>(a << static_cast<unsigned>(b));
                    } else if (k == binary_kind::shr) {
                        if (static_cast<size_t>(b) >= sizeof(T) * 8u) return false;
                        res = static_cast<T>(a >> static_cast<unsigned>(b));
                    } else {
                        return false;
                    }
                }
                out_slot = make_slot_scalar<T>(res);
                out_rep = n.rep;
                return true;
            }
        });
    }

    if (op == prim_op::compare) {
        const auto in_rep = static_cast<val_rep>(n.policy);
        if (!is_scalar_rep(in_rep)) return false;
        if (n.lhs >= lit_const.size() || n.rhs >= lit_const.size() ||
            lit_const[n.lhs] == UINT32_MAX || lit_const[n.rhs] == UINT32_MAX) {
            return false;
        }
        const val_slot& ls = g.consts[lit_const[n.lhs]];
        const val_slot& rs = g.consts[lit_const[n.rhs]];
        const auto pred = static_cast<cmp_pred>(n.subop);
        return visit_scalar_rep(in_rep, [&]<typename T>(std::type_identity<T>) -> bool {
            const T a = read_slot_scalar<T>(ls);
            const T b = read_slot_scalar<T>(rs);
            bool ans = false;
            if constexpr (std::floating_point<T> || std::same_as<T, bool>) {
                if (pred == cmp_pred::eq) ans = (a == b);
                else if (pred == cmp_pred::ne) ans = (a != b);
                else if (pred == cmp_pred::lt) ans = (a < b);
                else if (pred == cmp_pred::le) ans = (a <= b);
                else if (pred == cmp_pred::gt) ans = (a > b);
                else if (pred == cmp_pred::ge) ans = (a >= b);
                else return false;
            } else {
                using U = std::make_unsigned_t<T>;
                const U ua = static_cast<U>(a);
                const U ub = static_cast<U>(b);
                if (pred == cmp_pred::eq) ans = (a == b);
                else if (pred == cmp_pred::ne) ans = (a != b);
                else if (pred == cmp_pred::lt) ans = (a < b);
                else if (pred == cmp_pred::le) ans = (a <= b);
                else if (pred == cmp_pred::gt) ans = (a > b);
                else if (pred == cmp_pred::ge) ans = (a >= b);
                else if (pred == cmp_pred::ult) ans = (ua < ub);
                else if (pred == cmp_pred::ule) ans = (ua <= ub);
                else if (pred == cmp_pred::ugt) ans = (ua > ub);
                else if (pred == cmp_pred::uge) ans = (ua >= ub);
                else return false;
            }
            out_slot = make_slot_scalar<bool>(ans);
            out_rep = val_rep::bool_;
            return true;
        });
    }
    return false;
}

[[nodiscard]] bool node_is_pure_removable(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (is_terminator_op(op) || op_default_has_effect(op)) return false;
    switch (op) {
        case prim_op::constant:
            return static_cast<const_kind>(n.subop) == const_kind::literal;
        case prim_op::unary:
        case prim_op::binary:
            return static_cast<ovf_policy>(n.policy) == ovf_policy::wrap;
        case prim_op::compare:
        case prim_op::select:
        case prim_op::box:
        case prim_op::borrow_pin:
            return true;
        case prim_op::cast:
            return static_cast<cast_kind>(n.subop) != cast_kind::narrow_checked;
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) == pure_call_eff::pure_total &&
                   (n.policy & CALL_STEALS_ARG_REFS) == 0u;
        default:
            return false;
    }
}

void mark_node_uses(const prim_graph& g,
                    const prim_node& n,
                    substrate::arena_vec<uint32_t>& uses) noexcept {
    auto bump = [&](uint32_t id) noexcept {
        if (id < uses.size()) uses[id] += 1u;
    };
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::constant:
        case prim_op::depend_watch:
        case prim_op::safepoint_poll:
        case prim_op::deopt_continue:
            break;
        case prim_op::unary:
        case prim_op::cast:
        case prim_op::unbox:
        case prim_op::box:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::retain_ref:
        case prim_op::release_ref:
        case prim_op::critical_exit:
        case prim_op::region_branch:
        case prim_op::span_acquire:
        case prim_op::span_release:
            bump(n.lhs);
            break;
        case prim_op::binary:
        case prim_op::divmod_floor:
        case prim_op::compare:
        case prim_op::load_field:
        case prim_op::borrow_pin:
        case prim_op::critical_enter:
            bump(n.lhs);
            bump(n.rhs);
            break;
        case prim_op::select:
            bump(unpack_node_aux_u32(n));
            bump(n.lhs);
            bump(n.rhs);
            break;
        case prim_op::store_field:
        case prim_op::load_indexed:
            bump(n.lhs);
            if (n.extra_u16 == 0u) {
                bump(n.rhs);
            } else {
                for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) bump(a);
            }
            break;
        case prim_op::store_indexed:
        case prim_op::commit_virt:
            bump(n.lhs);
            for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) bump(a);
            break;
        case prim_op::alloc_virt:
            for (uint32_t a : g.node_args(n.lhs, n.extra_u16)) bump(a);
            break;
        case prim_op::region_jump:
            break;
        case prim_op::call_direct:
        case prim_op::call_frame_pure:
            for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) bump(a);
            break;
        case prim_op::stream_kernel:
            for (uint32_t a : g.node_args(n.lhs, n.extra_u16)) bump(a);
            bump(n.rhs);
            break;
    }
}

} // namespace

bool simplify_graph(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    auto* arena = opt_g.arena;

    size_t initial_insts = 0;
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        initial_insts += opt_g.blocks[b].insts.size;
    }
    if (metrics != nullptr) {
        metrics->prim_nodes_initial = static_cast<uint16_t>(
            initial_insts > UINT16_MAX ? UINT16_MAX : initial_insts);
    }

    substrate::arena_vec<uint32_t> lit_const(*arena);
    if (!lit_const.resize(opt_g.nodes.size() + 64u, UINT32_MAX)) return false;
    auto record_const = [&](uint32_t id, uint32_t cidx) noexcept -> bool {
        if (id >= lit_const.size() && !lit_const.resize(id + 64u, UINT32_MAX)) return false;
        lit_const[id] = cidx;
        return true;
    };
    auto get_const = [&](uint32_t id) noexcept -> uint32_t {
        return id < lit_const.size() ? lit_const[id] : UINT32_MAX;
    };
    auto is_int_const_val = [&](uint32_t id, int64_t expected) noexcept -> bool {
        if (id >= opt_g.nodes.size()) return false;
        const val_rep r = opt_g.nodes[id].rep;
        if (!is_scalar_rep(r) || is_fp_rep(r)) return false;
        const uint32_t cidx = get_const(id);
        if (cidx == UINT32_MAX) return false;
        return opt_g.consts[cidx].i64 == expected;
    };

    for (size_t i = 0; i < opt_g.nodes.size(); i += 1u) {
        const auto& n = opt_g.nodes[i];
        if (static_cast<prim_op>(n.op) == prim_op::constant &&
            static_cast<const_kind>(n.subop) == const_kind::literal) {
            if (!record_const(static_cast<uint32_t>(i), n.lhs)) return false;
        }
    }

    val_subst subst(*arena);
    substrate::arena_vec<uint8_t> kill_inst(*arena);
    if (!kill_inst.resize(opt_g.nodes.size() + 64u, 0u)) return false;
    auto mark_killed = [&](uint32_t id) noexcept -> bool {
        if (id >= kill_inst.size() && !kill_inst.resize(id + 64u, 0u)) return false;
        kill_inst[id] = 1u;
        return true;
    };

    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        substrate::arena_vec<uint32_t> seen_guards(*arena);
        const uint32_t inst_cnt = opt_g.blocks[b].insts.size;
        for (uint32_t ii = 0; ii < inst_cnt; ii += 1u) {
            const uint32_t id = opt_g.blocks[b].insts.data[ii];
            prim_node n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);

            // Remap already-folded scalar inputs eagerly within the pass.
            if (op == prim_op::unary || op == prim_op::cast || op == prim_op::unbox ||
                op == prim_op::box || op == prim_op::guard_pred || op == prim_op::guard_epoch) {
                n.lhs = subst.cur(n.lhs);
            } else if (op == prim_op::binary || op == prim_op::divmod_floor ||
                       op == prim_op::compare) {
                n.lhs = subst.cur(n.lhs);
                n.rhs = subst.cur(n.rhs);
            } else if (op == prim_op::select) {
                uint32_t c = subst.cur(unpack_node_aux_u32(n));
                pack_node_aux_u32(n, c);
                n.lhs = subst.cur(n.lhs);
                n.rhs = subst.cur(n.rhs);
            }
            opt_g.nodes[id] = n;

            val_slot folded_slot{};
            val_rep folded_rep = val_rep::void_;
            if (try_eval_scalar(opt_g, n, lit_const, folded_slot, folded_rep)) {
                const uint32_t cid = emit_const_replacement(
                    opt_g, 0u, folded_rep, folded_slot, opt_g.locs[id]);
                if (cid == UINT32_MAX) return false;
                if (!record_const(cid, opt_g.nodes[cid].lhs) ||
                    !subst.replace(id, cid) ||
                    !mark_killed(id)) {
                    return false;
                }
                continue;
            }

            if (op == prim_op::binary && is_scalar_rep(n.rep) && !is_fp_rep(n.rep)) {
                const auto k = static_cast<binary_kind>(n.subop);
                uint32_t repl = UINT32_MAX;
                if (k == binary_kind::add) {
                    if (is_int_const_val(n.rhs, 0)) repl = n.lhs;
                    else if (is_int_const_val(n.lhs, 0)) repl = n.rhs;
                } else if (k == binary_kind::sub || k == binary_kind::bit_or ||
                           k == binary_kind::bit_xor) {
                    if (is_int_const_val(n.rhs, 0)) repl = n.lhs;
                } else if (k == binary_kind::mul) {
                    if (is_int_const_val(n.rhs, 1)) repl = n.lhs;
                    else if (is_int_const_val(n.lhs, 1)) repl = n.rhs;
                }
                if (repl != UINT32_MAX) {
                    if (!subst.replace(id, repl) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::compare) {
                const auto in_rep = static_cast<val_rep>(n.policy);
                if (is_scalar_rep(in_rep) && !is_fp_rep(in_rep) && n.lhs == n.rhs) {
                    const auto pred = static_cast<cmp_pred>(n.subop);
                    if (pred == cmp_pred::eq || pred == cmp_pred::le || pred == cmp_pred::ge ||
                        pred == cmp_pred::ule || pred == cmp_pred::uge) {
                        const uint32_t cid = emit_const_replacement(
                            opt_g, 0u, val_rep::bool_, make_slot_scalar<bool>(true),
                            opt_g.locs[id]);
                        if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs) ||
                            !subst.replace(id, cid) || !mark_killed(id)) {
                            return false;
                        }
                        continue;
                    }
                    if (pred == cmp_pred::ne || pred == cmp_pred::lt || pred == cmp_pred::gt ||
                        pred == cmp_pred::ult || pred == cmp_pred::ugt) {
                        const uint32_t cid = emit_const_replacement(
                            opt_g, 0u, val_rep::bool_, make_slot_scalar<bool>(false),
                            opt_g.locs[id]);
                        if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs) ||
                            !subst.replace(id, cid) || !mark_killed(id)) {
                            return false;
                        }
                        continue;
                    }
                }
            }

            if (op == prim_op::select) {
                const uint32_t cond_id = unpack_node_aux_u32(n);
                const uint32_t cidx = get_const(cond_id);
                if (cidx != UINT32_MAX) {
                    const bool take_t = (opt_g.consts[cidx].u64 & 1ULL) != 0ULL;
                    if (!subst.replace(id, take_t ? n.lhs : n.rhs) || !mark_killed(id)) {
                        return false;
                    }
                    continue;
                }
                if (n.lhs == n.rhs) {
                    if (!subst.replace(id, n.lhs) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::unbox && n.lhs < opt_g.nodes.size()) {
                const auto& src = opt_g.nodes[n.lhs];
                if (static_cast<prim_op>(src.op) == prim_op::box &&
                    static_cast<val_rep>(src.policy) == n.rep) {
                    if (!subst.replace(id, subst.cur(src.lhs)) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::guard_pred) {
                const uint32_t cidx = get_const(n.lhs);
                if (cidx != UINT32_MAX && (opt_g.consts[cidx].u64 & 1ULL) != 0ULL) {
                    if (!mark_killed(id)) return false;
                    continue;
                }
                bool dup = false;
                for (size_t g_i = 0; g_i < seen_guards.size(); g_i += 1u) {
                    const auto& prev = opt_g.nodes[seen_guards[g_i]];
                    if (static_cast<prim_op>(prev.op) == prim_op::guard_pred &&
                        prev.lhs == n.lhs) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    if (!mark_killed(id)) return false;
                    continue;
                }
                (void)seen_guards.push_back(id);
            }

            if (op == prim_op::guard_epoch) {
                bool dup = false;
                for (size_t g_i = 0; g_i < seen_guards.size(); g_i += 1u) {
                    const auto& prev = opt_g.nodes[seen_guards[g_i]];
                    if (static_cast<prim_op>(prev.op) == prim_op::guard_epoch &&
                        prev.lhs == n.lhs && prev.extra_u16 == n.extra_u16 &&
                        prev.rhs == n.rhs) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    if (!mark_killed(id)) return false;
                    continue;
                }
                (void)seen_guards.push_back(id);
            }
        }
    }

    subst.compress_and_apply(opt_g);

    // Single-preheader loop-invariant guard_epoch LICM.
    substrate::arena_vec<uint32_t> def_bb(*arena);
    if (!def_bb.resize(opt_g.nodes.size(), 0u)) return false;
    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        for (uint32_t p : opt_g.blocks[b].params.span()) {
            if (p < def_bb.size()) def_bb[p] = b;
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (id < def_bb.size()) def_bb[id] = b;
        }
    }

    for (uint32_t b = 1u; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        auto& hdr = opt_g.blocks[b];
        if ((hdr.flags & PRIM_BB_LOOP_HDR) == 0u) continue;
        uint32_t pre_bb = UINT32_MAX;
        uint32_t ext_preds = 0u;
        for (const cfg_edge& e : hdr.in_edges.span()) {
            if (e.pred_bb < b) {
                pre_bb = e.pred_bb;
                ext_preds += 1u;
            }
        }
        if (ext_preds != 1u || pre_bb == UINT32_MAX) continue;
        auto& pre = opt_g.blocks[pre_bb];
        if (pre.insts.empty()) continue;
        const auto& pre_term = opt_g.nodes[pre.insts.data[pre.insts.size - 1u]];
        if (static_cast<prim_op>(pre_term.op) != prim_op::region_jump) continue;
        bool pre_has_effect = false;
        for (uint32_t pid : pre.insts.span()) {
            if (op_default_has_effect(static_cast<prim_op>(opt_g.nodes[pid].op))) {
                pre_has_effect = true;
                break;
            }
        }
        if (pre_has_effect) continue;

        bool hdr_effect_seen = false;
        for (uint32_t ii = 0; ii < hdr.insts.size; ii += 1u) {
            const uint32_t id = hdr.insts.data[ii];
            if (id < kill_inst.size() && kill_inst[id] != 0u) continue;
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op_default_has_effect(op)) {
                hdr_effect_seen = true;
                break;
            }
            if (!hdr_effect_seen && op == prim_op::guard_epoch &&
                n.lhs < def_bb.size() && def_bb[n.lhs] <= pre_bb) {
                const uint32_t term_id = pre.insts.data[pre.insts.size - 1u];
                pre.insts.data[pre.insts.size - 1u] = id;
                if (!pre.insts.push(*arena, term_id)) return false;
                if (!mark_killed(id)) return false;
                def_bb[id] = pre_bb;
                // Keep id alive in preheader by unmarking after hdr compaction below:
                kill_inst[id] = 2u;
                if (metrics != nullptr) {
                    metrics->guards_hoisted_licm = static_cast<uint16_t>(
                        metrics->guards_hoisted_licm + 1u);
                }
            }
        }
        uint32_t w = 0u;
        for (uint32_t r = 0u; r < hdr.insts.size; r += 1u) {
            const uint32_t id = hdr.insts.data[r];
            if (id < kill_inst.size() && kill_inst[id] != 0u) {
                if (kill_inst[id] == 2u) kill_inst[id] = 0u;
                continue;
            }
            hdr.insts.data[w] = id;
            w += 1u;
        }
        hdr.insts.size = w;
    }

    // Compact killed instructions across all blocks, then run backward DCE on pure dead nodes.
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        auto& insts = opt_g.blocks[b].insts;
        uint32_t w = 0u;
        for (uint32_t r = 0u; r < insts.size; r += 1u) {
            const uint32_t id = insts.data[r];
            if (id < kill_inst.size() && kill_inst[id] == 1u) continue;
            insts.data[w] = id;
            w += 1u;
        }
        insts.size = w;
    }

    substrate::arena_vec<uint32_t> uses(*arena);
    if (!uses.resize(opt_g.nodes.size(), 0u)) return false;
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            mark_node_uses(opt_g, opt_g.nodes[id], uses);
        }
        for (uint8_t arm = 0; arm < 2u; arm += 1u) {
            for (uint32_t a : opt_g.blocks[b].edge_args[arm].span()) {
                if (a < uses.size()) uses[a] += 1u;
            }
        }
    }
    for (size_t c = 0; c < opt_g.cutpoints.size(); c += 1u) {
        const auto& cp = opt_g.cutpoints[c];
        if (cp.slot_count == 0u) continue;
        auto tmp = arena->alloc_array<slot_binding>(cp.slot_count);
        if (!tmp.empty() &&
            decode_slot_map(
                {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                tmp)) {
            for (const auto& sb : tmp) {
                if (sb.ssa_val_id < uses.size()) uses[sb.ssa_val_id] += 1u;
            }
        }
    }

    size_t final_insts = 0;
    size_t b_rev = opt_g.blocks.size();
    while (b_rev > 0u) {
        b_rev -= 1u;
        auto& insts = opt_g.blocks[b_rev].insts;
        uint32_t r = insts.size;
        while (r > 0u) {
            r -= 1u;
            const uint32_t id = insts.data[r];
            if (uses[id] == 0u && node_is_pure_removable(opt_g.nodes[id])) {
                const auto& dn = opt_g.nodes[id];
                if (static_cast<prim_op>(dn.op) == prim_op::unary ||
                    static_cast<prim_op>(dn.op) == prim_op::cast ||
                    static_cast<prim_op>(dn.op) == prim_op::box) {
                    if (dn.lhs < uses.size() && uses[dn.lhs] > 0u) uses[dn.lhs] -= 1u;
                } else if (static_cast<prim_op>(dn.op) == prim_op::binary ||
                           static_cast<prim_op>(dn.op) == prim_op::compare ||
                           static_cast<prim_op>(dn.op) == prim_op::borrow_pin) {
                    if (dn.lhs < uses.size() && uses[dn.lhs] > 0u) uses[dn.lhs] -= 1u;
                    if (dn.rhs < uses.size() && uses[dn.rhs] > 0u) uses[dn.rhs] -= 1u;
                } else if (static_cast<prim_op>(dn.op) == prim_op::select) {
                    const uint32_t c = unpack_node_aux_u32(dn);
                    if (c < uses.size() && uses[c] > 0u) uses[c] -= 1u;
                    if (dn.lhs < uses.size() && uses[dn.lhs] > 0u) uses[dn.lhs] -= 1u;
                    if (dn.rhs < uses.size() && uses[dn.rhs] > 0u) uses[dn.rhs] -= 1u;
                }
                insts.erase_at(r);
            }
        }
        final_insts += insts.size;
    }

    if (metrics != nullptr) {
        metrics->prim_nodes_final = static_cast<uint16_t>(
            final_insts > UINT16_MAX ? UINT16_MAX : final_insts);
    }
    return !opt_g.oom();
}

} // namespace v16::prim
