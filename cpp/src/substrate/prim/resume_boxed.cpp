// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace v16::prim {

namespace {

struct span_guard {
    step_cursor*       cur  = nullptr;
    const resume_host* host = nullptr;

    ~span_guard() noexcept {
        if (cur == nullptr) return;
        for (uint8_t s = 0; s < V16_MAX_STREAMS; s += 1u) {
            const uint16_t bit = static_cast<uint16_t>(1u << s);
            if ((cur->active_span_mask & bit) != 0u) {
                cur->active_span_mask = static_cast<uint16_t>(cur->active_span_mask & ~bit);
                if (host != nullptr && host->on_release_span != nullptr) {
                    host->on_release_span(host->ctx, s, cur);
                }
            }
        }
    }
};

struct cs_guard {
    step_cursor*       cur  = nullptr;
    const resume_host* host = nullptr;

    void unlock_all_lifo() noexcept {
        if (cur == nullptr || cur->active_cs_mask == 0u) return;
        int s = 15;
        while (s >= 0) {
            const uint16_t bit = static_cast<uint16_t>(1u << static_cast<unsigned>(s));
            if ((cur->active_cs_mask & bit) != 0u) {
                cur->active_cs_mask = static_cast<uint16_t>(cur->active_cs_mask & ~bit);
                if (host != nullptr && host->on_unlock_cs != nullptr) {
                    (void)host->on_unlock_cs(host->ctx, static_cast<uint16_t>(s), cur);
                }
            }
            s -= 1;
        }
    }

    ~cs_guard() noexcept { unlock_all_lifo(); }
};

template <scalar_val T>
[[nodiscard]] T slot_as(const val_slot& s) noexcept {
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
[[nodiscard]] val_slot as_slot(T v) noexcept {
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
[[nodiscard]] bool add_ovf_signed(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr unsigned SHIFT = sizeof(T) * 8u - 1u;
    const U ua = static_cast<U>(a);
    const U ub = static_cast<U>(b);
    const U ur = static_cast<U>(ua + ub);
    out = static_cast<T>(ur);
    return (((ua ^ static_cast<U>(~ub)) & (ua ^ ur)) >> SHIFT) != 0u;
}

template <typename T>
[[nodiscard]] bool sub_ovf_signed(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    constexpr unsigned SHIFT = sizeof(T) * 8u - 1u;
    const U ua = static_cast<U>(a);
    const U ub = static_cast<U>(b);
    const U ur = static_cast<U>(ua - ub);
    out = static_cast<T>(ur);
    return (((ua ^ ub) & (ua ^ ur)) >> SHIFT) != 0u;
}

template <typename T>
[[nodiscard]] bool mul_ovf_signed(T a, T b, T& out) noexcept {
    using U = std::make_unsigned_t<T>;
    const T min_v = std::numeric_limits<T>::min();
    if ((a == min_v && b == T{-1}) || (b == min_v && a == T{-1})) return true;
    const U ur = static_cast<U>(static_cast<U>(a) * static_cast<U>(b));
    out = static_cast<T>(ur);
    return b != T{0} && (out / b) != a;
}

template <std::floating_point F>
void py_float_divmod(F vx, F wx, F& floordiv, F& mod) noexcept {
    mod = std::fmod(vx, wx);
    F div = (vx - mod) / wx;
    if (mod != F{0}) {
        if ((wx < F{0}) != (mod < F{0})) {
            mod += wx;
            div -= F{1};
        }
    } else {
        mod = std::copysign(F{0}, wx);
    }
    if (div != F{0}) {
        floordiv = std::floor(div);
        if (div - floordiv > F{0.5}) {
            floordiv += F{1};
        }
    } else {
        floordiv = std::copysign(F{0}, vx / wx);
    }
}

[[nodiscard]] bool eval_stepper_scalar(const prim_node& n,
                                       const val_slot* ssa_vals,
                                       val_slot& out_val,
                                       bool& need_host_fallback) noexcept {
    need_host_fallback = false;
    const auto op = static_cast<prim_op>(n.op);
    const bool trap_ovf = static_cast<ovf_policy>(n.policy) == ovf_policy::deopt_on_ovf;

    if (op == prim_op::unary && is_scalar_rep(n.rep)) {
        const val_slot a_s = ssa_vals[n.lhs];
        const auto kind = static_cast<unary_kind>(n.subop);
        return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
            const T a = slot_as<T>(a_s);
            if constexpr (std::same_as<T, bool>) {
                if (kind == unary_kind::bit_not) {
                    out_val = as_slot<bool>(!a);
                    return true;
                }
                need_host_fallback = true;
                return false;
            } else if constexpr (std::floating_point<T>) {
                if (kind == unary_kind::neg) out_val = as_slot<T>(-a);
                else if (kind == unary_kind::abs) out_val = as_slot<T>(std::abs(a));
                else if (kind == unary_kind::sqrt) {
                    if (std::signbit(a) && a != T{0}) {
                        need_host_fallback = true;
                        return false;
                    }
                    out_val = as_slot<T>(std::sqrt(a));
                } else {
                    need_host_fallback = true;
                    return false;
                }
                return true;
            } else if constexpr (std::is_signed_v<T>) {
                if (kind == unary_kind::neg) {
                    if (a == std::numeric_limits<T>::min() && trap_ovf) {
                        need_host_fallback = true;
                        return false;
                    }
                    out_val = as_slot<T>(
                        a == std::numeric_limits<T>::min() ? a : static_cast<T>(-a));
                } else if (kind == unary_kind::abs) {
                    if (a == std::numeric_limits<T>::min() && trap_ovf) {
                        need_host_fallback = true;
                        return false;
                    }
                    out_val = as_slot<T>(
                        a == std::numeric_limits<T>::min() ? a : (a < 0 ? static_cast<T>(-a) : a));
                } else if (kind == unary_kind::bit_not) {
                    using U = std::make_unsigned_t<T>;
                    out_val = as_slot<T>(static_cast<T>(~static_cast<U>(a)));
                } else {
                    need_host_fallback = true;
                    return false;
                }
                return true;
            } else {
                if (kind == unary_kind::bit_not) {
                    out_val = as_slot<T>(static_cast<T>(~a));
                    return true;
                }
                need_host_fallback = true;
                return false;
            }
        });
    }

    if ((op == prim_op::binary || op == prim_op::divmod_floor) && is_scalar_rep(n.rep)) {
        const val_slot ls = ssa_vals[n.lhs];
        const val_slot rs = ssa_vals[n.rhs];
        return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
            const T a = slot_as<T>(ls);
            const T b = slot_as<T>(rs);
            if constexpr (std::same_as<T, bool>) {
                if (op != prim_op::binary) {
                    need_host_fallback = true;
                    return false;
                }
                const auto k = static_cast<binary_kind>(n.subop);
                if (k == binary_kind::bit_and) out_val = as_slot<bool>(a && b);
                else if (k == binary_kind::bit_or) out_val = as_slot<bool>(a || b);
                else if (k == binary_kind::bit_xor) out_val = as_slot<bool>(a != b);
                else {
                    need_host_fallback = true;
                    return false;
                }
                return true;
            } else if constexpr (std::floating_point<T>) {
                if (op == prim_op::divmod_floor) {
                    if (b == T{0}) {
                        need_host_fallback = true;
                        return false;
                    }
                    T q{};
                    T r{};
                    py_float_divmod<T>(a, b, q, r);
                    out_val = as_slot<T>(
                        static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div ? q : r);
                    return true;
                }
                const auto k = static_cast<binary_kind>(n.subop);
                if (k == binary_kind::add) out_val = as_slot<T>(a + b);
                else if (k == binary_kind::sub) out_val = as_slot<T>(a - b);
                else if (k == binary_kind::mul) out_val = as_slot<T>(a * b);
                else if (k == binary_kind::div_ieee) {
                    if (b == T{0} && static_cast<ovf_policy>(n.policy) != ovf_policy::wrap) {
                        need_host_fallback = true;
                        return false;
                    }
                    out_val = as_slot<T>(a / b);
                } else {
                    need_host_fallback = true;
                    return false;
                }
                return true;
            } else {
                using U = std::make_unsigned_t<T>;
                if (op == prim_op::divmod_floor) {
                    if (b == T{0}) {
                        need_host_fallback = true;
                        return false;
                    }
                    if constexpr (std::is_signed_v<T>) {
                        if (a == std::numeric_limits<T>::min() && b == T{-1}) {
                            need_host_fallback = true;
                            return false;
                        }
                        T q = static_cast<T>(a / b);
                        T r = static_cast<T>(a % b);
                        if (r != T{0} && ((r < T{0}) != (b < T{0}))) {
                            q = static_cast<T>(q - T{1});
                            r = static_cast<T>(r + b);
                        }
                        out_val = as_slot<T>(
                            static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div ? q : r);
                    } else {
                        out_val = as_slot<T>(
                            static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div
                                ? static_cast<T>(a / b)
                                : static_cast<T>(a % b));
                    }
                    return true;
                }
                const auto k = static_cast<binary_kind>(n.subop);
                T res{};
                if constexpr (std::is_signed_v<T>) {
                    if (k == binary_kind::add) {
                        if (add_ovf_signed(a, b, res) && trap_ovf) {
                            need_host_fallback = true;
                            return false;
                        }
                    } else if (k == binary_kind::sub) {
                        if (sub_ovf_signed(a, b, res) && trap_ovf) {
                            need_host_fallback = true;
                            return false;
                        }
                    } else if (k == binary_kind::mul) {
                        if (mul_ovf_signed(a, b, res) && trap_ovf) {
                            need_host_fallback = true;
                            return false;
                        }
                    } else if (k == binary_kind::bit_and) {
                        res = static_cast<T>(static_cast<U>(a) & static_cast<U>(b));
                    } else if (k == binary_kind::bit_or) {
                        res = static_cast<T>(static_cast<U>(a) | static_cast<U>(b));
                    } else if (k == binary_kind::bit_xor) {
                        res = static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b));
                    } else if (k == binary_kind::shl) {
                        if (b < T{0} || static_cast<size_t>(b) >= sizeof(T) * 8u || trap_ovf) {
                            need_host_fallback = true;
                            return false;
                        }
                        res = static_cast<T>(static_cast<U>(a) << static_cast<unsigned>(b));
                    } else if (k == binary_kind::shr) {
                        if (b < T{0} || static_cast<size_t>(b) >= sizeof(T) * 8u) {
                            need_host_fallback = true;
                            return false;
                        }
                        res = static_cast<T>(a >> static_cast<unsigned>(b));
                    } else {
                        need_host_fallback = true;
                        return false;
                    }
                } else {
                    if (k == binary_kind::add) res = static_cast<T>(a + b);
                    else if (k == binary_kind::sub) res = static_cast<T>(a - b);
                    else if (k == binary_kind::mul) res = static_cast<T>(a * b);
                    else if (k == binary_kind::bit_and) res = static_cast<T>(a & b);
                    else if (k == binary_kind::bit_or) res = static_cast<T>(a | b);
                    else if (k == binary_kind::bit_xor) res = static_cast<T>(a ^ b);
                    else if (k == binary_kind::shl && static_cast<size_t>(b) < sizeof(T) * 8u) {
                        res = static_cast<T>(a << static_cast<unsigned>(b));
                    } else if (k == binary_kind::shr && static_cast<size_t>(b) < sizeof(T) * 8u) {
                        res = static_cast<T>(a >> static_cast<unsigned>(b));
                    } else {
                        need_host_fallback = true;
                        return false;
                    }
                }
                out_val = as_slot<T>(res);
                return true;
            }
        });
    }
    return false;
}

} // namespace

namespace {

[[nodiscard]] bool eval_stepper_compare(const prim_node& n,
                                        const val_slot* ssa_vals,
                                        val_slot& out_val) noexcept {
    const auto in_rep = static_cast<val_rep>(n.policy);
    if (in_rep == val_rep::obj_ref) {
        const auto pred = static_cast<cmp_pred>(n.subop);
        if (pred != cmp_pred::eq && pred != cmp_pred::ne) return false;
        const bool same = (ssa_vals[n.lhs].obj_ref == ssa_vals[n.rhs].obj_ref);
        out_val = as_slot<bool>(pred == cmp_pred::eq ? same : !same);
        return true;
    }
    if (!is_scalar_rep(in_rep)) return false;
    const val_slot ls = ssa_vals[n.lhs];
    const val_slot rs = ssa_vals[n.rhs];
    const auto pred = static_cast<cmp_pred>(n.subop);
    return visit_scalar_rep(in_rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = slot_as<T>(ls);
        const T b = slot_as<T>(rs);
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
        out_val = as_slot<bool>(ans);
        return true;
    });
}

[[nodiscard]] int default_local_event(const prim_graph& g,
                                      const local_event& ev,
                                      val_slot* ssa_vals,
                                      step_cursor* cur) noexcept {
    val_slot* target = nullptr;
    bool is_bound = false;
    if (ev.slot_idx < V16_HOT_SLOTS) {
        target = &cur->slots[ev.slot_idx];
        is_bound = ((cur->assigned_mask_lo >> ev.slot_idx) & 1u) != 0u;
    } else if (cur->ext_locals != nullptr && cur->ext_assigned != nullptr &&
               static_cast<uint32_t>(ev.slot_idx - V16_HOT_SLOTS) < cur->ext_locals_count) {
        const uint32_t eidx = static_cast<uint32_t>(ev.slot_idx - V16_HOT_SLOTS);
        target = &cur->ext_locals[eidx];
        is_bound = cur->ext_assigned[eidx] != 0u;
    } else {
        return -1;
    }

    auto set_bound = [&](bool b) noexcept {
        if (ev.slot_idx < V16_HOT_SLOTS) {
            const uint32_t bit = (1u << ev.slot_idx);
            if (b) cur->assigned_mask_lo |= bit;
            else cur->assigned_mask_lo &= ~bit;
        } else {
            cur->ext_assigned[ev.slot_idx - V16_HOT_SLOTS] = b ? 1u : 0u;
        }
    };

    switch (ev.op) {
        case local_op::load:
            if (!is_bound) return -1;
            ssa_vals[ev.ssa_val_id] = *target;
            return 0;
        case local_op::load_and_clear:
            if (is_bound) {
                ssa_vals[ev.ssa_val_id] = *target;
            } else {
                ssa_vals[ev.ssa_val_id] = val_slot{};
            }
            *target = val_slot{};
            set_bound(false);
            return 0;
        case local_op::store: {
            *target = ssa_vals[ev.ssa_val_id];
            const bool is_obj = ev.ssa_val_id < g.nodes.size() &&
                                g.nodes[ev.ssa_val_id].rep == val_rep::obj_ref;
            set_bound(!is_obj || target->obj_ref != 0ULL);
            return 0;
        }
        case local_op::del:
            if (!is_bound) return -1;
            *target = val_slot{};
            set_bound(false);
            return 0;
    }
    return -1;
}

[[nodiscard]] std::span<const uint32_t> extra_args_for_node(const prim_graph& g,
                                                            const prim_node& n) noexcept {
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::alloc_virt:
        case prim_op::stream_kernel:
            return g.node_args(n.lhs, n.extra_u16);
        case prim_op::commit_virt:
        case prim_op::store_indexed:
        case prim_op::call_direct:
        case prim_op::call_frame_pure:
            return g.node_args(n.rhs, n.extra_u16);
        case prim_op::store_field:
        case prim_op::load_indexed:
            return n.extra_u16 > 0u ? g.node_args(n.rhs, n.extra_u16)
                                    : std::span<const uint32_t>{};
        default:
            return {};
    }
}

} // namespace

resume_result resume_boxed(const prim_graph& resume_g,
                           step_cursor& cursor,
                           const cutpoint_desc& entry_cp,
                           const resume_host& host,
                           const step_observer* observer) noexcept {
    cursor.active_cs_mask = static_cast<uint16_t>(entry_cp.active_cs_mask);
    cursor.active_span_mask = static_cast<uint16_t>(entry_cp.active_span_mask);

    span_guard sg{&cursor, &host};
    cs_guard cg{&cursor, &host};
    // Release inherited native critical sections in strict LIFO order before boxed setup.
    cg.unlock_all_lifo();

    if (resume_g.oom() || resume_g.blocks.empty() || resume_g.nodes.empty()) {
        return {resume_status::raised, 0u, 0ULL};
    }
    auto* arena = resume_g.arena;
    const size_t ncount = resume_g.nodes.size();
    auto ssa_buf = arena->alloc_array<val_slot>(ncount);
    if (ssa_buf.empty()) return {resume_status::raised, 0u, 0ULL};
    std::memset(ssa_buf.data(), 0, ncount * sizeof(val_slot));
    val_slot* ssa_vals = ssa_buf.data();

    for (size_t i = 0; i < ncount; i += 1u) {
        const auto& n = resume_g.nodes[i];
        if (static_cast<prim_op>(n.op) == prim_op::constant &&
            static_cast<const_kind>(n.subop) == const_kind::literal &&
            n.lhs < resume_g.consts.size()) {
            ssa_vals[i] = resume_g.consts[n.lhs];
        }
    }

    if (entry_cp.slot_count > 0u) {
        auto bindings = arena->alloc_array<slot_binding>(entry_cp.slot_count);
        if (bindings.empty() ||
            !decode_slot_map(
                {resume_g.slot_map_bytes.data(), resume_g.slot_map_bytes.size()},
                entry_cp.slot_map_offset,
                entry_cp.slot_count,
                bindings)) {
            return {resume_status::raised, 0u, 0ULL};
        }
        for (const auto& b : bindings) {
            if (b.ssa_val_id >= ncount) continue;
            if (b.slot_idx < V16_HOT_SLOTS) {
                ssa_vals[b.ssa_val_id] = cursor.slots[b.slot_idx];
            } else if (cursor.ext_locals != nullptr &&
                       static_cast<uint32_t>(b.slot_idx - V16_HOT_SLOTS) <
                           cursor.ext_locals_count) {
                ssa_vals[b.ssa_val_id] = cursor.ext_locals[b.slot_idx - V16_HOT_SLOTS];
            }
        }
    }

    // Materialize virtual aggregates at most once per virt_obj_id, preserving identity.
    uint64_t virt_handles[64]{};
    for (uint16_t v = 0; v < entry_cp.virt_obj_count && entry_cp.virt_plans != nullptr; v += 1u) {
        const virt_obj_plan& plan = entry_cp.virt_plans[v];
        if (plan.virt_obj_id >= 64u) return {resume_status::raised, 0u, 0ULL};
        const uint64_t vbit = (1ULL << plan.virt_obj_id);
        if ((cursor.virt_materialized_mask & vbit) == 0ULL) {
            uint64_t handle = 0ULL;
            const val_slot* fbase = (plan.field_start < V16_HOT_SLOTS)
                ? &cursor.slots[plan.field_start]
                : nullptr;
            if (host.on_materialize_virt != nullptr) {
                if (host.on_materialize_virt(host.ctx, plan, fbase, &handle) < 0) {
                    return {resume_status::raised, 0u, 0ULL};
                }
            } else {
                handle = 0x70000000ULL + plan.virt_obj_id;
            }
            virt_handles[plan.virt_obj_id] = handle;
            cursor.virt_materialized_mask |= vbit;
        }
        for (size_t i = 0; i < ncount; i += 1u) {
            const auto& n = resume_g.nodes[i];
            if (static_cast<prim_op>(n.op) == prim_op::alloc_virt &&
                n.rhs == plan.virt_obj_id) {
                ssa_vals[i].obj_ref = virt_handles[plan.virt_obj_id];
            }
        }
    }

    // Locate entry block and instruction position matching entry_cp.resume_prim_pc.
    uint32_t cur_bb = UINT32_MAX;
    uint32_t inst_pos = 0u;
    for (uint32_t b = 0; b < static_cast<uint32_t>(resume_g.blocks.size()); b += 1u) {
        const auto insts = resume_g.blocks[b].insts.span();
        for (uint32_t k = 0; k < insts.size(); k += 1u) {
            if (insts[k] == entry_cp.resume_prim_pc) {
                cur_bb = b;
                inst_pos = k;
                break;
            }
        }
        if (cur_bb != UINT32_MAX) break;
    }
    if (cur_bb == UINT32_MAX) {
        return {resume_status::raised, 0u, 0ULL};
    }

    uint32_t ev_cur = entry_cp.resume_ev_idx;
    if (ev_cur < resume_g.blocks[cur_bb].ev_begin) {
        ev_cur = resume_g.blocks[cur_bb].ev_begin;
    }

    int32_t prev_lineno = V16_NO_LINE;
    uint32_t prev_bc_off = UINT32_MAX;

    auto maybe_observe = [&](uint32_t pc,
                             uint8_t op_code,
                             prim_loc loc,
                             bool force_jump_line) noexcept -> bool {
        if (observer == nullptr || observer->on_step == nullptr) return true;
        if (observer->granularity == V16_STEP_EVERY_PRIM) {
            cursor.prim_pc = pc;
            return observer->on_step(observer->ctx, pc, op_code, loc, &cursor) ==
                   V16_STEP_CONTINUE;
        }
        if (loc.py_lineno != V16_NO_LINE &&
            (loc.py_lineno != prev_lineno || force_jump_line ||
             (prev_bc_off != UINT32_MAX && loc.bc_offset < prev_bc_off))) {
            prev_lineno = loc.py_lineno;
            prev_bc_off = loc.bc_offset;
            cursor.prim_pc = pc;
            return observer->on_step(observer->ctx, pc, op_code, loc, &cursor) ==
                   V16_STEP_CONTINUE;
        }
        if (loc.py_lineno != V16_NO_LINE) {
            prev_bc_off = loc.bc_offset;
        }
        return true;
    };

    auto dispatch_unwind = [&](uint32_t bc_off) noexcept -> bool {
        for (const exc_range& r : resume_g.exc_ranges) {
            if (r.start_bc_offset <= bc_off && bc_off < r.end_bc_offset &&
                r.handler_bb_id < resume_g.blocks.size()) {
                cur_bb = r.handler_bb_id;
                inst_pos = 0u;
                ev_cur = resume_g.blocks[cur_bb].ev_begin;
                return true;
            }
        }
        if (host.on_unhandled_exc != nullptr) {
            (void)host.on_unhandled_exc(host.ctx, bc_off);
        }
        return false;
    };

    // If entering due to V16_FAULT_CALLEE_EXC, dispatch unwind without re-running callee!
    if (cursor.fault_kind == V16_FAULT_CALLEE_EXC) {
        cursor.fault_kind = V16_FAULT_NONE;
        if (!dispatch_unwind(entry_cp.bc_offset)) {
            return {resume_status::raised, 0u, 0ULL};
        }
    }

    bool at_block_head = (inst_pos == 0u);
    bool backward_jump = false;

    while (cur_bb < resume_g.blocks.size()) {
        const auto& bb = resume_g.blocks[cur_bb];
        if (at_block_head && bb.host_act_id != UINT16_MAX &&
            host.on_host_block_action != nullptr) {
            uint32_t next_bb = UINT32_MAX;
            const int arc = host.on_host_block_action(
                host.ctx, bb.host_act_id, cur_bb, ssa_vals, &next_bb);
            if (arc < 0) {
                const uint32_t boff = (!bb.insts.empty() && bb.insts.data[0] < resume_g.locs.size())
                    ? resume_g.locs[bb.insts.data[0]].bc_offset
                    : entry_cp.bc_offset;
                if (!dispatch_unwind(boff)) return {resume_status::raised, 0u, 0ULL};
                at_block_head = true;
                continue;
            }
            if (next_bb != UINT32_MAX && next_bb < resume_g.blocks.size()) {
                backward_jump = (next_bb <= cur_bb);
                cur_bb = next_bb;
                inst_pos = 0u;
                ev_cur = resume_g.blocks[cur_bb].ev_begin;
                at_block_head = true;
                continue;
            }
        }
        at_block_head = false;

        if (inst_pos >= bb.insts.size) {
            return {resume_status::raised, 0u, 0ULL};
        }
        const uint32_t node_id = bb.insts.data[inst_pos];
        const prim_node& n = resume_g.nodes[node_id];
        const auto op = static_cast<prim_op>(n.op);
        const prim_loc loc = resume_g.locs[node_id];

        bool unwound = false;
        while (ev_cur < bb.ev_end && ev_cur < resume_g.local_events.size() &&
               resume_g.local_events[ev_cur].at_prim_pc == node_id) {
            const local_event& ev = resume_g.local_events[ev_cur];
            ev_cur += 1u;
            if (observer != nullptr && observer->granularity == V16_STEP_LINE_CHANGE) {
                if (!maybe_observe(node_id, n.op, {ev.bc_offset, ev.py_lineno}, backward_jump)) {
                    return {resume_status::aborted, 0u, 0ULL};
                }
                backward_jump = false;
            }
            const int erc = (host.on_local_event != nullptr)
                ? host.on_local_event(host.ctx, ev, ssa_vals, &cursor)
                : default_local_event(resume_g, ev, ssa_vals, &cursor);
            if (erc < 0) {
                if (!dispatch_unwind(ev.bc_offset)) {
                    return {resume_status::raised, 0u, 0ULL};
                }
                unwound = true;
                at_block_head = true;
                break;
            }
        }
        if (unwound) continue;

        if (!maybe_observe(node_id, n.op, loc, backward_jump)) {
            return {resume_status::aborted, 0u, 0ULL};
        }
        backward_jump = false;

        if (op == prim_op::constant) {
            if (static_cast<const_kind>(n.subop) == const_kind::literal &&
                n.lhs < resume_g.consts.size()) {
                ssa_vals[node_id] = resume_g.consts[n.lhs];
            }
            inst_pos += 1u;
            continue;
        }

        if (op == prim_op::unary || op == prim_op::binary || op == prim_op::divmod_floor) {
            bool fallback = false;
            if (eval_stepper_scalar(n, ssa_vals, ssa_vals[node_id], fallback)) {
                inst_pos += 1u;
                continue;
            }
            if (!fallback || host.on_host_prim == nullptr) {
                if (!dispatch_unwind(loc.bc_offset)) return {resume_status::raised, 0u, 0ULL};
                at_block_head = true;
                continue;
            }
        } else if (op == prim_op::compare) {
            if (eval_stepper_compare(n, ssa_vals, ssa_vals[node_id])) {
                inst_pos += 1u;
                continue;
            }
        } else if (op == prim_op::select) {
            const uint32_t cid = unpack_node_aux_u32(n);
            const bool cond = (ssa_vals[cid].u64 & 1ULL) != 0ULL;
            ssa_vals[node_id] = cond ? ssa_vals[n.lhs] : ssa_vals[n.rhs];
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::borrow_pin) {
            ssa_vals[node_id] = ssa_vals[n.lhs];
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::depend_watch || op == prim_op::guard_pred ||
                   op == prim_op::guard_epoch) {
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::critical_enter) {
            if (n.aux_id < 16u) {
                cursor.active_cs_mask |= static_cast<uint16_t>(1u << n.aux_id);
            }
            ssa_vals[node_id].u64 = n.aux_id;
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::critical_exit) {
            const auto s = static_cast<uint16_t>(ssa_vals[n.lhs].u64);
            if (s < 16u) {
                const uint16_t bit = static_cast<uint16_t>(1u << s);
                if ((cursor.active_cs_mask & bit) != 0u) {
                    cursor.active_cs_mask = static_cast<uint16_t>(cursor.active_cs_mask & ~bit);
                    if (host.on_unlock_cs != nullptr) {
                        (void)host.on_unlock_cs(host.ctx, s, &cursor);
                    }
                }
            }
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::span_release) {
            const auto s = static_cast<uint8_t>(ssa_vals[n.lhs].u64);
            if (s < V16_MAX_STREAMS) {
                const uint16_t bit = static_cast<uint16_t>(1u << s);
                if ((cursor.active_span_mask & bit) != 0u) {
                    cursor.active_span_mask =
                        static_cast<uint16_t>(cursor.active_span_mask & ~bit);
                    if (host.on_release_span != nullptr) {
                        host.on_release_span(host.ctx, s, &cursor);
                    }
                }
            }
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::region_branch || op == prim_op::region_jump) {
            uint32_t target_bb = n.aux_id;
            uint8_t arm = 0u;
            if (op == prim_op::region_branch) {
                const bool take_t = (ssa_vals[n.lhs].u64 & 1ULL) != 0ULL;
                target_bb = take_t ? n.aux_id : n.extra_u16;
                arm = take_t ? 0u : 1u;
            }
            const auto eargs = bb.edge_args[arm].span();
            if (target_bb == PRIM_RETURN_BB) {
                val_slot rvals_stack[16]{};
                val_rep rreps_stack[16]{};
                const size_t rcnt = eargs.size() <= 16u ? eargs.size() : 16u;
                for (size_t i = 0; i < rcnt; i += 1u) {
                    rvals_stack[i] = ssa_vals[eargs[i]];
                    rreps_stack[i] = resume_g.nodes[eargs[i]].rep;
                }
                uint64_t out_obj = (rcnt > 0u) ? rvals_stack[0].u64 : 0ULL;
                if (host.on_return != nullptr) {
                    const int rrc = host.on_return(
                        host.ctx, {rvals_stack, rcnt}, {rreps_stack, rcnt}, &out_obj);
                    if (rrc < 0) {
                        if (!dispatch_unwind(loc.bc_offset)) {
                            return {resume_status::raised, 0u, 0ULL};
                        }
                        at_block_head = true;
                        continue;
                    }
                }
                return {resume_status::returned, 0u, out_obj};
            }

            if (target_bb >= resume_g.blocks.size()) {
                return {resume_status::raised, 0u, 0ULL};
            }
            const auto params = resume_g.blocks[target_bb].params.span();
            if (params.size() != eargs.size()) {
                return {resume_status::raised, 0u, 0ULL};
            }
            // Parallel parameter transfer preserves backedge swap cycles (a, b) = (b, a).
            val_slot stack_stage[32]{};
            val_slot* stage = stack_stage;
            if (params.size() > 32u) {
                auto heap_stage = arena->alloc_array<val_slot>(params.size());
                if (heap_stage.empty()) return {resume_status::raised, 0u, 0ULL};
                stage = heap_stage.data();
            }
            for (size_t p = 0; p < params.size(); p += 1u) {
                stage[p] = ssa_vals[eargs[p]];
            }
            for (size_t p = 0; p < params.size(); p += 1u) {
                ssa_vals[params[p]] = stage[p];
            }
            backward_jump = (target_bb <= cur_bb);
            cur_bb = target_bb;
            inst_pos = 0u;
            ev_cur = resume_g.blocks[cur_bb].ev_begin;
            at_block_head = true;
            continue;
        } else if (op == prim_op::deopt_continue) {
            if (!dispatch_unwind(loc.bc_offset)) {
                return {resume_status::raised, 0u, 0ULL};
            }
            at_block_head = true;
            continue;
        }

        // Delegate host-dependent operations (box/unbox, memory, calls, overflow fallback).
        if (host.on_host_prim == nullptr) {
            if (!dispatch_unwind(loc.bc_offset)) return {resume_status::raised, 0u, 0ULL};
            at_block_head = true;
            continue;
        }
        const int hrc = host.on_host_prim(
            host.ctx, node_id, n, extra_args_for_node(resume_g, n), ssa_vals, &cursor);
        if (hrc < 0) {
            if (!dispatch_unwind(loc.bc_offset)) return {resume_status::raised, 0u, 0ULL};
            at_block_head = true;
            continue;
        }
        inst_pos += 1u;
    }

    return {resume_status::raised, 0u, 0ULL};
}

} // namespace v16::prim
