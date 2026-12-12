// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <new>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"

namespace v16::prim {
namespace {

void write_varint(substrate::arena_vec<uint8_t>& out, uint32_t v) noexcept {
    while (v >= 0x80u) {
        (void)out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7u;
    }
    (void)out.push_back(static_cast<uint8_t>(v));
}

[[nodiscard]] bool read_varint(std::span<const uint8_t> buf, size_t& pos, uint32_t& out) noexcept {
    uint32_t res = 0u, shift = 0u;
    while (pos < buf.size() && shift <= 28u) {
        const uint8_t byte = buf[pos++];
        res |= static_cast<uint32_t>(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0u) return out = res, true;
        shift += 7u;
    }
    return false;
}

template <typename T>
[[nodiscard]] bool clone_pod_list(substrate::compile_arena& arena, const pod_list<T>& src,
                                  pod_list<T>& dst) noexcept {
    dst = {};
    for (uint32_t i = 0; i < src.size; ++i)
        if (!dst.push(arena, src.data[i])) return false;
    return true;
}

template <typename T>
[[nodiscard]] bool clone_vec(const substrate::arena_vec<T>& src,
                             substrate::arena_vec<T>& dst) noexcept {
    return src.empty() || dst.append(src.data(), src.size());
}

[[nodiscard]] uint32_t emit_const_replacement(prim_graph& g, uint32_t bb_id, val_rep rep,
                                              const val_slot& slot, prim_loc loc) noexcept {
    prim_node cn{};
    cn.op    = static_cast<uint8_t>(prim_op::constant);
    cn.rep   = rep;
    cn.subop = static_cast<uint8_t>(const_kind::literal);
    cn.lhs   = g.intern_const(slot, rep);
    return g.insert_before_term(bb_id, cn, loc);
}

[[nodiscard]] bool try_eval_scalar(const prim_graph& g, const prim_node& n,
                                   const substrate::arena_vec<uint32_t>& lit_const,
                                   val_slot& out_slot, val_rep& out_rep) noexcept {
    auto cst = [&](uint32_t id) noexcept -> const val_slot* {
        return (id < lit_const.size() && lit_const[id] < g.consts.size())
            ? &g.consts[lit_const[id]]
            : nullptr;
    };
    const auto  op = static_cast<prim_op>(n.op);
    const auto* ls = cst(n.lhs);
    if (ls == nullptr) return false;
    if (op == prim_op::unary)
        return eval_prim_scalar_node(n, *ls, {}, out_slot, false) && (out_rep = n.rep, true);
    const auto* rs = cst(n.rhs);
    if (rs == nullptr) return false;
    if (op == prim_op::compare)
        return eval_prim_scalar_cmp(n, *ls, *rs, out_slot, false) &&
               (out_rep = val_rep::bool_, true);
    return (op == prim_op::binary || op == prim_op::divmod_floor) &&
           eval_prim_scalar_node(n, *ls, *rs, out_slot, false) && (out_rep = n.rep, true);
}

[[nodiscard]] bool node_is_pure_removable(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (is_terminator_op(op) || op_default_has_effect(op)) return false;
    switch (op) {
        case prim_op::constant: return static_cast<const_kind>(n.subop) == const_kind::literal;
        case prim_op::unary:
        case prim_op::binary: return static_cast<ovf_policy>(n.policy) == ovf_policy::wrap;
        case prim_op::compare:
        case prim_op::select:
        case prim_op::box:
        case prim_op::borrow_pin: return true;
        case prim_op::cast: return static_cast<cast_kind>(n.subop) != cast_kind::narrow_checked;
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) == pure_call_eff::pure_total &&
                   (n.policy & CALL_STEALS_ARG_REFS) == 0u;
        default: return false;
    }
}

void apply_subst_to_graph(prim_graph& g, payload_subst_table& subst) noexcept {
    if (subst.retired_count == 0u) return;
    subst.compress();
    subst.resolve_payload_slots({g.arg_pool.data(), g.arg_pool.size()});
    for (auto& bb : g.blocks) {
        subst.resolve_payload_slots(bb.edge_args[0].span());
        subst.resolve_payload_slots(bb.edge_args[1].span());
    }
    for (auto& node : g.nodes)
        remap_node_operands(g, node, [&](uint32_t& v) noexcept { v = subst.lookup(v); });
    for (auto& cp : g.cutpoints) {
        if (cp.slot_count == 0u) continue;
        auto tmp = g.arena->alloc_array<slot_binding>(cp.slot_count);
        if (tmp.empty() ||
            !decode_slot_map({g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                             cp.slot_map_offset, cp.slot_count, tmp)) continue;
        bool changed = false;
        for (uint16_t s = 0; s < cp.slot_count; ++s) {
            if (tmp[s].rep == val_rep::obj_ref) continue;
            const uint32_t mapped = subst.lookup(tmp[s].ssa_val_id);
            if (mapped != tmp[s].ssa_val_id && mapped < g.nodes.size() &&
                g.nodes[mapped].rep == tmp[s].rep) {
                tmp[s].ssa_val_id = mapped;
                changed = true;
            }
        }
        if (changed) cp.slot_map_offset = encode_slot_map(g, tmp);
    }
}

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

bool decode_slot_map(std::span<const uint8_t> stream, uint32_t offset, uint16_t count,
                     std::span<slot_binding> out) noexcept {
    if (out.size() < count || offset > stream.size()) return false;
    size_t pos = offset;
    for (uint16_t i = 0; i < count; ++i) {
        uint32_t vid = 0u, sidx = 0u, rtag = 0u;
        if (!read_varint(stream, pos, vid) || !read_varint(stream, pos, sidx) ||
            !read_varint(stream, pos, rtag)) return false;
        if (sidx > UINT16_MAX || rtag >= V16_REP_COUNT) return false;
        out[i] = {vid, static_cast<uint16_t>(sidx), static_cast<val_rep>(rtag)};
    }
    return true;
}

prim_graph* clone_opt_graph(const prim_graph& resume_g) noexcept {
    if (resume_g.oom()) return nullptr;
    auto* a   = resume_g.arena;
    void* mem = a->alloc_bytes(sizeof(prim_graph), alignof(prim_graph));
    if (!mem) return nullptr;
    auto* dst       = new (mem) prim_graph(*a, resume_g.local_count);
    dst->virt_count = resume_g.virt_count;
    if (!clone_vec(resume_g.nodes, dst->nodes) || !clone_vec(resume_g.locs, dst->locs) ||
        !clone_vec(resume_g.consts, dst->consts) ||
        !clone_vec(resume_g.const_reps, dst->const_reps) ||
        !clone_vec(resume_g.arg_pool, dst->arg_pool) ||
        !clone_vec(resume_g.rep_pairs, dst->rep_pairs) ||
        !clone_vec(resume_g.local_events, dst->local_events) ||
        !clone_vec(resume_g.cutpoints, dst->cutpoints) ||
        !clone_vec(resume_g.slot_map_bytes, dst->slot_map_bytes) ||
        !clone_vec(resume_g.exc_ranges, dst->exc_ranges) ||
        !dst->blocks.resize(resume_g.blocks.size(), prim_block{})) return nullptr;
    for (size_t b = 0; b < resume_g.blocks.size(); ++b) {
        const auto& sb  = resume_g.blocks[b];
        auto&       db  = dst->blocks[b];
        db.ev_begin     = sb.ev_begin;
        db.ev_end       = sb.ev_end;
        db.flags        = sb.flags;
        db.host_act_id  = sb.host_act_id;
        if (!clone_pod_list(*a, sb.params, db.params) ||
            !clone_pod_list(*a, sb.insts, db.insts) ||
            !clone_pod_list(*a, sb.in_edges, db.in_edges) ||
            !clone_pod_list(*a, sb.edge_args[0], db.edge_args[0]) ||
            !clone_pod_list(*a, sb.edge_args[1], db.edge_args[1])) return nullptr;
    }
    return dst->oom() ? nullptr : dst;
}

bool simplify_graph(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    auto*  arena         = opt_g.arena;
    size_t initial_insts = 0;
    for (const auto& bb : opt_g.blocks) initial_insts += bb.insts.size;
    if (metrics != nullptr)
        metrics->prim_nodes_initial =
            static_cast<uint16_t>(initial_insts > UINT16_MAX ? UINT16_MAX : initial_insts);

    const auto subst_cap = static_cast<uint32_t>(opt_g.nodes.size() + initial_insts + 16u);
    auto       subst     = payload_subst_table::create(*arena, subst_cap);
    if (subst.next.size() < subst_cap) return false;
    auto link_subst = [&](uint32_t old_id, uint32_t new_id) noexcept -> bool {
        const uint32_t src = subst.lookup(old_id), dst = subst.lookup(new_id);
        return src == dst || subst.record_redirect(src, dst);
    };

    substrate::arena_vec<uint32_t> lit_const(*arena);
    substrate::arena_vec<uint8_t>  kill_inst(*arena);
    if (!lit_const.resize(subst_cap, UINT32_MAX) || !kill_inst.resize(subst_cap, 0u)) return false;
    auto record_const = [&](uint32_t id, uint32_t cidx) noexcept -> bool {
        if (id >= lit_const.size() && !lit_const.resize(id + 64u, UINT32_MAX)) return false;
        return lit_const[id] = cidx, true;
    };
    auto get_const = [&](uint32_t id) noexcept -> uint32_t {
        return id < lit_const.size() ? lit_const[id] : UINT32_MAX;
    };
    auto is_int_const_val = [&](uint32_t id, int64_t expected) noexcept -> bool {
        if (id >= opt_g.nodes.size()) return false;
        const val_rep r = opt_g.nodes[id].rep;
        if (!is_scalar_rep(r) || is_fp_rep(r)) return false;
        const uint32_t cidx = get_const(id);
        return cidx != UINT32_MAX && opt_g.consts[cidx].i64 == expected;
    };
    auto mark_killed = [&](uint32_t id) noexcept -> bool {
        if (id >= kill_inst.size() && !kill_inst.resize(id + 64u, 0u)) return false;
        return kill_inst[id] = 1u, true;
    };

    for (size_t i = 0; i < opt_g.nodes.size(); ++i) {
        const auto& n = opt_g.nodes[i];
        if (static_cast<prim_op>(n.op) == prim_op::constant &&
            static_cast<const_kind>(n.subop) == const_kind::literal)
            if (!record_const(static_cast<uint32_t>(i), n.lhs)) return false;
    }

    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); ++b) {
        substrate::arena_vec<uint32_t> seen_guards(*arena);
        const uint32_t inst_cnt = opt_g.blocks[b].insts.size;
        for (uint32_t ii = 0; ii < inst_cnt; ++ii) {
            const uint32_t id = opt_g.blocks[b].insts.data[ii];
            prim_node      n  = opt_g.nodes[id];
            const auto     op = static_cast<prim_op>(n.op);

            if (op == prim_op::unary || op == prim_op::cast || op == prim_op::unbox ||
                op == prim_op::box || op == prim_op::guard_pred || op == prim_op::guard_epoch) {
                n.lhs = subst.lookup(n.lhs);
            } else if (op == prim_op::binary || op == prim_op::divmod_floor ||
                       op == prim_op::compare) {
                n.lhs = subst.lookup(n.lhs);
                n.rhs = subst.lookup(n.rhs);
            } else if (op == prim_op::select) {
                pack_node_aux_u32(n, subst.lookup(unpack_node_aux_u32(n)));
                n.lhs = subst.lookup(n.lhs);
                n.rhs = subst.lookup(n.rhs);
            }
            opt_g.nodes[id] = n;

            val_slot folded_slot{};
            val_rep  folded_rep = val_rep::void_;
            if (try_eval_scalar(opt_g, n, lit_const, folded_slot, folded_rep)) {
                const uint32_t cid =
                    emit_const_replacement(opt_g, 0u, folded_rep, folded_slot, opt_g.locs[id]);
                if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs) ||
                    !link_subst(id, cid) || !mark_killed(id)) return false;
                continue;
            }

            if (op == prim_op::binary && is_scalar_rep(n.rep) && !is_fp_rep(n.rep)) {
                const auto k    = static_cast<binary_kind>(n.subop);
                uint32_t   repl = UINT32_MAX;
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
                    if (!link_subst(id, repl) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::compare) {
                const auto in_rep = static_cast<val_rep>(n.policy);
                if (is_scalar_rep(in_rep) && !is_fp_rep(in_rep) && n.lhs == n.rhs) {
                    const auto p = static_cast<cmp_pred>(n.subop);
                    const bool refl = (p == cmp_pred::eq || p == cmp_pred::le ||
                                       p == cmp_pred::ge || p == cmp_pred::ule ||
                                       p == cmp_pred::uge);
                    const bool irrefl = (p == cmp_pred::ne || p == cmp_pred::lt ||
                                         p == cmp_pred::gt || p == cmp_pred::ult ||
                                         p == cmp_pred::ugt);
                    if (refl || irrefl) {
                        val_slot bslot{};
                        bslot.u64 = refl ? 1ULL : 0ULL;
                        const uint32_t cid = emit_const_replacement(
                            opt_g, 0u, val_rep::bool_, bslot, opt_g.locs[id]);
                        if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs) ||
                            !link_subst(id, cid) || !mark_killed(id)) return false;
                        continue;
                    }
                }
            }

            if (op == prim_op::select) {
                const uint32_t cidx = get_const(unpack_node_aux_u32(n));
                if (cidx != UINT32_MAX) {
                    const bool take_t = (opt_g.consts[cidx].u64 & 1ULL) != 0ULL;
                    if (!link_subst(id, take_t ? n.lhs : n.rhs) || !mark_killed(id)) return false;
                    continue;
                }
                if (n.lhs == n.rhs) {
                    if (!link_subst(id, n.lhs) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::unbox && n.lhs < opt_g.nodes.size()) {
                const auto& src = opt_g.nodes[n.lhs];
                if (static_cast<prim_op>(src.op) == prim_op::box &&
                    static_cast<val_rep>(src.policy) == n.rep) {
                    if (!link_subst(id, subst.lookup(src.lhs)) || !mark_killed(id)) return false;
                    continue;
                }
            }

            if (op == prim_op::guard_pred || op == prim_op::guard_epoch) {
                if (op == prim_op::guard_pred) {
                    const uint32_t cidx = get_const(n.lhs);
                    if (cidx != UINT32_MAX && (opt_g.consts[cidx].u64 & 1ULL) != 0ULL) {
                        if (!mark_killed(id)) return false;
                        continue;
                    }
                }
                bool dup = false;
                for (const uint32_t gid : seen_guards) {
                    const auto& prev = opt_g.nodes[gid];
                    if (prev.op == n.op && prev.lhs == n.lhs &&
                        (op == prim_op::guard_pred ||
                         (prev.extra_u16 == n.extra_u16 && prev.rhs == n.rhs))) {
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

    apply_subst_to_graph(opt_g, subst);

    substrate::arena_vec<uint32_t> def_bb(*arena);
    if (!def_bb.resize(opt_g.nodes.size(), 0u)) return false;
    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); ++b) {
        for (uint32_t p : opt_g.blocks[b].params.span()) if (p < def_bb.size()) def_bb[p] = b;
        for (uint32_t id : opt_g.blocks[b].insts.span()) if (id < def_bb.size()) def_bb[id] = b;
    }

    for (uint32_t b = 1u; b < static_cast<uint32_t>(opt_g.blocks.size()); ++b) {
        auto& hdr = opt_g.blocks[b];
        if ((hdr.flags & PRIM_BB_LOOP_HDR) == 0u) continue;
        uint32_t pre_bb = UINT32_MAX, ext_preds = 0u;
        for (const cfg_edge& e : hdr.in_edges.span())
            if (e.pred_bb < b) pre_bb = e.pred_bb, ++ext_preds;
        if (ext_preds != 1u || pre_bb == UINT32_MAX) continue;
        auto& pre = opt_g.blocks[pre_bb];
        if (pre.insts.empty()) continue;
        const auto& pre_term = opt_g.nodes[pre.insts.data[pre.insts.size - 1u]];
        if (static_cast<prim_op>(pre_term.op) != prim_op::region_jump) continue;
        bool pre_has_effect = false;
        for (uint32_t pid : pre.insts.span())
            if (op_default_has_effect(static_cast<prim_op>(opt_g.nodes[pid].op)))
                pre_has_effect = true;
        if (pre_has_effect) continue;

        bool hdr_effect_seen = false;
        for (uint32_t ii = 0; ii < hdr.insts.size; ++ii) {
            const uint32_t id = hdr.insts.data[ii];
            if (id < kill_inst.size() && kill_inst[id] != 0u) continue;
            const auto& n  = opt_g.nodes[id];
            const auto  op = static_cast<prim_op>(n.op);
            if (op_default_has_effect(op)) {
                hdr_effect_seen = true;
                break;
            }
            if (!hdr_effect_seen && op == prim_op::guard_epoch &&
                n.lhs < def_bb.size() && def_bb[n.lhs] <= pre_bb) {
                const uint32_t term_id              = pre.insts.data[pre.insts.size - 1u];
                pre.insts.data[pre.insts.size - 1u] = id;
                if (!pre.insts.push(*arena, term_id) || !mark_killed(id)) return false;
                def_bb[id]    = pre_bb;
                kill_inst[id] = 2u;
                if (metrics != nullptr)
                    metrics->guards_hoisted_licm =
                        static_cast<uint16_t>(metrics->guards_hoisted_licm + 1u);
            }
        }
        uint32_t w = 0u;
        for (uint32_t r = 0u; r < hdr.insts.size; ++r) {
            const uint32_t id = hdr.insts.data[r];
            if (id < kill_inst.size() && kill_inst[id] != 0u) {
                if (kill_inst[id] == 2u) kill_inst[id] = 0u;
                continue;
            }
            hdr.insts.data[w++] = id;
        }
        hdr.insts.size = w;
    }

    for (auto& bb : opt_g.blocks) {
        uint32_t w = 0u;
        for (uint32_t r = 0u; r < bb.insts.size; ++r) {
            const uint32_t id = bb.insts.data[r];
            if (id < kill_inst.size() && kill_inst[id] == 1u) continue;
            bb.insts.data[w++] = id;
        }
        bb.insts.size = w;
    }

    substrate::arena_vec<uint32_t> uses(*arena);
    if (!uses.resize(opt_g.nodes.size(), 0u)) return false;
    auto bump = [&](uint32_t u) noexcept { if (u < uses.size()) ++uses[u]; };
    for (const auto& bb : opt_g.blocks) {
        for (uint32_t id : bb.insts.span()) for_each_node_use(opt_g, opt_g.nodes[id], bump);
        for (uint8_t arm = 0; arm < 2u; ++arm)
            for (uint32_t a : bb.edge_args[arm].span()) bump(a);
    }
    for (const auto& cp : opt_g.cutpoints) {
        if (cp.slot_count == 0u) continue;
        auto tmp = arena->alloc_array<slot_binding>(cp.slot_count);
        if (!tmp.empty() &&
            decode_slot_map({opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                            cp.slot_map_offset, cp.slot_count, tmp))
            for (const auto& sb : tmp) bump(sb.ssa_val_id);
    }

    size_t final_insts = 0;
    for (size_t bi = opt_g.blocks.size(); bi > 0u;) {
        auto& insts = opt_g.blocks[--bi].insts;
        for (uint32_t r = insts.size; r > 0u;) {
            const uint32_t id = insts.data[--r];
            if (uses[id] == 0u && node_is_pure_removable(opt_g.nodes[id])) {
                for_each_node_use(opt_g, opt_g.nodes[id], [&](uint32_t u) noexcept {
                    if (u < uses.size() && uses[u] > 0u) --uses[u];
                });
                insts.erase_at(r);
            }
        }
        final_insts += insts.size;
    }

    if (metrics != nullptr)
        metrics->prim_nodes_final =
            static_cast<uint16_t>(final_insts > UINT16_MAX ? UINT16_MAX : final_insts);
    return !opt_g.oom();
}

} // namespace v16::prim
