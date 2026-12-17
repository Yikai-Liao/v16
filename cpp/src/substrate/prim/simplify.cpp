// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <new>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"

namespace v16::prim {
namespace {

/// Append an unsigned 32-bit integer in base-128 LEB varint encoding.
void write_varint(substrate::arena_vec<uint8_t>& out, uint32_t v) noexcept {
    while (v >= 0x80u) {
        (void)out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7u;
    }
    (void)out.push_back(static_cast<uint8_t>(v));
}

/// Decode one unsigned 32-bit base-128 LEB varint from buf advancing pos.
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

/// Copy all elements of src into dst inside the compile arena.
template<typename T>
[[nodiscard]] bool clone_vec(
    const substrate::arena_vec<T>& src, substrate::arena_vec<T>& dst
) noexcept {
    return src.empty() || dst.append(src.data(), src.size());
}

/// Emit a literal constant node before bb_id's terminator and return its node ID.
[[nodiscard]] uint32_t emit_const_replacement(
    prim_graph& g, uint32_t bb_id, val_rep rep, const val_slot& slot, prim_loc loc
) noexcept {
    prim_node cn{};
    cn.op    = static_cast<uint8_t>(prim_op::constant);
    cn.rep   = rep;
    cn.subop = static_cast<uint8_t>(const_kind::literal);
    cn.lhs   = g.intern_const(slot, rep);
    return g.insert_before_term(bb_id, cn, loc);
}

/// Fold a scalar unary, binary, divmod, or compare node when all inputs are literals.
[[nodiscard]] bool try_eval_scalar(
    const prim_graph&                     g,
    const prim_node&                      n,
    const substrate::arena_vec<uint32_t>& lit_const,
    val_slot&                             out_slot,
    val_rep&                              out_rep
) noexcept {
    auto cst = [&](uint32_t id) noexcept -> const val_slot* {
        return (id < lit_const.size() && lit_const[id] < g.consts.size()) ?
                   &g.consts[lit_const[id]] :
                   nullptr;
    };
    const auto  op = static_cast<prim_op>(n.op);
    const auto* ls = cst(n.lhs);
    if (ls == nullptr) return false;
    if (op == prim_op::unary)
        return eval_prim_scalar_node(n, *ls, {}, out_slot, false) && (out_rep = n.rep, true);
    const auto* rs = cst(n.rhs);
    if (rs == nullptr) return false;
    if (op == prim_op::compare)
        return eval_prim_scalar_cmp(n, *ls, *rs, out_slot, false)
               && (out_rep = val_rep::bool_, true);
    return (op == prim_op::binary || op == prim_op::divmod_floor)
           && eval_prim_scalar_node(n, *ls, *rs, out_slot, false) && (out_rep = n.rep, true);
}

/// Return true if a zero-use node has no observable control, fault, or memory effect.
[[nodiscard]] bool node_is_pure_removable(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (is_terminator_op(op) || op_default_has_effect(op)) return false;
    switch (op) {
    case prim_op::constant: return static_cast<const_kind>(n.subop) != const_kind::block_param;
    case prim_op::unary:
    case prim_op::binary: return static_cast<ovf_policy>(n.policy) == ovf_policy::wrap;
    case prim_op::compare:
    case prim_op::select:
    case prim_op::box:
    case prim_op::borrow_pin: return true;
    case prim_op::cast: return static_cast<cast_kind>(n.subop) != cast_kind::narrow_checked;
    case prim_op::call_frame_pure:
        return static_cast<pure_call_eff>(n.subop) == pure_call_eff::pure_total
               && (n.policy & CALL_STEALS_ARG_REFS) == 0u;
    default: return false;
    }
}

/// Resolve all payload substitution redirects across instructions, edges, events, and cutpoints.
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
    for (auto& ev : g.local_events) {
        if (ev.op == local_op::store && ev.ssa_val_id < g.nodes.size())
            ev.ssa_val_id = subst.lookup(ev.ssa_val_id);
    }
    for (auto& cp : g.cutpoints) {
        if (cp.slot_count == 0u) continue;
        auto tmp = g.arena->alloc_array<slot_binding>(cp.slot_count);
        if (tmp.empty()
            || !decode_slot_map(
                {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                tmp
            ))
            continue;
        bool changed = false;
        for (uint16_t s = 0; s < cp.slot_count; ++s) {
            if (tmp[s].rep == val_rep::obj_ref) continue;
            const uint32_t mapped = subst.lookup(tmp[s].ssa_val_id);
            if (mapped != tmp[s].ssa_val_id && mapped < g.nodes.size()
                && g.nodes[mapped].rep == tmp[s].rep) {
                tmp[s].ssa_val_id = mapped;
                changed           = true;
            }
        }
        if (changed) cp.slot_map_offset = encode_slot_map(g, tmp);
    }
}

/// Project selected blocks of src_g into a compact target graph and write back boundary cutpoints.
[[nodiscard]] prim_graph* project_graph_impl(
    const prim_graph& src_g, prim_graph* wb_g, std::span<const uint8_t> selected_blocks
) noexcept {
    if (src_g.oom() || src_g.blocks.empty() || src_g.arena == nullptr) return nullptr;
    auto*      a          = src_g.arena;
    const auto src_bcount = static_cast<uint32_t>(src_g.blocks.size());
    const auto src_ncount = static_cast<uint32_t>(src_g.nodes.size());
    auto       is_sel     = [&](uint32_t b) noexcept -> bool {
        return selected_blocks.empty() || (b < selected_blocks.size() && selected_blocks[b] != 0u);
    };
    if (!is_sel(0u)) return nullptr;

    const size_t orig_wb_cps = (wb_g != nullptr) ? wb_g->cutpoints.size() : 0u;
    const size_t orig_wb_sm  = (wb_g != nullptr) ? wb_g->slot_map_bytes.size() : 0u;
    auto         rollback    = [&]() noexcept -> prim_graph* {
        if (wb_g != nullptr) {
            (void)wb_g->cutpoints.resize(orig_wb_cps);
            (void)wb_g->slot_map_bytes.resize(orig_wb_sm);
        }
        return nullptr;
    };

    substrate::arena_vec<uint8_t>  keep_bb(*a);
    substrate::arena_vec<uint32_t> src_to_dst_bb(*a), stk(*a);
    if (!keep_bb.resize(src_bcount, 0u) || !src_to_dst_bb.resize(src_bcount, UINT32_MAX))
        return nullptr;

    bool has_boundary = false;
    if (selected_blocks.empty()) {
        for (uint32_t b = 0; b < src_bcount; ++b) keep_bb[b] = 1u;
    } else {
        keep_bb[0u] = 1u;
        if (!stk.push_back(0u)) return nullptr;
        while (!stk.empty()) {
            const uint32_t b = stk[stk.size() - 1u];
            (void)stk.resize(stk.size() - 1u);
            if (src_g.blocks[b].insts.empty()) return nullptr;
            bool ok = for_each_term_edge(src_g, b, [&](uint32_t s, uint8_t) noexcept {
                if (s == PRIM_RETURN_BB) return true;
                if (s >= src_bcount) return false;
                if (!is_sel(s)) {
                    has_boundary = true;
                    return true;
                }
                if (keep_bb[s] == 0u) {
                    keep_bb[s] = 1u;
                    return stk.push_back(s);
                }
                return true;
            });
            if (!ok) return nullptr;
        }
    }
    if (has_boundary && wb_g == nullptr) return nullptr;

    uint32_t hot_bcount = 0u;
    for (uint32_t b = 0; b < src_bcount; ++b) {
        if (keep_bb[b] != 0u) src_to_dst_bb[b] = hot_bcount++;
    }

    void* mem = a->alloc_bytes(sizeof(prim_graph), alignof(prim_graph));
    if (mem == nullptr) return nullptr;
    auto* dst       = new (mem) prim_graph(*a, src_g.local_count);
    dst->virt_count = src_g.virt_count;
    if (!clone_vec(src_g.consts, dst->consts) || !clone_vec(src_g.const_reps, dst->const_reps)
        || !clone_vec(src_g.local_events, dst->local_events)
        || !dst->blocks.resize(hot_bcount, prim_block{})) {
        return nullptr;
    }
    for (const exc_range& er : src_g.exc_ranges) {
        if (er.handler_bb_id < src_bcount && keep_bb[er.handler_bb_id] != 0u) {
            exc_range mapped_er     = er;
            mapped_er.handler_bb_id = src_to_dst_bb[er.handler_bb_id];
            if (!dst->exc_ranges.push_back(mapped_er)) return nullptr;
        }
    }

    substrate::arena_vec<uint32_t> src_to_dst(*a), hoisted_b0(*a);
    substrate::arena_vec<uint8_t>  used_cp(*a);
    if (!src_to_dst.resize(src_ncount, UINT32_MAX) || !used_cp.resize(src_g.cutpoints.size(), 0u)) {
        return nullptr;
    }

    auto record_resume_pc = [&](uint32_t did, uint32_t src_pc) noexcept -> bool {
        if (dst->opt_to_resume_pc.size() < dst->nodes.size()
            && !dst->opt_to_resume_pc.resize(dst->nodes.size(), UINT32_MAX)) {
            return false;
        }
        dst->opt_to_resume_pc[did] = src_pc;
        return true;
    };
    auto emit_mapped = [&](uint32_t src_id, const prim_node& n, prim_loc loc) noexcept -> uint32_t {
        const uint32_t did = dst->add_node(n, loc);
        if (did == UINT32_MAX || !record_resume_pc(did, src_id)) return UINT32_MAX;
        src_to_dst[src_id] = did;
        return did;
    };
    auto map_or_hoist = [&](uint32_t u) noexcept -> uint32_t {
        if (u >= src_ncount) return UINT32_MAX;
        if (src_to_dst[u] != UINT32_MAX) return src_to_dst[u];
        const auto& sn = src_g.nodes[u];
        if (static_cast<prim_op>(sn.op) != prim_op::constant
            || static_cast<const_kind>(sn.subop) == const_kind::block_param) {
            return UINT32_MAX;
        }
        const uint32_t did = emit_mapped(u, sn, src_g.locs[u]);
        if (did == UINT32_MAX || !hoisted_b0.push_back(did)) return UINT32_MAX;
        return did;
    };

    for (uint32_t sb = 0; sb < src_bcount; ++sb) {
        if (keep_bb[sb] == 0u) continue;
        const uint32_t db_id = src_to_dst_bb[sb];
        for (uint32_t pid : src_g.blocks[sb].params.span()) {
            if (pid >= src_ncount) return nullptr;
            prim_node pn        = src_g.nodes[pid];
            pn.aux_id           = static_cast<uint16_t>(db_id);
            const uint32_t dpid = emit_mapped(pid, pn, src_g.locs[pid]);
            if (dpid == UINT32_MAX || !dst->blocks[db_id].params.push(*a, dpid)) return nullptr;
        }
    }

    for (uint32_t sb = 0; sb < src_bcount; ++sb) {
        if (keep_bb[sb] == 0u) continue;
        const auto& sbb = src_g.blocks[sb];
        auto&       dbb = dst->blocks[src_to_dst_bb[sb]];
        dbb.ev_begin    = sbb.ev_begin;
        dbb.ev_end      = sbb.ev_end;
        dbb.flags       = sbb.flags;
        dbb.host_act_id = sbb.host_act_id;

        for (uint32_t src_id : sbb.insts.span()) {
            if (src_id >= src_ncount) return nullptr;
            prim_node  dn      = src_g.nodes[src_id];
            const auto op      = static_cast<prim_op>(dn.op);
            bool       args_ok = true;
            const auto extra   = src_g.extra_args_of(dn, &args_ok);
            if (!args_ok) return nullptr;
            if (!extra.empty()) {
                const uint32_t pool_off = dst->append_args(extra);
                if (dst->oom()) return nullptr;
                if (op == prim_op::alloc_virt || op == prim_op::stream_kernel)
                    dn.lhs = pool_off;
                else
                    dn.rhs = pool_off;
            }
            uint16_t cp_id = 0u;
            if (node_has_cutpoint(dn, cp_id) && cp_id < used_cp.size()) used_cp[cp_id] = 1u;
            const uint32_t did = emit_mapped(src_id, dn, src_g.locs[src_id]);
            if (did == UINT32_MAX || !dbb.insts.push(*a, did)) return nullptr;
        }
        for (uint32_t ev_i = sbb.ev_begin; ev_i < sbb.ev_end && ev_i < dst->local_events.size();
             ++ev_i) {
            auto& ev = dst->local_events[ev_i];
            if (ev.at_prim_pc < src_ncount && src_to_dst[ev.at_prim_pc] != UINT32_MAX)
                ev.at_prim_pc = src_to_dst[ev.at_prim_pc];
            if (ev.ssa_val_id < src_ncount) {
                const uint32_t mv = map_or_hoist(ev.ssa_val_id);
                if (mv != UINT32_MAX) ev.ssa_val_id = mv;
            }
        }
    }

    bool remap_bad = false;
    auto map_req   = [&](uint32_t& v) noexcept {
        const uint32_t mv = map_or_hoist(v);
        if (mv == UINT32_MAX)
            remap_bad = true;
        else
            v = mv;
    };
    for (uint32_t db = 0; db < hot_bcount; ++db) {
        for (uint32_t did : dst->blocks[db].insts.span())
            remap_node_operands(*dst, dst->nodes[did], map_req);
    }
    if (remap_bad) return nullptr;

    for (const auto& rp : src_g.rep_pairs) {
        if (rp.boxed_id < src_ncount && rp.unboxed_id < src_ncount
            && src_to_dst[rp.boxed_id] != UINT32_MAX && src_to_dst[rp.unboxed_id] != UINT32_MAX) {
            if (!dst->rep_pairs.push_back({src_to_dst[rp.boxed_id], src_to_dst[rp.unboxed_id]})) {
                return nullptr;
            }
        }
    }

    if (!clone_vec(src_g.cutpoints, dst->cutpoints)) return nullptr;
    for (size_t ci = 0; ci < dst->cutpoints.size(); ++ci) {
        auto& cp = dst->cutpoints[ci];
        if (used_cp[ci] == 0u) {
            cp.slot_count      = 0u;
            cp.slot_map_offset = 0u;
            cp.virt_obj_count  = 0u;
            cp.virt_plans      = nullptr;
            continue;
        }
        if (cp.slot_count == 0u) continue;
        auto binds = a->alloc_array<slot_binding>(cp.slot_count);
        if (binds.empty()
            || !decode_slot_map(
                {src_g.slot_map_bytes.data(), src_g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                binds
            )) {
            return nullptr;
        }
        for (auto& b : binds) {
            const uint32_t mv = map_or_hoist(b.ssa_val_id);
            if (mv == UINT32_MAX) return nullptr;
            b.ssa_val_id = mv;
        }
        cp.slot_map_offset = encode_slot_map(*dst, binds);
        if (dst->oom()) return nullptr;
    }

    cfg_dom_tree                   src_dom(*a);
    substrate::arena_vec<uint32_t> out_cs(*a), out_span(*a);
    substrate::arena_vec<uint16_t> src_virt_of(*a), vctor(*a), vfcnt(*a);
    substrate::arena_vec<uint32_t> out_locals(*a), out_vfields(*a);
    substrate::arena_vec<uint8_t>  cold_reads_slot(*a);
    auto           src_din = a->alloc_array<bitword_view>(has_boundary ? src_bcount : 0u);
    const uint16_t lcnt = src_g.local_count, vcnt = src_g.virt_count;
    uint16_t       vmax_f = 1u;

    if (has_boundary) {
        if (!src_dom.build(src_g) || !out_cs.resize(src_bcount, 0u)
            || !out_span.resize(src_bcount, 0u) || !src_virt_of.resize(src_ncount, UINT16_MAX)
            || (lcnt > 0u && !cold_reads_slot.resize(lcnt, 0u))) {
            return nullptr;
        }
        if (vcnt > 0u) {
            if (!vctor.resize(vcnt, 0u) || !vfcnt.resize(vcnt, 0u)) return nullptr;
            for (size_t i = 0; i < src_ncount; ++i) {
                const auto& n = src_g.nodes[i];
                if (static_cast<prim_op>(n.op) == prim_op::alloc_virt && n.rhs < vcnt) {
                    const auto vid = static_cast<uint16_t>(n.rhs);
                    src_virt_of[i] = vid;
                    vctor[vid]     = n.aux_id;
                    if (n.extra_u16 > vfcnt[vid]) vfcnt[vid] = n.extra_u16;
                    if (n.extra_u16 > vmax_f) vmax_f = n.extra_u16;
                }
            }
            for (bool chg = true; chg;) {
                chg = false;
                for (uint32_t b : src_dom.rpo) {
                    const auto& bb    = src_g.blocks[b];
                    const auto  preds = src_dom.preds_of(b);
                    for (uint32_t p = 0; b > 0u && !preds.empty() && p < bb.params.size; ++p) {
                        const uint32_t pid    = bb.params.data[p];
                        uint16_t       common = UINT16_MAX;
                        bool           first = true, bad = false;
                        for (const cfg_edge& e : preds) {
                            const auto& ea = src_g.blocks[e.pred_bb].edge_args[e.branch_arm];
                            if (p >= ea.size || ea.data[p] >= src_ncount) {
                                bad = true;
                                break;
                            }
                            const uint32_t aid = ea.data[p];
                            if (aid == pid) continue;
                            if (src_virt_of[aid] == UINT16_MAX
                                || (!first && src_virt_of[aid] != common)) {
                                bad = true;
                                break;
                            }
                            common = src_virt_of[aid], first = false;
                        }
                        const uint16_t nv = (!bad && !first) ? common : UINT16_MAX;
                        if (src_virt_of[pid] != nv) src_virt_of[pid] = nv, chg = true;
                    }
                    for (uint32_t id : bb.insts.span()) {
                        const auto& n  = src_g.nodes[id];
                        const auto  op = static_cast<prim_op>(n.op);
                        uint16_t    nv = src_virt_of[id];
                        if (op == prim_op::borrow_pin && n.lhs < src_ncount
                            && src_virt_of[n.lhs] != UINT16_MAX
                            && (n.rhs == UINT32_MAX
                                || (n.rhs < src_ncount
                                    && src_virt_of[n.rhs] == src_virt_of[n.lhs])))
                            nv = src_virt_of[n.lhs];
                        else if (
                            op == prim_op::retain_ref && n.lhs < src_ncount
                            && src_virt_of[n.lhs] != UINT16_MAX
                        )
                            nv = src_virt_of[n.lhs];
                        else if (
                            op == prim_op::select && n.lhs < src_ncount && n.rhs < src_ncount
                            && src_virt_of[n.lhs] != UINT16_MAX
                            && src_virt_of[n.lhs] == src_virt_of[n.rhs]
                        )
                            nv = src_virt_of[n.lhs];
                        if (src_virt_of[id] != nv) src_virt_of[id] = nv, chg = true;
                    }
                }
            }
        }

        for (uint32_t b = 0; lcnt > 0u && b < src_bcount; ++b) {
            if (keep_bb[b] != 0u) continue;
            const auto& bb = src_g.blocks[b];
            for (uint32_t ei = bb.ev_begin; ei < bb.ev_end && ei < src_g.local_events.size();
                 ++ei) {
                const auto& ev = src_g.local_events[ei];
                if (ev.slot_idx < lcnt && ev.op != local_op::store)
                    cold_reads_slot[ev.slot_idx] = 1u;
            }
        }

        substrate::arena_vec<uint8_t>  vis(*a), tok_cs(*a), tok_sp(*a);
        substrate::arena_vec<uint32_t> in_cs(*a), in_span(*a);
        if (!vis.resize(src_bcount, 0u) || !in_cs.resize(src_bcount, 0u)
            || !in_span.resize(src_bcount, 0u) || !tok_cs.resize(src_ncount, UINT8_MAX)
            || !tok_sp.resize(src_ncount, UINT8_MAX)) {
            return nullptr;
        }
        auto meet_tok = [&](const substrate::arena_vec<uint8_t>& tok,
                            uint32_t                             b,
                            uint32_t                             p) noexcept -> uint8_t {
            uint8_t common = UINT8_MAX;
            bool    first  = true;
            for (const cfg_edge& e : src_dom.preds_of(b)) {
                const auto& ea = src_g.blocks[e.pred_bb].edge_args[e.branch_arm];
                if (p >= ea.size || ea.data[p] >= src_ncount) return UINT8_MAX;
                const uint32_t aid = ea.data[p];
                if (aid == src_g.blocks[b].params.data[p]) continue;
                if (tok[aid] == UINT8_MAX || (!first && tok[aid] != common)) return UINT8_MAX;
                common = tok[aid], first = false;
            }
            return first ? UINT8_MAX : common;
        };
        vis[0u]            = 1u;
        bool mask_conflict = false;
        for (bool chg = true; chg && !mask_conflict;) {
            chg = false;
            for (uint32_t b : src_dom.rpo) {
                if (vis[b] == 0u || src_g.blocks[b].insts.empty()) continue;
                const auto& bb = src_g.blocks[b];
                for (uint32_t p = 0; b > 0u && p < bb.params.size; ++p) {
                    const uint32_t pid = bb.params.data[p];
                    const uint8_t  ncs = meet_tok(tok_cs, b, p);
                    const uint8_t  nsp = meet_tok(tok_sp, b, p);
                    if (tok_cs[pid] != ncs) tok_cs[pid] = ncs, chg = true;
                    if (tok_sp[pid] != nsp) tok_sp[pid] = nsp, chg = true;
                }
                uint32_t cm = in_cs[b], sm = in_span[b];
                for (uint32_t id : bb.insts.span()) {
                    const auto& n  = src_g.nodes[id];
                    const auto  op = static_cast<prim_op>(n.op);
                    if (op == prim_op::critical_enter && n.aux_id < 16u) {
                        cm |= (1u << n.aux_id);
                        tok_cs[id] = static_cast<uint8_t>(n.aux_id);
                    } else if (
                        op == prim_op::critical_exit && n.lhs < src_ncount && tok_cs[n.lhs] < 16u
                    ) {
                        cm &= ~(1u << tok_cs[n.lhs]);
                    } else if (op == prim_op::span_acquire && n.subop < V16_MAX_STREAMS) {
                        sm |= (1u << n.subop);
                        tok_sp[id] = n.subop;
                    } else if (
                        op == prim_op::span_release && n.lhs < src_ncount
                        && tok_sp[n.lhs] < V16_MAX_STREAMS
                    ) {
                        sm &= ~(1u << tok_sp[n.lhs]);
                    } else if (op == prim_op::borrow_pin && n.lhs < src_ncount) {
                        tok_cs[id] = tok_cs[n.lhs];
                        tok_sp[id] = tok_sp[n.lhs];
                    } else if (op == prim_op::select && n.lhs < src_ncount && n.rhs < src_ncount) {
                        tok_cs[id] = (tok_cs[n.lhs] == tok_cs[n.rhs]) ? tok_cs[n.lhs] : UINT8_MAX;
                        tok_sp[id] = (tok_sp[n.lhs] == tok_sp[n.rhs]) ? tok_sp[n.lhs] : UINT8_MAX;
                    }
                }
                out_cs[b]   = cm;
                out_span[b] = sm;
                (void)for_each_term_edge(src_g, b, [&](uint32_t s, uint8_t) noexcept {
                    if (s == PRIM_RETURN_BB || s >= src_bcount) return true;
                    if (vis[s] == 0u) {
                        vis[s]     = 1u;
                        in_cs[s]   = cm;
                        in_span[s] = sm;
                        chg        = true;
                    } else if (in_cs[s] != cm || in_span[s] != sm) {
                        mask_conflict = true;
                        return false;
                    }
                    return true;
                });
            }
        }
        if (mask_conflict) return nullptr;

        auto dblocks    = a->alloc_array<demand_block_desc>(src_bcount);
        auto sa         = alloc_bitwords(*a, src_ncount);
        auto sb_scratch = alloc_bitwords(*a, src_ncount);
        if (src_g.oom()) return nullptr;
        for (uint32_t b = 0; b < src_bcount; ++b) {
            src_din[b]                                = alloc_bitwords(*a, src_ncount);
            const auto&                            bb = src_g.blocks[b];
            substrate::arena_vec<uint32_t>         nuses(*a), ruses(*a);
            substrate::arena_vec<demand_edge_desc> dedges(*a);
            for (uint32_t id : bb.insts.span()) {
                for_each_node_use(src_g, src_g.nodes[id], [&](uint32_t u) noexcept {
                    (void)nuses.push_back(u);
                });
                uint16_t cp_id = 0u;
                if (node_has_cutpoint(src_g.nodes[id], cp_id) && cp_id < src_g.cutpoints.size()
                    && src_g.cutpoints[cp_id].slot_count > 0u) {
                    const auto& cp  = src_g.cutpoints[cp_id];
                    auto        tmp = a->alloc_array<slot_binding>(cp.slot_count);
                    if (!tmp.empty()
                        && decode_slot_map(
                            {src_g.slot_map_bytes.data(), src_g.slot_map_bytes.size()},
                            cp.slot_map_offset,
                            cp.slot_count,
                            tmp
                        )) {
                        for (const auto& it : tmp) (void)ruses.push_back(it.ssa_val_id);
                    }
                }
                const uint32_t bc = src_g.locs[id].bc_offset;
                for (const exc_range& er : src_g.exc_ranges) {
                    if (er.start_bc_offset <= bc && bc < er.end_bc_offset
                        && er.handler_bb_id < src_bcount) {
                        if (!src_g.blocks[er.handler_bb_id].params.empty()) return nullptr;
                        (void)dedges.push_back({er.handler_bb_id, {}, {}});
                    }
                }
            }
            for (uint32_t ei = bb.ev_begin; ei < bb.ev_end && ei < src_g.local_events.size();
                 ++ei) {
                const auto& ev = src_g.local_events[ei];
                if (ev.op == local_op::store && ev.ssa_val_id < src_ncount)
                    (void)ruses.push_back(ev.ssa_val_id);
            }
            (void)for_each_term_edge(src_g, b, [&](uint32_t s, uint8_t arm) noexcept {
                if (s == PRIM_RETURN_BB) {
                    for (uint32_t u : bb.edge_args[arm].span()) (void)nuses.push_back(u);
                } else if (
                    s < src_bcount && bb.edge_args[arm].size == src_g.blocks[s].params.size
                ) {
                    (void)dedges.push_back({s, bb.edge_args[arm].span(), {}});
                }
                return true;
            });
            auto dup_sp = [&]<typename Elem>(const substrate::arena_vec<Elem>& vec) noexcept {
                if (vec.empty()) return std::span<const Elem>{};
                auto buf = a->alloc_array<Elem>(vec.size());
                if (!buf.empty()) std::memcpy(buf.data(), vec.data(), vec.size() * sizeof(Elem));
                return std::span<const Elem>{buf.data(), buf.size()};
            };
            dblocks[b]
                = {bb.params.span(), bb.insts.span(), dup_sp(nuses), dup_sp(ruses), dup_sp(dedges)};
        }
        if (a->oom() || !propagate_edge_demand(dblocks, src_din, sa, sb_scratch)) return nullptr;

        const size_t                   ltotal  = static_cast<size_t>(src_bcount) * lcnt;
        const size_t                   vstride = static_cast<size_t>(vcnt) * vmax_f;
        const size_t                   vtotal  = static_cast<size_t>(src_bcount) * vstride;
        substrate::arena_vec<uint32_t> entry_loc(*a), cur_loc(*a), cur_vf(*a);
        if ((lcnt > 0u
             && (!entry_loc.resize(lcnt, K_LATTICE_BOT) || !out_locals.resize(ltotal, K_LATTICE_TOP)
                 || !cur_loc.resize(lcnt, K_LATTICE_BOT)))
            || (vcnt > 0u
                && (!out_vfields.resize(vtotal, K_LATTICE_TOP)
                    || !cur_vf.resize(vstride, K_LATTICE_BOT)))) {
            return nullptr;
        }
        if (lcnt > 0u) {
            const auto&                   bb0 = src_g.blocks[0u];
            substrate::arena_vec<uint8_t> p_claimed(*a);
            if (!p_claimed.resize(bb0.params.size, 0u)) return nullptr;
            for (const auto& ev : src_g.local_events) {
                if ((ev.op != local_op::load && ev.op != local_op::load_and_clear)
                    || ev.slot_idx >= lcnt || ev.ssa_val_id >= src_ncount)
                    continue;
                const uint32_t lhs = src_g.nodes[ev.ssa_val_id].lhs;
                for (uint32_t p = 0; p < bb0.params.size; ++p) {
                    if (bb0.params.data[p] == lhs && entry_loc[ev.slot_idx] == K_LATTICE_BOT) {
                        entry_loc[ev.slot_idx] = lhs;
                        p_claimed[p]           = 1u;
                    }
                }
            }
            for (uint32_t p = 0; p < bb0.params.size && p < lcnt; ++p) {
                if (p_claimed[p] == 0u && entry_loc[p] == K_LATTICE_BOT)
                    entry_loc[p] = bb0.params.data[p];
            }
        }

        for (bool chg = (lcnt > 0u || vcnt > 0u); chg;) {
            chg = false;
            for (uint32_t b : src_dom.rpo) {
                const auto& bb    = src_g.blocks[b];
                const auto  preds = src_dom.preds_of(b);
                for (uint16_t k = 0; k < lcnt; ++k)
                    cur_loc[k] = (b == 0u) ? entry_loc[k] : K_LATTICE_TOP;
                for (size_t k = 0; k < vstride; ++k)
                    cur_vf[k] = (b == 0u) ? K_LATTICE_BOT : K_LATTICE_TOP;
                for (const cfg_edge& e : (b > 0u ? preds : std::span<const cfg_edge>{})) {
                    for (uint16_t k = 0; k < lcnt; ++k)
                        cur_loc[k] = meet_lattice_val(
                            cur_loc[k], out_locals[static_cast<size_t>(e.pred_bb) * lcnt + k]
                        );
                    for (size_t k = 0; k < vstride; ++k)
                        cur_vf[k] = meet_lattice_val(
                            cur_vf[k], out_vfields[static_cast<size_t>(e.pred_bb) * vstride + k]
                        );
                }
                if (b > 0u && !preds.empty()) {
                    for (uint16_t k = 0; k < lcnt; ++k) {
                        if (cur_loc[k] != K_LATTICE_BOT) continue;
                        for (uint32_t p = 0; p < bb.params.size; ++p) {
                            const uint32_t pid   = bb.params.data[p];
                            bool           match = true, seen = false;
                            for (const cfg_edge& e : preds) {
                                const uint32_t pv
                                    = out_locals[static_cast<size_t>(e.pred_bb) * lcnt + k];
                                if (pv == K_LATTICE_TOP) continue;
                                const auto& ea = src_g.blocks[e.pred_bb].edge_args[e.branch_arm];
                                if (p >= ea.size || (ea.data[p] != pv && ea.data[p] != pid)) {
                                    match = false;
                                    break;
                                }
                                seen = true;
                            }
                            if (match && seen) {
                                cur_loc[k] = pid;
                                break;
                            }
                        }
                    }
                }
                for (uint32_t ei = bb.ev_begin;
                     lcnt > 0u && ei < bb.ev_end && ei < src_g.local_events.size();
                     ++ei) {
                    const auto& ev = src_g.local_events[ei];
                    if (ev.slot_idx >= lcnt) continue;
                    if (ev.op == local_op::store)
                        cur_loc[ev.slot_idx] = ev.ssa_val_id;
                    else if (ev.op == local_op::del || ev.op == local_op::load_and_clear)
                        cur_loc[ev.slot_idx] = K_LATTICE_BOT;
                    else if (
                        ev.op == local_op::load && cur_loc[ev.slot_idx] >= src_ncount
                        && ev.ssa_val_id < src_ncount && src_g.nodes[ev.ssa_val_id].lhs < src_ncount
                    )
                        cur_loc[ev.slot_idx] = src_g.nodes[ev.ssa_val_id].lhs;
                }
                for (uint32_t id : (vcnt > 0u ? bb.insts.span() : std::span<const uint32_t>{})) {
                    const auto& n  = src_g.nodes[id];
                    const auto  op = static_cast<prim_op>(n.op);
                    if (op == prim_op::alloc_virt && n.rhs < vcnt) {
                        const auto args = src_g.extra_args_of(n);
                        for (uint16_t f = 0; f < vmax_f; ++f)
                            cur_vf[static_cast<size_t>(n.rhs) * vmax_f + f]
                                = (f < args.size()) ? args[f] : K_LATTICE_BOT;
                    } else if (
                        op == prim_op::store_field && n.lhs < src_ncount
                        && src_virt_of[n.lhs] != UINT16_MAX
                    ) {
                        const uint16_t vid = src_virt_of[n.lhs];
                        if (n.aux_id < vfcnt[vid])
                            cur_vf[static_cast<size_t>(vid) * vmax_f + n.aux_id]
                                = src_g.stored_val_id(n);
                    }
                }
                for (uint16_t k = 0; k < lcnt; ++k) {
                    const size_t idx = static_cast<size_t>(b) * lcnt + k;
                    if (out_locals[idx] != cur_loc[k]) out_locals[idx] = cur_loc[k], chg = true;
                }
                for (size_t k = 0; k < vstride; ++k) {
                    const size_t idx = static_cast<size_t>(b) * vstride + k;
                    if (out_vfields[idx] != cur_vf[k]) out_vfields[idx] = cur_vf[k], chg = true;
                }
            }
        }
    }

    for (uint32_t sb = 0; sb < src_bcount; ++sb) {
        if (keep_bb[sb] == 0u) continue;
        const uint32_t dst_b       = src_to_dst_bb[sb];
        const auto&    sbb         = src_g.blocks[sb];
        const uint32_t src_term_id = sbb.insts.data[sbb.insts.size - 1u];
        const uint32_t dst_term_id
            = dst->blocks[dst_b].insts.data[dst->blocks[dst_b].insts.size - 1u];
        const auto top = static_cast<prim_op>(dst->nodes[dst_term_id].op);

        auto copy_hot_eargs = [&](uint8_t arm) noexcept -> bool {
            for (uint32_t u : sbb.edge_args[arm].span()) {
                const uint32_t mv = map_or_hoist(u);
                if (mv == UINT32_MAX || !dst->blocks[dst_b].edge_args[arm].push(*a, mv))
                    return false;
            }
            return true;
        };

        auto wire_arm = [&](uint8_t arm, uint32_t src_succ, uint16_t& out_dst_bb) noexcept -> bool {
            if (src_succ == PRIM_RETURN_BB) {
                if (!copy_hot_eargs(arm)) return false;
                out_dst_bb = PRIM_RETURN_BB;
                return true;
            }
            if (src_succ >= src_bcount) return false;
            if (keep_bb[src_succ] != 0u) {
                const uint32_t dst_succ = src_to_dst_bb[src_succ];
                if (!copy_hot_eargs(arm)
                    || !dst->blocks[dst_succ].in_edges.push(*a, cfg_edge{dst_b, arm})) {
                    return false;
                }
                out_dst_bb = static_cast<uint16_t>(dst_succ);
                return true;
            }

            const auto& ubb = src_g.blocks[src_succ];
            if (ubb.insts.empty() || wb_g == nullptr
                || dst->cutpoints.size() != wb_g->cutpoints.size()
                || dst->cutpoints.size() >= UINT16_MAX) {
                return false;
            }
            const auto eargs   = sbb.edge_args[arm].span();
            const auto tparams = ubb.params.span();
            if (tparams.size() != eargs.size()) return false;

            substrate::arena_vec<slot_binding>  dst_binds(*a), wb_binds(*a);
            substrate::arena_vec<virt_obj_plan> vplans(*a);
            uint32_t                            next_slot     = lcnt;
            uint64_t                            planned_vmask = 0ULL;

            for (uint16_t k = 0; k < lcnt; ++k) {
                uint32_t slv = out_locals[static_cast<size_t>(sb) * lcnt + k];
                if (slv >= src_ncount) {
                    for (uint32_t ei = ubb.ev_begin;
                         ei < ubb.ev_end && ei < src_g.local_events.size();
                         ++ei) {
                        const auto& ev = src_g.local_events[ei];
                        if (ev.slot_idx != k) continue;
                        if ((ev.op == local_op::load || ev.op == local_op::load_and_clear)
                            && ev.ssa_val_id < src_ncount) {
                            const uint32_t lhs = src_g.nodes[ev.ssa_val_id].lhs;
                            for (size_t p = 0; p < tparams.size(); ++p)
                                if (tparams[p] == lhs) slv = eargs[p];
                            if (slv >= src_ncount && lhs < src_ncount) slv = lhs;
                        }
                        break;
                    }
                }
                if (slv >= src_ncount) continue;
                const auto& ln = src_g.nodes[slv];
                if (static_cast<prim_op>(ln.op) == prim_op::constant
                    && static_cast<const_kind>(ln.subop) == const_kind::unbound) {
                    continue;
                }
                if (src_virt_of[slv] != UINT16_MAX) {
                    if (cold_reads_slot[k] != 0u) return false;
                    continue;
                }
                const uint32_t dst_slv = map_or_hoist(slv);
                if (dst_slv == UINT32_MAX || ln.rep == val_rep::exact_acc) continue;
                if (!dst_binds.push_back({dst_slv, k, ln.rep})
                    || !wb_binds.push_back({slv, k, ln.rep})) {
                    return false;
                }
            }

            for (size_t p = 0; p < tparams.size(); ++p) {
                const uint32_t spid = tparams[p], said = eargs[p];
                if (spid >= src_ncount || said >= src_ncount || src_virt_of[said] != UINT16_MAX
                    || src_g.nodes[spid].rep == val_rep::exact_acc || next_slot >= V16_MAX_LOCALS) {
                    return false;
                }
                const uint32_t dst_aid = map_or_hoist(said);
                if (dst_aid == UINT32_MAX) return false;
                const auto    sidx = static_cast<uint16_t>(next_slot++);
                const val_rep rep  = src_g.nodes[spid].rep;
                if (!dst_binds.push_back({dst_aid, sidx, rep})
                    || !wb_binds.push_back({spid, sidx, rep})) {
                    return false;
                }
            }

            bool live_ok = true;
            src_din[src_succ].for_each_set_bit([&](uint32_t sv) noexcept {
                if (!live_ok || sv >= src_ncount) return;
                for (uint32_t tp : tparams) {
                    if (tp == sv) return;
                }
                const auto& sn  = src_g.nodes[sv];
                const auto  sop = static_cast<prim_op>(sn.op);
                if (sop == prim_op::constant
                    && static_cast<const_kind>(sn.subop) != const_kind::block_param) {
                    return;
                }
                if (src_virt_of[sv] != UINT16_MAX) {
                    if (sop != prim_op::alloc_virt && sop != prim_op::borrow_pin) {
                        live_ok = false;
                        return;
                    }
                    const uint16_t vid = src_virt_of[sv];
                    if (vid >= vcnt || vid >= 64u) {
                        live_ok = false;
                        return;
                    }
                    if ((planned_vmask & (1ULL << vid)) != 0ULL) return;
                    planned_vmask |= (1ULL << vid);
                    const uint16_t fcnt = vfcnt[vid];
                    if (fcnt > 0u && next_slot < V16_HOT_SLOTS
                        && next_slot + fcnt > V16_HOT_SLOTS) {
                        next_slot = V16_HOT_SLOTS;
                    }
                    if (next_slot + fcnt > V16_MAX_LOCALS) {
                        live_ok = false;
                        return;
                    }
                    const auto fstart = static_cast<uint16_t>(next_slot);
                    next_slot += fcnt;
                    const size_t base_vf = (static_cast<size_t>(sb) * vcnt + vid) * vmax_f;
                    for (uint16_t f = 0; f < fcnt; ++f) {
                        const uint32_t sfv = out_vfields[base_vf + f];
                        if (sfv >= src_ncount || src_g.nodes[sfv].rep == val_rep::exact_acc) {
                            live_ok = false;
                            return;
                        }
                        const uint32_t dst_fv = map_or_hoist(sfv);
                        if (dst_fv == UINT32_MAX) {
                            live_ok = false;
                            return;
                        }
                        const auto    fs   = static_cast<uint16_t>(fstart + f);
                        const val_rep frep = src_g.nodes[sfv].rep;
                        if (!dst_binds.push_back({dst_fv, fs, frep})
                            || !wb_binds.push_back({sfv, fs, frep})) {
                            live_ok = false;
                            return;
                        }
                    }
                    if (!vplans.push_back({vid, vctor[vid], fstart, fcnt})) live_ok = false;
                    return;
                }
                const uint32_t dst_sv = map_or_hoist(sv);
                if (dst_sv == UINT32_MAX || sn.rep == val_rep::exact_acc
                    || next_slot >= V16_MAX_LOCALS) {
                    live_ok = false;
                    return;
                }
                const auto sidx = static_cast<uint16_t>(next_slot++);
                if (!dst_binds.push_back({dst_sv, sidx, sn.rep})
                    || !wb_binds.push_back({sv, sidx, sn.rep})) {
                    live_ok = false;
                }
            });
            if (!live_ok || dst_binds.size() > UINT16_MAX) return false;

            const virt_obj_plan* vp_ptr = nullptr;
            if (!vplans.empty()) {
                auto vp_buf = a->alloc_array<virt_obj_plan>(vplans.size());
                if (vp_buf.empty()) return false;
                std::memcpy(vp_buf.data(), vplans.data(), vplans.size() * sizeof(virt_obj_plan));
                vp_ptr = vp_buf.data();
            }

            const auto     new_cp_id = static_cast<uint16_t>(dst->cutpoints.size());
            const uint32_t resume_pc = ubb.insts.data[0];
            const prim_loc rloc      = (resume_pc < src_g.locs.size()) ? src_g.locs[resume_pc] :
                                                                         prim_loc{0u, V16_NO_LINE};

            cutpoint_desc base_cp{};
            base_cp.cutpoint_id      = new_cp_id;
            base_cp.resume_prim_pc   = resume_pc;
            base_cp.resume_ev_idx    = ubb.ev_begin;
            base_cp.bc_offset        = rloc.bc_offset;
            base_cp.active_cs_mask   = out_cs[sb];
            base_cp.active_span_mask = out_span[sb];
            base_cp.virt_obj_count   = static_cast<uint16_t>(vplans.size());
            base_cp.slot_count       = static_cast<uint16_t>(dst_binds.size());
            base_cp.virt_plans       = vp_ptr;

            cutpoint_desc dst_cp = base_cp;
            cutpoint_desc wb_cp  = base_cp;
            dst_cp.slot_map_offset
                = dst_binds.empty() ? 0u :
                                      encode_slot_map(*dst, {dst_binds.data(), dst_binds.size()});
            wb_cp.slot_map_offset = wb_binds.empty() ?
                                        0u :
                                        encode_slot_map(*wb_g, {wb_binds.data(), wb_binds.size()});
            if (dst->oom() || wb_g->oom() || !dst->cutpoints.push_back(dst_cp)
                || !wb_g->cutpoints.push_back(wb_cp)) {
                return false;
            }

            const auto deopt_bb = static_cast<uint32_t>(dst->blocks.size());
            if (!dst->ensure_block(deopt_bb)) return false;
            auto& dblk    = dst->blocks[deopt_bb];
            dblk.ev_begin = static_cast<uint32_t>(dst->local_events.size());
            dblk.ev_end   = dblk.ev_begin;
            if (!dblk.in_edges.push(*a, cfg_edge{dst_b, arm})) return false;

            prim_node dcn{};
            dcn.op                = static_cast<uint8_t>(prim_op::deopt_continue);
            dcn.rep               = val_rep::void_;
            dcn.subop             = V16_FAULT_NONE;
            dcn.aux_id            = new_cp_id;
            const uint32_t dcn_id = dst->emit_inst(deopt_bb, dcn, rloc);
            if (dcn_id == UINT32_MAX || !record_resume_pc(dcn_id, src_term_id)) return false;
            out_dst_bb = static_cast<uint16_t>(deopt_bb);
            return true;
        };

        if (top == prim_op::region_jump) {
            uint16_t d0 = 0u;
            if (!wire_arm(0u, src_g.nodes[src_term_id].aux_id, d0)) return rollback();
            dst->nodes[dst_term_id].aux_id = d0;
        } else if (top == prim_op::region_branch) {
            const auto& sterm = src_g.nodes[src_term_id];
            uint16_t    d0 = 0u, d1 = 0u;
            if (!wire_arm(0u, sterm.aux_id, d0) || !wire_arm(1u, sterm.extra_u16, d1))
                return rollback();
            dst->nodes[dst_term_id].aux_id    = d0;
            dst->nodes[dst_term_id].extra_u16 = d1;
        }
    }

    if (!hoisted_b0.empty()) {
        auto&          b0_insts = dst->blocks[0u].insts;
        const uint32_t orig_n   = b0_insts.size;
        const auto     hoist_n  = static_cast<uint32_t>(hoisted_b0.size());
        for (uint32_t i = 0; i < hoist_n; ++i) {
            if (!b0_insts.push(*a, 0u)) return rollback();
        }
        for (uint32_t i = orig_n; i > 0u; --i) {
            b0_insts.data[i - 1u + hoist_n] = b0_insts.data[i - 1u];
        }
        for (uint32_t i = 0; i < hoist_n; ++i) { b0_insts.data[i] = hoisted_b0[i]; }
    }

    return dst->oom() ? rollback() : dst;
}

}   // namespace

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

bool decode_slot_map(
    std::span<const uint8_t> stream, uint32_t offset, uint16_t count, std::span<slot_binding> out
) noexcept {
    if (out.size() < count || offset > stream.size()) return false;
    size_t pos = offset;
    for (uint16_t i = 0; i < count; ++i) {
        uint32_t vid = 0u, sidx = 0u, rtag = 0u;
        if (!read_varint(stream, pos, vid) || !read_varint(stream, pos, sidx)
            || !read_varint(stream, pos, rtag))
            return false;
        if (sidx > UINT16_MAX || rtag >= V16_REP_COUNT) return false;
        out[i] = {vid, static_cast<uint16_t>(sidx), static_cast<val_rep>(rtag)};
    }
    return true;
}

prim_graph* project_opt_graph(
    prim_graph& resume_g, std::span<const uint8_t> selected_blocks
) noexcept {
    return project_graph_impl(resume_g, &resume_g, selected_blocks);
}

bool simplify_graph(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    auto*  arena         = opt_g.arena;
    size_t initial_insts = 0;
    for (const auto& bb : opt_g.blocks) initial_insts += bb.insts.size;
    if (metrics != nullptr)
        metrics->prim_nodes_initial
            = static_cast<uint16_t>(initial_insts > UINT16_MAX ? UINT16_MAX : initial_insts);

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
        if (static_cast<prim_op>(n.op) == prim_op::constant
            && static_cast<const_kind>(n.subop) == const_kind::literal)
            if (!record_const(static_cast<uint32_t>(i), n.lhs)) return false;
    }

    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); ++b) {
        substrate::arena_vec<uint32_t> seen_guards(*arena);
        const uint32_t                 inst_cnt = opt_g.blocks[b].insts.size;
        for (uint32_t ii = 0; ii < inst_cnt; ++ii) {
            const uint32_t id = opt_g.blocks[b].insts.data[ii];
            prim_node      n  = opt_g.nodes[id];
            const auto     op = static_cast<prim_op>(n.op);

            remap_node_operands(opt_g, n, [&](uint32_t& v) noexcept { v = subst.lookup(v); });
            opt_g.nodes[id] = n;

            val_slot folded_slot{};
            val_rep  folded_rep = val_rep::void_;
            if (try_eval_scalar(opt_g, n, lit_const, folded_slot, folded_rep)) {
                const uint32_t cid
                    = emit_const_replacement(opt_g, 0u, folded_rep, folded_slot, opt_g.locs[id]);
                if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs)
                    || !link_subst(id, cid) || !mark_killed(id))
                    return false;
                continue;
            }

            if (op == prim_op::binary && is_scalar_rep(n.rep) && !is_fp_rep(n.rep)) {
                const auto k    = static_cast<binary_kind>(n.subop);
                uint32_t   repl = UINT32_MAX;
                if (k == binary_kind::add) {
                    if (is_int_const_val(n.rhs, 0))
                        repl = n.lhs;
                    else if (is_int_const_val(n.lhs, 0))
                        repl = n.rhs;
                } else if (
                    k == binary_kind::sub || k == binary_kind::bit_or || k == binary_kind::bit_xor
                ) {
                    if (is_int_const_val(n.rhs, 0)) repl = n.lhs;
                } else if (k == binary_kind::mul) {
                    if (is_int_const_val(n.rhs, 1))
                        repl = n.lhs;
                    else if (is_int_const_val(n.lhs, 1))
                        repl = n.rhs;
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
                    const bool refl
                        = (p == cmp_pred::eq || p == cmp_pred::le || p == cmp_pred::ge
                           || p == cmp_pred::ule || p == cmp_pred::uge);
                    const bool irrefl
                        = (p == cmp_pred::ne || p == cmp_pred::lt || p == cmp_pred::gt
                           || p == cmp_pred::ult || p == cmp_pred::ugt);
                    if (refl || irrefl) {
                        val_slot bslot{};
                        bslot.u64          = refl ? 1ULL : 0ULL;
                        const uint32_t cid = emit_const_replacement(
                            opt_g, 0u, val_rep::bool_, bslot, opt_g.locs[id]
                        );
                        if (cid == UINT32_MAX || !record_const(cid, opt_g.nodes[cid].lhs)
                            || !link_subst(id, cid) || !mark_killed(id))
                            return false;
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
                if (static_cast<prim_op>(src.op) == prim_op::box
                    && static_cast<val_rep>(src.policy) == n.rep) {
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
                    if (prev.op == n.op && prev.lhs == n.lhs
                        && (op == prim_op::guard_pred
                            || (prev.subop == n.subop && prev.extra_u16 == n.extra_u16
                                && prev.rhs == n.rhs))) {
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
        for (uint32_t p : opt_g.blocks[b].params.span())
            if (p < def_bb.size()) def_bb[p] = b;
        for (uint32_t id : opt_g.blocks[b].insts.span())
            if (id < def_bb.size()) def_bb[id] = b;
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
            if (!hdr_effect_seen && op == prim_op::guard_epoch && n.lhs < def_bb.size()
                && def_bb[n.lhs] <= pre_bb
                && (!guard_epoch_has_ssa_rhs(n)
                    || (n.rhs < def_bb.size() && def_bb[n.rhs] <= pre_bb))) {
                const uint32_t term_id              = pre.insts.data[pre.insts.size - 1u];
                pre.insts.data[pre.insts.size - 1u] = id;
                if (!pre.insts.push(*arena, term_id) || !mark_killed(id)) return false;
                def_bb[id]    = pre_bb;
                kill_inst[id] = 2u;
                if (metrics != nullptr)
                    metrics->guards_hoisted_licm
                        = static_cast<uint16_t>(metrics->guards_hoisted_licm + 1u);
            }
        }
        compact_block_insts(opt_g, hdr, [&](uint32_t id) noexcept {
            if (id < kill_inst.size() && kill_inst[id] != 0u) {
                if (kill_inst[id] == 2u) kill_inst[id] = 0u;
                return true;
            }
            return false;
        });
    }

    for (auto& bb : opt_g.blocks) {
        compact_block_insts(opt_g, bb, [&](uint32_t id) noexcept {
            return id < kill_inst.size() && kill_inst[id] == 1u;
        });
    }

    substrate::arena_vec<uint32_t> uses(*arena);
    if (!uses.resize(opt_g.nodes.size(), 0u)) return false;
    auto bump = [&](uint32_t u) noexcept {
        if (u < uses.size()) ++uses[u];
    };
    for (const auto& bb : opt_g.blocks) {
        for (uint32_t id : bb.insts.span()) for_each_node_use(opt_g, opt_g.nodes[id], bump);
        for (uint8_t arm = 0; arm < 2u; ++arm)
            for (uint32_t a : bb.edge_args[arm].span()) bump(a);
    }
    for (const auto& ev : opt_g.local_events) {
        if (ev.op == local_op::store) bump(ev.ssa_val_id);
    }
    for (const auto& cp : opt_g.cutpoints) {
        if (cp.slot_count == 0u) continue;
        auto tmp = arena->alloc_array<slot_binding>(cp.slot_count);
        if (!tmp.empty()
            && decode_slot_map(
                {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                tmp
            ))
            for (const auto& sb : tmp) bump(sb.ssa_val_id);
    }

    size_t final_insts = 0;
    for (size_t bi = opt_g.blocks.size(); bi > 0u;) {
        auto& bb    = opt_g.blocks[--bi];
        auto& insts = bb.insts;
        for (uint32_t r = insts.size; r > 0u;) {
            const uint32_t id = insts.data[--r];
            if (uses[id] == 0u && node_is_pure_removable(opt_g.nodes[id])) {
                for_each_node_use(opt_g, opt_g.nodes[id], [&](uint32_t u) noexcept {
                    if (u < uses.size() && uses[u] > 0u) --uses[u];
                });
                insts.erase_at(r);
                if (r < insts.size) {
                    for (uint32_t ei = bb.ev_begin;
                         ei < bb.ev_end && ei < opt_g.local_events.size();
                         ++ei) {
                        if (opt_g.local_events[ei].at_prim_pc == id)
                            opt_g.local_events[ei].at_prim_pc = insts.data[r];
                    }
                }
            }
        }
        final_insts += insts.size;
    }

    if (metrics != nullptr)
        metrics->prim_nodes_final
            = static_cast<uint16_t>(final_insts > UINT16_MAX ? UINT16_MAX : final_insts);
    return !opt_g.oom();
}

}   // namespace v16::prim
