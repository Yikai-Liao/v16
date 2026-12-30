// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <algorithm>
#include <cstring>
#include <new>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"

namespace v16::prim {
namespace {

using substrate::arena_vec;
using substrate::compile_arena;

/// Append an unsigned 32-bit integer in base-128 LEB varint encoding.
void write_varint(arena_vec<uint8_t>& out, uint32_t v) noexcept {
    while (v >= 0x80u) {
        (void)out.push_back(uint8_t((v & 0x7Fu) | 0x80u));
        v >>= 7u;
    }
    (void)out.push_back(uint8_t(v));
}

/// Decode one unsigned 32-bit base-128 LEB varint from buf advancing pos.
[[nodiscard]] bool read_varint(std::span<const uint8_t> buf, size_t& pos, uint32_t& out) noexcept {
    uint32_t res = 0u;
    for (uint32_t shift = 0u; pos < buf.size() && shift <= 28u; shift += 7u) {
        const uint8_t b = buf[pos++];
        res |= uint32_t(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            out = res;
            return true;
        }
    }
    return false;
}

/// Copy all elements of src into dst inside the compile arena.
template<typename T>
[[nodiscard]] bool clone_vec(const arena_vec<T>& src, arena_vec<T>& dst) noexcept {
    return src.empty() || dst.append(src.data(), src.size());
}

/// Duplicate vec into an immutable arena span.
template<typename T>
[[nodiscard]] std::span<const T> dup_span(compile_arena& a, const arena_vec<T>& vec) noexcept {
    if (vec.empty()) return {};
    auto buf = a.alloc_array<T>(vec.size());
    if (!buf.empty()) std::memcpy(buf.data(), vec.data(), vec.size() * sizeof(T));
    return buf;
}

/// Emit a literal constant node before bb_id's terminator and return its node ID.
[[nodiscard]] uint32_t emit_const(
    prim_graph& g, uint32_t bb_id, val_rep rep, const val_slot& slot, prim_loc loc
) noexcept {
    prim_node cn{};
    cn.op    = uint8_t(prim_op::constant);
    cn.rep   = rep;
    cn.subop = uint8_t(const_kind::literal);
    cn.lhs   = g.intern_const(slot, rep);
    return g.insert_before_term(bb_id, cn, loc);
}

/// Fold a scalar unary, binary, divmod, or compare node when all inputs are literals.
[[nodiscard]] bool try_eval_scalar(
    const prim_graph&          g,
    const prim_node&           n,
    const arena_vec<uint32_t>& lits,
    val_slot&                  out,
    val_rep&                   rep
) noexcept {
    auto cst = [&](uint32_t id) noexcept -> const val_slot* {
        return (id < lits.size() && lits[id] < g.consts.size()) ? &g.consts[lits[id]] : nullptr;
    };
    const auto  op = prim_op(n.op);
    const auto* ls = cst(n.lhs);
    if (!ls) return false;
    if (op == prim_op::unary && eval_prim_scalar_node(n, *ls, {}, out, false)) {
        rep = n.rep;
        return true;
    }
    const auto* rs = cst(n.rhs);
    if (!rs) return false;
    if (op == prim_op::compare && eval_prim_scalar_cmp(n, *ls, *rs, out, false)) {
        rep = val_rep::bool_;
        return true;
    }
    if ((op == prim_op::binary || op == prim_op::divmod_floor)
        && eval_prim_scalar_node(n, *ls, *rs, out, false)) {
        rep = n.rep;
        return true;
    }
    return false;
}

/// Return true if a zero-use node has no observable control, fault, or memory effect.
[[nodiscard]] constexpr bool node_is_pure_removable(const prim_node& n) noexcept {
    using enum prim_op;
    const auto op = prim_op(n.op);
    if (is_terminator_op(op) || op_default_has_effect(op)) return false;
    switch (op) {
    case constant: return const_kind(n.subop) != const_kind::block_param;
    case unary:
    case binary: return ovf_policy(n.policy) == ovf_policy::wrap;
    case compare:
    case select:
    case box:
    case borrow_pin: return true;
    case cast: return cast_kind(n.subop) != cast_kind::narrow_checked;
    case call_frame_pure:
        return pure_call_eff(n.subop) == pure_call_eff::pure_total
               && (n.policy & CALL_STEALS_ARG_REFS) == 0u;
    default: return false;
    }
}

struct ProjectCtx {
    const prim_graph&       src;
    prim_graph*             wb;
    compile_arena&          a;
    uint32_t                sb_cnt, sn_cnt, hot_cnt = 0u;
    uint16_t                lcnt, vcnt, vmax_f      = 1u;
    size_t                  orig_cps, orig_sm;
    bool                    has_boundary = false;
    prim_graph*             dst          = nullptr;
    arena_vec<uint8_t>      keep, used_cp, cold_reads;
    arena_vec<uint32_t>     s2d_bb, s2d, hoisted, out_cs, out_span, out_loc, out_vf;
    arena_vec<uint16_t>     virt_of, vctor, vfcnt;
    arena_vec<slot_binding> sb_buf;
    cfg_dom_tree            dom;
    std::span<bitword_view> src_din{};

    ProjectCtx(const prim_graph& s, prim_graph* w) noexcept :
        src(s), wb(w), a(*s.arena), sb_cnt(uint32_t(s.blocks.size())),
        sn_cnt(uint32_t(s.nodes.size())), lcnt(s.local_count), vcnt(s.virt_count),
        orig_cps(w ? w->cutpoints.size() : 0u), orig_sm(w ? w->slot_map_bytes.size() : 0u), keep(a),
        used_cp(a), cold_reads(a), s2d_bb(a), s2d(a), hoisted(a), out_cs(a), out_span(a),
        out_loc(a), out_vf(a), virt_of(a), vctor(a), vfcnt(a), sb_buf(a), dom(a) {}

    /// Roll back write-back cutpoints on failure.
    prim_graph* rollback() noexcept {
        if (wb) {
            (void)wb->cutpoints.resize(orig_cps);
            (void)wb->slot_map_bytes.resize(orig_sm);
        }
        return nullptr;
    }

    /// Record mapping from projected node did back to source PC spc.
    [[nodiscard]] bool record_pc(uint32_t did, uint32_t spc) noexcept {
        if (dst->opt_to_resume_pc.size() < dst->nodes.size()
            && !dst->opt_to_resume_pc.resize(dst->nodes.size(), UINT32_MAX))
            return false;
        dst->opt_to_resume_pc[did] = spc;
        return true;
    }

    /// Emit node n into dst and bind source node sid -> did.
    [[nodiscard]] uint32_t emit_mapped(uint32_t sid, const prim_node& n, prim_loc loc) noexcept {
        const uint32_t did = dst->add_node(n, loc);
        if (did == UINT32_MAX || !record_pc(did, sid)) return UINT32_MAX;
        s2d[sid] = did;
        return did;
    }

    /// Map an already-projected SSA ID or hoist a non-param source constant into block 0.
    [[nodiscard]] uint32_t map_or_hoist(uint32_t u) noexcept {
        if (u >= sn_cnt) return UINT32_MAX;
        if (s2d[u] != UINT32_MAX) return s2d[u];
        const auto& sn = src.nodes[u];
        if (prim_op(sn.op) != prim_op::constant || const_kind(sn.subop) == const_kind::block_param)
            return UINT32_MAX;
        const uint32_t did = emit_mapped(u, sn, src.locs[u]);
        return (did != UINT32_MAX && hoisted.push_back(did)) ? did : UINT32_MAX;
    }

    /// Discover hot blocks reachable within sel and detect hot-to-cold boundaries.
    [[nodiscard]] bool select_blocks(std::span<const uint8_t> sel) noexcept {
        auto is_sel
            = [&](uint32_t b) noexcept { return sel.empty() || (b < sel.size() && sel[b]); };
        if (!is_sel(0u) || !keep.resize(sb_cnt, 0u) || !s2d_bb.resize(sb_cnt, UINT32_MAX))
            return false;
        if (sel.empty()) {
            for (uint32_t b = 0; b < sb_cnt; ++b) keep[b] = 1u;
        } else {
            arena_vec<uint32_t> stk(a);
            keep[0u] = 1u;
            if (!stk.push_back(0u)) return false;
            while (!stk.empty()) {
                const uint32_t b = stk[stk.size() - 1u];
                stk.pop_back();
                if (src.blocks[b].insts.empty()) return false;
                const bool ok = for_each_term_edge(src, b, [&](uint32_t s, uint8_t) noexcept {
                    if (s == PRIM_RETURN_BB) return true;
                    if (s >= sb_cnt) return false;
                    if (!is_sel(s)) {
                        has_boundary = true;
                        return true;
                    }
                    if (!keep[s]) {
                        keep[s] = 1u;
                        return stk.push_back(s);
                    }
                    return true;
                });
                if (!ok) return false;
            }
        }
        if (has_boundary && !wb) return false;
        for (uint32_t b = 0; b < sb_cnt; ++b)
            if (keep[b]) s2d_bb[b] = hot_cnt++;
        return true;
    }

    /// Clone hot blocks, instructions, events, rep_pairs, and used cutpoints into dst.
    [[nodiscard]] bool clone_hot() noexcept {
        void* mem = a.alloc_bytes(sizeof(prim_graph), alignof(prim_graph));
        if (!mem) return false;
        dst             = new (mem) prim_graph(a, lcnt);
        dst->virt_count = vcnt;
        if (!clone_vec(src.consts, dst->consts) || !clone_vec(src.const_reps, dst->const_reps)
            || !clone_vec(src.local_events, dst->local_events)
            || !dst->blocks.resize(hot_cnt, prim_block{}) || !s2d.resize(sn_cnt, UINT32_MAX)
            || !used_cp.resize(src.cutpoints.size(), 0u))
            return false;
        for (auto er : src.exc_ranges) {
            if (er.handler_bb_id < sb_cnt && keep[er.handler_bb_id]) {
                er.handler_bb_id = s2d_bb[er.handler_bb_id];
                if (!dst->exc_ranges.push_back(er)) return false;
            }
        }
        for (uint32_t sb = 0; sb < sb_cnt; ++sb) {
            if (!keep[sb]) continue;
            const uint32_t db = s2d_bb[sb];
            for (uint32_t pid : src.blocks[sb].params.span()) {
                if (pid >= sn_cnt) return false;
                prim_node pn        = src.nodes[pid];
                pn.aux_id           = uint16_t(db);
                const uint32_t dpid = emit_mapped(pid, pn, src.locs[pid]);
                if (dpid == UINT32_MAX || !dst->blocks[db].params.push(a, dpid)) return false;
            }
        }
        for (uint32_t sb = 0; sb < sb_cnt; ++sb) {
            if (!keep[sb]) continue;
            const auto& sbb = src.blocks[sb];
            auto&       dbb = dst->blocks[s2d_bb[sb]];
            dbb.ev_begin    = sbb.ev_begin;
            dbb.ev_end      = sbb.ev_end;
            dbb.flags       = sbb.flags;
            for (uint32_t sid : sbb.insts.span()) {
                if (sid >= sn_cnt) return false;
                prim_node  dn      = src.nodes[sid];
                bool       args_ok = true;
                const auto ex      = src.extra_args_of(dn, &args_ok);
                if (!args_ok) return false;
                if (!ex.empty()) {
                    const uint32_t off = dst->append_args(ex);
                    if (dst->oom()) return false;
                    const auto op = prim_op(dn.op);
                    (op == prim_op::alloc_virt || op == prim_op::stream_kernel ? dn.lhs : dn.rhs)
                        = off;
                }
                uint16_t cp_id = 0u;
                if (node_has_cutpoint(dn, cp_id) && cp_id < used_cp.size()) used_cp[cp_id] = 1u;
                const uint32_t did = emit_mapped(sid, dn, src.locs[sid]);
                if (did == UINT32_MAX || !dbb.insts.push(a, did)) return false;
            }
            for (uint32_t ei = sbb.ev_begin; ei < sbb.ev_end && ei < dst->local_events.size();
                 ++ei) {
                auto& ev = dst->local_events[ei];
                if (ev.at_prim_pc < sn_cnt && s2d[ev.at_prim_pc] != UINT32_MAX)
                    ev.at_prim_pc = s2d[ev.at_prim_pc];
                if (ev.ssa_val_id < sn_cnt) {
                    const uint32_t mv = map_or_hoist(ev.ssa_val_id);
                    if (mv != UINT32_MAX) ev.ssa_val_id = mv;
                }
            }
        }
        bool bad = false;
        for (uint32_t db = 0; db < hot_cnt; ++db)
            for (uint32_t did : dst->blocks[db].insts.span())
                remap_node_operands(*dst, dst->nodes[did], [&](uint32_t& v) noexcept {
                    const uint32_t mv = map_or_hoist(v);
                    if (mv == UINT32_MAX)
                        bad = true;
                    else
                        v = mv;
                });
        if (bad) return false;
        for (const auto& rp : src.rep_pairs)
            if (rp.boxed_id < sn_cnt && rp.unboxed_id < sn_cnt && s2d[rp.boxed_id] != UINT32_MAX
                && s2d[rp.unboxed_id] != UINT32_MAX
                && !dst->rep_pairs.push_back({s2d[rp.boxed_id], s2d[rp.unboxed_id]}))
                return false;
        if (!clone_vec(src.cutpoints, dst->cutpoints)) return false;
        for (size_t ci = 0; ci < dst->cutpoints.size(); ++ci) {
            auto& cp = dst->cutpoints[ci];
            if (!used_cp[ci]) {
                cp.slot_count = cp.slot_map_offset = cp.virt_obj_count = 0u;
                cp.virt_plans                                          = nullptr;
                continue;
            }
            if (cp.slot_count == 0u) continue;
            if (!decode_cp_slots(src, cp, sb_buf)) return false;
            for (auto& b : sb_buf) {
                b.ssa_val_id = map_or_hoist(b.ssa_val_id);
                if (b.ssa_val_id == UINT32_MAX) return false;
            }
            cp.slot_map_offset = encode_slot_map(*dst, sb_buf.span());
            if (dst->oom()) return false;
        }
        return true;
    }

    /// Compute active masks, backward SSA demand, and local/virt-field state across boundaries.
    [[nodiscard]] bool analyze_boundary() noexcept {
        if (!has_boundary) return true;
        src_din = a.alloc_array<bitword_view>(sb_cnt);
        if (!dom.build(src) || !out_cs.resize(sb_cnt, 0u) || !out_span.resize(sb_cnt, 0u)
            || !virt_of.resize(sn_cnt, UINT16_MAX) || (lcnt > 0u && !cold_reads.resize(lcnt, 0u)))
            return false;
        if (vcnt > 0u) {
            if (!vctor.resize(vcnt, 0u) || !vfcnt.resize(vcnt, 0u)) return false;
            for (uint32_t i = 0; i < sn_cnt; ++i) {
                const auto& n = src.nodes[i];
                if (prim_op(n.op) == prim_op::alloc_virt && n.rhs < vcnt) {
                    const auto vid = uint16_t(n.rhs);
                    virt_of[i]     = vid;
                    vctor[vid]     = n.aux_id;
                    vfcnt[vid]     = std::max(vfcnt[vid], n.extra_u16);
                    vmax_f         = std::max(vmax_f, n.extra_u16);
                }
            }
            propagate_virt_origins_fixpoint(
                src, dom.rpo.span(), dom.reachable.span(), virt_of.span()
            );
        }
        for (uint32_t b = 0; lcnt > 0u && b < sb_cnt; ++b) {
            if (keep[b]) continue;
            const auto& bb = src.blocks[b];
            for (uint32_t ei = bb.ev_begin; ei < bb.ev_end && ei < src.local_events.size(); ++ei) {
                const auto& ev = src.local_events[ei];
                if (ev.slot_idx < lcnt && ev.op != local_op::store) cold_reads[ev.slot_idx] = 1u;
            }
        }

        arena_vec<uint8_t>  vis(a), tok_cs(a), tok_sp(a);
        arena_vec<uint32_t> in_cs(a), in_span(a);
        if (!vis.resize(sb_cnt, 0u) || !in_cs.resize(sb_cnt, 0u) || !in_span.resize(sb_cnt, 0u)
            || !tok_cs.resize(sn_cnt, UINT8_MAX) || !tok_sp.resize(sn_cnt, UINT8_MAX))
            return false;
        auto meet_tok = [&](const arena_vec<uint8_t>& tok, uint32_t b, uint32_t p) noexcept {
            uint8_t common = UINT8_MAX;
            bool    first  = true;
            for (const cfg_edge& e : dom.preds_of(b)) {
                const auto& ea = src.blocks[e.pred_bb].edge_args[e.branch_arm];
                if (p >= ea.size || ea.data[p] >= sn_cnt) return UINT8_MAX;
                const uint32_t aid = ea.data[p];
                if (aid == src.blocks[b].params.data[p]) continue;
                if (tok[aid] == UINT8_MAX || (!first && tok[aid] != common)) return UINT8_MAX;
                common = tok[aid];
                first  = false;
            }
            return first ? UINT8_MAX : common;
        };
        vis[0u]       = 1u;
        bool conflict = false;
        for (bool chg = true; chg && !conflict;) {
            chg = false;
            for (uint32_t b : dom.rpo) {
                if (!vis[b] || src.blocks[b].insts.empty()) continue;
                const auto& bb = src.blocks[b];
                for (uint32_t p = 0; b > 0u && p < bb.params.size; ++p) {
                    const uint32_t pid = bb.params.data[p];
                    const uint8_t  ncs = meet_tok(tok_cs, b, p), nsp = meet_tok(tok_sp, b, p);
                    if (tok_cs[pid] != ncs) {
                        tok_cs[pid] = ncs;
                        chg         = true;
                    }
                    if (tok_sp[pid] != nsp) {
                        tok_sp[pid] = nsp;
                        chg         = true;
                    }
                }
                uint32_t cm = in_cs[b], sm = in_span[b];
                for (uint32_t id : bb.insts.span()) {
                    const auto& n  = src.nodes[id];
                    const auto  op = prim_op(n.op);
                    if (op == prim_op::critical_enter && n.aux_id < 16u) {
                        cm |= 1u << n.aux_id;
                        tok_cs[id] = uint8_t(n.aux_id);
                    } else if (
                        op == prim_op::critical_exit && n.lhs < sn_cnt && tok_cs[n.lhs] < 16u
                    ) {
                        cm &= ~(1u << tok_cs[n.lhs]);
                    } else if (op == prim_op::span_acquire && n.subop < V16_MAX_STREAMS) {
                        sm |= 1u << n.subop;
                        tok_sp[id] = n.subop;
                    } else if (
                        op == prim_op::span_release && n.lhs < sn_cnt
                        && tok_sp[n.lhs] < V16_MAX_STREAMS
                    ) {
                        sm &= ~(1u << tok_sp[n.lhs]);
                    } else if (op == prim_op::borrow_pin && n.lhs < sn_cnt) {
                        tok_cs[id] = tok_cs[n.lhs];
                        tok_sp[id] = tok_sp[n.lhs];
                    } else if (op == prim_op::select && n.lhs < sn_cnt && n.rhs < sn_cnt) {
                        tok_cs[id] = tok_cs[n.lhs] == tok_cs[n.rhs] ? tok_cs[n.lhs] : UINT8_MAX;
                        tok_sp[id] = tok_sp[n.lhs] == tok_sp[n.rhs] ? tok_sp[n.lhs] : UINT8_MAX;
                    }
                }
                out_cs[b]   = cm;
                out_span[b] = sm;
                (void)for_each_term_edge(src, b, [&](uint32_t s, uint8_t) noexcept {
                    if (s == PRIM_RETURN_BB || s >= sb_cnt) return true;
                    if (!vis[s]) {
                        vis[s]     = 1u;
                        in_cs[s]   = cm;
                        in_span[s] = sm;
                        chg        = true;
                    } else if (in_cs[s] != cm || in_span[s] != sm) {
                        conflict = true;
                        return false;
                    }
                    return true;
                });
            }
        }
        if (conflict) return false;

        auto dblocks = a.alloc_array<demand_block_desc>(sb_cnt);
        auto sa      = alloc_bitwords(a, sn_cnt);
        auto sb_w    = alloc_bitwords(a, sn_cnt);
        if (src.oom()) return false;
        for (uint32_t b = 0; b < sb_cnt; ++b) {
            src_din[b]                     = alloc_bitwords(a, sn_cnt);
            const auto&                 bb = src.blocks[b];
            arena_vec<uint32_t>         nu(a), ru(a);
            arena_vec<demand_edge_desc> de(a);
            for (uint32_t id : bb.insts.span()) {
                for_each_node_use(src, src.nodes[id], [&](uint32_t u) { (void)nu.push_back(u); });
                uint16_t cp_id = 0u;
                if (node_has_cutpoint(src.nodes[id], cp_id) && cp_id < src.cutpoints.size()
                    && decode_cp_slots(src, src.cutpoints[cp_id], sb_buf))
                    for (const auto& it : sb_buf) (void)ru.push_back(it.ssa_val_id);
                const uint32_t bc = src.locs[id].bc_offset;
                for (const exc_range& er : src.exc_ranges)
                    if (er.start_bc_offset <= bc && bc < er.end_bc_offset
                        && er.handler_bb_id < sb_cnt) {
                        if (!src.blocks[er.handler_bb_id].params.empty()) return false;
                        (void)de.push_back({er.handler_bb_id, {}, {}});
                    }
            }
            for (uint32_t ei = bb.ev_begin; ei < bb.ev_end && ei < src.local_events.size(); ++ei) {
                const auto& ev = src.local_events[ei];
                if (ev.op == local_op::store && ev.ssa_val_id < sn_cnt)
                    (void)ru.push_back(ev.ssa_val_id);
            }
            (void)for_each_term_edge(src, b, [&](uint32_t s, uint8_t arm) noexcept {
                if (s == PRIM_RETURN_BB) {
                    for (uint32_t u : bb.edge_args[arm].span()) (void)nu.push_back(u);
                } else if (s < sb_cnt && bb.edge_args[arm].size == src.blocks[s].params.size) {
                    (void)de.push_back({s, bb.edge_args[arm].span(), {}});
                }
                return true;
            });
            dblocks[b] = {
                bb.params.span(), bb.insts.span(), dup_span(a, nu), dup_span(a, ru), dup_span(a, de)
            };
        }
        if (a.oom() || !propagate_edge_demand(dblocks, src_din, sa, sb_w)) return false;

        const size_t        ltot = size_t(sb_cnt) * lcnt, vstr = size_t(vcnt) * vmax_f;
        arena_vec<uint32_t> eloc(a), cloc(a), cvf(a);
        if ((lcnt > 0u
             && (!eloc.resize(lcnt, K_LATTICE_BOT) || !out_loc.resize(ltot, K_LATTICE_TOP)
                 || !cloc.resize(lcnt, K_LATTICE_BOT)))
            || (vcnt > 0u
                && (!out_vf.resize(size_t(sb_cnt) * vstr, K_LATTICE_TOP)
                    || !cvf.resize(vstr, K_LATTICE_BOT))))
            return false;
        if (lcnt > 0u) {
            const auto&        bb0 = src.blocks[0u];
            arena_vec<uint8_t> claimed(a);
            if (!claimed.resize(bb0.params.size, 0u)) return false;
            for (const auto& ev : src.local_events) {
                if ((ev.op != local_op::load && ev.op != local_op::load_and_clear)
                    || ev.slot_idx >= lcnt || ev.ssa_val_id >= sn_cnt)
                    continue;
                const uint32_t lhs = src.nodes[ev.ssa_val_id].lhs;
                for (uint32_t p = 0; p < bb0.params.size; ++p)
                    if (bb0.params.data[p] == lhs && eloc[ev.slot_idx] == K_LATTICE_BOT) {
                        eloc[ev.slot_idx] = lhs;
                        claimed[p]        = 1u;
                    }
            }
            for (uint32_t p = 0; p < bb0.params.size && p < lcnt; ++p)
                if (!claimed[p] && eloc[p] == K_LATTICE_BOT) eloc[p] = bb0.params.data[p];
        }
        for (bool chg = (lcnt > 0u || vcnt > 0u); chg;) {
            chg = false;
            for (uint32_t b : dom.rpo) {
                const auto& bb    = src.blocks[b];
                const auto  preds = dom.preds_of(b);
                for (uint16_t k = 0; k < lcnt; ++k) cloc[k] = b == 0u ? eloc[k] : K_LATTICE_TOP;
                for (size_t k = 0; k < vstr; ++k) cvf[k] = b == 0u ? K_LATTICE_BOT : K_LATTICE_TOP;
                for (const cfg_edge& e : (b > 0u ? preds : std::span<const cfg_edge>{})) {
                    for (uint16_t k = 0; k < lcnt; ++k)
                        cloc[k] = meet_lattice_val(cloc[k], out_loc[size_t(e.pred_bb) * lcnt + k]);
                    for (size_t k = 0; k < vstr; ++k)
                        cvf[k] = meet_lattice_val(cvf[k], out_vf[size_t(e.pred_bb) * vstr + k]);
                }
                for (uint16_t k = 0; b > 0u && !preds.empty() && k < lcnt; ++k) {
                    if (cloc[k] != K_LATTICE_BOT) continue;
                    for (uint32_t p = 0; p < bb.params.size; ++p) {
                        const uint32_t pid   = bb.params.data[p];
                        bool           match = true, seen = false;
                        for (const cfg_edge& e : preds) {
                            const uint32_t pv = out_loc[size_t(e.pred_bb) * lcnt + k];
                            if (pv == K_LATTICE_TOP) continue;
                            const auto& ea = src.blocks[e.pred_bb].edge_args[e.branch_arm];
                            if (p >= ea.size || (ea.data[p] != pv && ea.data[p] != pid)) {
                                match = false;
                                break;
                            }
                            seen = true;
                        }
                        if (match && seen) {
                            cloc[k] = pid;
                            break;
                        }
                    }
                }
                for (uint32_t ei = bb.ev_begin;
                     lcnt > 0u && ei < bb.ev_end && ei < src.local_events.size();
                     ++ei) {
                    const auto& ev = src.local_events[ei];
                    if (ev.slot_idx >= lcnt) continue;
                    if (ev.op == local_op::store)
                        cloc[ev.slot_idx] = ev.ssa_val_id;
                    else if (ev.op == local_op::del || ev.op == local_op::load_and_clear)
                        cloc[ev.slot_idx] = K_LATTICE_BOT;
                    else if (
                        ev.op == local_op::load && cloc[ev.slot_idx] >= sn_cnt
                        && ev.ssa_val_id < sn_cnt && src.nodes[ev.ssa_val_id].lhs < sn_cnt
                    )
                        cloc[ev.slot_idx] = src.nodes[ev.ssa_val_id].lhs;
                }
                for (uint32_t id : (vcnt > 0u ? bb.insts.span() : std::span<const uint32_t>{})) {
                    const auto& n  = src.nodes[id];
                    const auto  op = prim_op(n.op);
                    if (op == prim_op::alloc_virt && n.rhs < vcnt) {
                        const auto args = src.extra_args_of(n);
                        for (uint16_t f = 0; f < vmax_f; ++f)
                            cvf[size_t(n.rhs) * vmax_f + f]
                                = f < args.size() ? args[f] : K_LATTICE_BOT;
                    } else if (
                        op == prim_op::store_field && n.lhs < sn_cnt && virt_of[n.lhs] != UINT16_MAX
                    ) {
                        const uint16_t vid = virt_of[n.lhs];
                        if (n.aux_id < vfcnt[vid])
                            cvf[size_t(vid) * vmax_f + n.aux_id] = src.stored_val_id(n);
                    }
                }
                for (uint16_t k = 0; k < lcnt; ++k) {
                    auto& slot = out_loc[size_t(b) * lcnt + k];
                    if (slot != cloc[k]) {
                        slot = cloc[k];
                        chg  = true;
                    }
                }
                for (size_t k = 0; k < vstr; ++k) {
                    auto& slot = out_vf[size_t(b) * vstr + k];
                    if (slot != cvf[k]) {
                        slot = cvf[k];
                        chg  = true;
                    }
                }
            }
        }
        return true;
    }

    /// Synthesize a cold deopt_continue block and dual cutpoint descriptors for edge (sb, arm).
    [[nodiscard]] bool emit_cold_deopt(
        uint32_t sb, uint8_t arm, uint32_t src_succ, uint32_t src_tid, uint16_t& out_bb
    ) noexcept {
        const auto& sbb = src.blocks[sb];
        const auto& ubb = src.blocks[src_succ];
        if (ubb.insts.empty() || !wb || dst->cutpoints.size() != wb->cutpoints.size()
            || dst->cutpoints.size() >= UINT16_MAX)
            return false;
        const auto eargs   = sbb.edge_args[arm].span();
        const auto tparams = ubb.params.span();
        if (tparams.size() != eargs.size()) return false;

        arena_vec<slot_binding>  dbinds(a), wbinds(a);
        arena_vec<virt_obj_plan> vplans(a);
        uint32_t                 nslot     = lcnt;
        uint64_t                 vmask     = 0ULL;
        auto                     push_pair = [&](uint32_t dv, uint32_t wv, uint16_t s, val_rep r) {
            return dbinds.push_back({dv, s, r}) && wbinds.push_back({wv, s, r});
        };

        for (uint16_t k = 0; k < lcnt; ++k) {
            uint32_t slv = out_loc[size_t(sb) * lcnt + k];
            if (slv >= sn_cnt) {
                for (uint32_t ei = ubb.ev_begin; ei < ubb.ev_end && ei < src.local_events.size();
                     ++ei) {
                    const auto& ev = src.local_events[ei];
                    if (ev.slot_idx != k) continue;
                    if ((ev.op == local_op::load || ev.op == local_op::load_and_clear)
                        && ev.ssa_val_id < sn_cnt) {
                        const uint32_t lhs = src.nodes[ev.ssa_val_id].lhs;
                        for (size_t p = 0; p < tparams.size(); ++p)
                            if (tparams[p] == lhs) slv = eargs[p];
                        if (slv >= sn_cnt && lhs < sn_cnt) slv = lhs;
                    }
                    break;
                }
            }
            if (slv >= sn_cnt) continue;
            const auto& ln = src.nodes[slv];
            if (prim_op(ln.op) == prim_op::constant && const_kind(ln.subop) == const_kind::unbound)
                continue;
            if (virt_of[slv] != UINT16_MAX) {
                if (cold_reads[k]) return false;
                continue;
            }
            const uint32_t dslv = map_or_hoist(slv);
            if (dslv != UINT32_MAX && ln.rep != val_rep::exact_acc
                && !push_pair(dslv, slv, k, ln.rep))
                return false;
        }

        for (size_t p = 0; p < tparams.size(); ++p) {
            const uint32_t spid = tparams[p], said = eargs[p];
            if (spid >= sn_cnt || said >= sn_cnt || virt_of[said] != UINT16_MAX
                || src.nodes[spid].rep == val_rep::exact_acc || nslot >= V16_MAX_LOCALS)
                return false;
            const uint32_t daid = map_or_hoist(said);
            if (daid == UINT32_MAX
                || !push_pair(daid, spid, uint16_t(nslot++), src.nodes[spid].rep))
                return false;
        }

        bool live_ok = true;
        src_din[src_succ].for_each_set_bit([&](uint32_t sv) noexcept {
            if (!live_ok || sv >= sn_cnt) return;
            for (uint32_t tp : tparams)
                if (tp == sv) return;
            const auto& sn  = src.nodes[sv];
            const auto  sop = prim_op(sn.op);
            if (sop == prim_op::constant && const_kind(sn.subop) != const_kind::block_param) return;
            if (virt_of[sv] != UINT16_MAX) {
                const uint16_t vid = virt_of[sv];
                if ((sop != prim_op::alloc_virt && sop != prim_op::borrow_pin) || vid >= vcnt
                    || vid >= 64u) {
                    live_ok = false;
                    return;
                }
                if (vmask & (1ULL << vid)) return;
                vmask |= 1ULL << vid;
                const uint16_t fcnt = vfcnt[vid];
                if (fcnt > 0u && nslot < V16_HOT_SLOTS && nslot + fcnt > V16_HOT_SLOTS)
                    nslot = V16_HOT_SLOTS;
                if (nslot + fcnt > V16_MAX_LOCALS) {
                    live_ok = false;
                    return;
                }
                const auto fstart = uint16_t(nslot);
                nslot += fcnt;
                const size_t base = (size_t(sb) * vcnt + vid) * vmax_f;
                for (uint16_t f = 0; f < fcnt; ++f) {
                    const uint32_t sfv = out_vf[base + f];
                    const uint32_t dfv = sfv < sn_cnt ? map_or_hoist(sfv) : UINT32_MAX;
                    if (dfv == UINT32_MAX || src.nodes[sfv].rep == val_rep::exact_acc
                        || !push_pair(dfv, sfv, uint16_t(fstart + f), src.nodes[sfv].rep)) {
                        live_ok = false;
                        return;
                    }
                }
                if (!vplans.push_back({vid, vctor[vid], fstart, fcnt})) live_ok = false;
                return;
            }
            const uint32_t dsv = map_or_hoist(sv);
            if (dsv == UINT32_MAX || sn.rep == val_rep::exact_acc || nslot >= V16_MAX_LOCALS
                || !push_pair(dsv, sv, uint16_t(nslot++), sn.rep))
                live_ok = false;
        });
        if (!live_ok || dbinds.size() > UINT16_MAX) return false;

        const auto     cp_id = uint16_t(dst->cutpoints.size());
        const uint32_t rpc   = ubb.insts.data[0];
        const prim_loc rloc  = rpc < src.locs.size() ? src.locs[rpc] : prim_loc{0u, V16_NO_LINE};
        const auto     vps   = dup_span(a, vplans);
        if (!vplans.empty() && vps.empty()) return false;

        cutpoint_desc base{};
        base.cutpoint_id      = cp_id;
        base.resume_prim_pc   = rpc;
        base.resume_ev_idx    = ubb.ev_begin;
        base.bc_offset        = rloc.bc_offset;
        base.active_cs_mask   = out_cs[sb];
        base.active_span_mask = out_span[sb];
        base.virt_obj_count   = uint16_t(vplans.size());
        base.slot_count       = uint16_t(dbinds.size());
        base.virt_plans       = vps.empty() ? nullptr : vps.data();

        cutpoint_desc dcp   = base;
        cutpoint_desc wcp   = base;
        dcp.slot_map_offset = dbinds.empty() ? 0u : encode_slot_map(*dst, dbinds.span());
        wcp.slot_map_offset = wbinds.empty() ? 0u : encode_slot_map(*wb, wbinds.span());
        if (dst->oom() || wb->oom() || !dst->cutpoints.push_back(dcp)
            || !wb->cutpoints.push_back(wcp))
            return false;

        const auto dbb = uint32_t(dst->blocks.size());
        if (!dst->ensure_block(dbb)) return false;
        auto& blk    = dst->blocks[dbb];
        blk.ev_begin = blk.ev_end = uint32_t(dst->local_events.size());
        if (!blk.in_edges.push(a, cfg_edge{s2d_bb[sb], arm})) return false;

        prim_node dcn{};
        dcn.op             = uint8_t(prim_op::deopt_continue);
        dcn.rep            = val_rep::void_;
        dcn.subop          = V16_FAULT_NONE;
        dcn.aux_id         = cp_id;
        const uint32_t did = dst->emit_inst(dbb, dcn, rloc);
        if (did == UINT32_MAX || !record_pc(did, src_tid)) return false;
        out_bb = uint16_t(dbb);
        return true;
    }

    /// Wire all outgoing hot and boundary terminator edges and prepend hoisted constants.
    [[nodiscard]] prim_graph* wire_cfg() noexcept {
        for (uint32_t sb = 0; sb < sb_cnt; ++sb) {
            if (!keep[sb]) continue;
            const uint32_t db   = s2d_bb[sb];
            const auto&    sbb  = src.blocks[sb];
            const uint32_t stid = sbb.insts.data[sbb.insts.size - 1u];
            const uint32_t dtid = dst->blocks[db].insts.data[dst->blocks[db].insts.size - 1u];
            const auto     top  = prim_op(dst->nodes[dtid].op);

            auto copy_args = [&](uint8_t arm) noexcept {
                for (uint32_t u : sbb.edge_args[arm].span()) {
                    const uint32_t mv = map_or_hoist(u);
                    if (mv == UINT32_MAX || !dst->blocks[db].edge_args[arm].push(a, mv))
                        return false;
                }
                return true;
            };
            auto wire_arm = [&](uint8_t arm, uint32_t ssucc, uint16_t& out_bb) noexcept {
                if (ssucc == PRIM_RETURN_BB) {
                    out_bb = PRIM_RETURN_BB;
                    return copy_args(arm);
                }
                if (ssucc >= sb_cnt) return false;
                if (!keep[ssucc]) return emit_cold_deopt(sb, arm, ssucc, stid, out_bb);
                const uint32_t dsucc = s2d_bb[ssucc];
                out_bb               = uint16_t(dsucc);
                return copy_args(arm) && dst->blocks[dsucc].in_edges.push(a, cfg_edge{db, arm});
            };

            const auto& sterm = src.nodes[stid];
            uint16_t    d0 = 0u, d1 = 0u;
            if (top == prim_op::region_jump) {
                if (!wire_arm(0u, sterm.aux_id, d0)) return rollback();
                dst->nodes[dtid].aux_id = d0;
            } else if (top == prim_op::region_branch) {
                if (!wire_arm(0u, sterm.aux_id, d0) || !wire_arm(1u, sterm.extra_u16, d1))
                    return rollback();
                dst->nodes[dtid].aux_id    = d0;
                dst->nodes[dtid].extra_u16 = d1;
            }
        }
        if (!hoisted.empty()) {
            auto&          b0  = dst->blocks[0u].insts;
            const uint32_t old = b0.size, hn = uint32_t(hoisted.size());
            for (uint32_t i = 0; i < hn; ++i)
                if (!b0.push(a, 0u)) return rollback();
            for (uint32_t i = old; i > 0u; --i) b0.data[i - 1u + hn] = b0.data[i - 1u];
            for (uint32_t i = 0; i < hn; ++i) b0.data[i] = hoisted[i];
        }
        return dst->oom() ? rollback() : dst;
    }
};

struct SimplifyCtx {
    prim_graph&             g;
    compile_arena&          arena;
    payload_subst_table     subst;
    arena_vec<uint32_t>     lits;
    arena_vec<uint8_t>      killed;
    arena_vec<slot_binding> sb_buf;
    compile_metrics*        metrics;

    SimplifyCtx(prim_graph& gr, compile_metrics* m, uint32_t cap) noexcept :
        g(gr), arena(*gr.arena), subst(payload_subst_table::create(arena, cap)), lits(arena),
        killed(arena), sb_buf(arena), metrics(m) {}

    [[nodiscard]] bool init(uint32_t cap) noexcept {
        return subst.next.size() >= cap && lits.resize(cap, UINT32_MAX) && killed.resize(cap, 0u);
    }
    [[nodiscard]] uint32_t cst(uint32_t id) const noexcept {
        return id < lits.size() ? lits[id] : UINT32_MAX;
    }
    [[nodiscard]] bool record(uint32_t id, uint32_t cidx) noexcept {
        if (id >= lits.size() && !lits.resize(id + 64u, UINT32_MAX)) return false;
        lits[id] = cidx;
        return true;
    }
    [[nodiscard]] bool mark_dead(uint32_t id, uint8_t kind = 1u) noexcept {
        if (id >= killed.size() && !killed.resize(id + 64u, 0u)) return false;
        killed[id] = kind;
        return true;
    }
    [[nodiscard]] bool is_int(uint32_t id, int64_t val) const noexcept {
        if (id >= g.nodes.size() || !is_scalar_rep(g.nodes[id].rep) || is_fp_rep(g.nodes[id].rep))
            return false;
        const uint32_t c = cst(id);
        return c != UINT32_MAX && g.consts[c].i64 == val;
    }
    [[nodiscard]] bool replace(uint32_t id, uint32_t to) noexcept {
        const uint32_t f = subst.lookup(id), t = subst.lookup(to);
        return (f == t || subst.record_redirect(f, t)) && mark_dead(id);
    }

    /// Fold constant expressions, algebraic identities, reflexive compares, and box/unbox pairs.
    [[nodiscard]] bool fold(uint32_t id, const prim_node& n) noexcept {
        using enum prim_op;
        val_slot slot{};
        val_rep  rep = val_rep::void_;
        if (try_eval_scalar(g, n, lits, slot, rep)) {
            const uint32_t cid = emit_const(g, 0u, rep, slot, g.locs[id]);
            return cid != UINT32_MAX && record(cid, g.nodes[cid].lhs) && replace(id, cid);
        }
        const auto op = prim_op(n.op);
        if (op == binary && is_scalar_rep(n.rep) && !is_fp_rep(n.rep)) {
            const auto k    = binary_kind(n.subop);
            uint32_t   repl = UINT32_MAX;
            if (k == binary_kind::add)
                repl = is_int(n.rhs, 0) ? n.lhs : (is_int(n.lhs, 0) ? n.rhs : repl);
            else if (k == binary_kind::sub || k == binary_kind::bit_or || k == binary_kind::bit_xor)
                repl = is_int(n.rhs, 0) ? n.lhs : repl;
            else if (k == binary_kind::mul)
                repl = is_int(n.rhs, 1) ? n.lhs : (is_int(n.lhs, 1) ? n.rhs : repl);
            if (repl != UINT32_MAX) return replace(id, repl);
        }
        if (op == compare && n.lhs == n.rhs) {
            const auto ir   = val_rep(n.policy);
            const auto p    = cmp_pred(n.subop);
            const bool refl = p == cmp_pred::eq || p == cmp_pred::le || p == cmp_pred::ge
                              || p == cmp_pred::ule || p == cmp_pred::uge;
            const bool irr  = p == cmp_pred::ne || p == cmp_pred::lt || p == cmp_pred::gt
                              || p == cmp_pred::ult || p == cmp_pred::ugt;
            if (is_scalar_rep(ir) && !is_fp_rep(ir) && (refl || irr)) {
                const uint32_t cid = emit_const(g, 0u, val_rep::bool_, {.u64 = refl}, g.locs[id]);
                return cid != UINT32_MAX && record(cid, g.nodes[cid].lhs) && replace(id, cid);
            }
        }
        if (op == select) {
            const uint32_t c = cst(unpack_node_aux_u32(n));
            if (c != UINT32_MAX) return replace(id, (g.consts[c].u64 & 1ULL) ? n.lhs : n.rhs);
            if (n.lhs == n.rhs) return replace(id, n.lhs);
        }
        if (op == unbox && n.lhs < g.nodes.size()) {
            const auto& s = g.nodes[n.lhs];
            if (prim_op(s.op) == box && val_rep(s.policy) == n.rep)
                return replace(id, subst.lookup(s.lhs));
        }
        if (op == guard_pred) {
            const uint32_t c = cst(n.lhs);
            if (c != UINT32_MAX && (g.consts[c].u64 & 1ULL)) return mark_dead(id);
        }
        return true;
    }

    /// Hoist loop-invariant guard_epoch checks out of effect-free loop headers.
    [[nodiscard]] bool licm() noexcept {
        arena_vec<uint32_t> def(arena);
        if (!def.resize(g.nodes.size(), 0u)) return false;
        for (uint32_t b = 0; b < g.blocks.size(); ++b) {
            for (uint32_t id : g.blocks[b].params.span()) def[id] = b;
            for (uint32_t id : g.blocks[b].insts.span()) def[id] = b;
        }
        for (uint32_t b = 1; b < g.blocks.size(); ++b) {
            auto& hdr = g.blocks[b];
            if ((hdr.flags & PRIM_BB_LOOP_HDR) == 0u) continue;
            uint32_t pre = UINT32_MAX, ext = 0u;
            for (const cfg_edge& e : hdr.in_edges.span())
                if (e.pred_bb < b) {
                    pre = e.pred_bb;
                    ++ext;
                }
            if (ext != 1u || pre == UINT32_MAX || g.blocks[pre].insts.empty()) continue;
            auto& pred = g.blocks[pre];
            if (prim_op(g.nodes[pred.insts.data[pred.insts.size - 1u]].op) != prim_op::region_jump)
                continue;
            bool eff = false;
            for (uint32_t id : pred.insts.span())
                eff |= op_default_has_effect(prim_op(g.nodes[id].op));
            if (eff) continue;

            for (uint32_t i = 0; i < hdr.insts.size; ++i) {
                const uint32_t id = hdr.insts.data[i];
                if (id < killed.size() && killed[id]) continue;
                const auto& n = g.nodes[id];
                if (op_default_has_effect(prim_op(n.op))) break;
                if (prim_op(n.op) == prim_op::guard_epoch && def[n.lhs] <= pre
                    && (!guard_epoch_has_ssa_rhs(n) || def[n.rhs] <= pre)) {
                    const uint32_t term                   = pred.insts.data[pred.insts.size - 1u];
                    pred.insts.data[pred.insts.size - 1u] = id;
                    if (!pred.insts.push(arena, term) || !mark_dead(id, 2u)) return false;
                    if (metrics) ++metrics->guards_hoisted_licm;
                }
            }
            compact_block_insts(g, hdr, [&](uint32_t id) noexcept {
                if (id >= killed.size() || !killed[id]) return false;
                if (killed[id] == 2u) killed[id] = 0u;
                return true;
            });
        }
        return true;
    }

    /// Compact folded instructions and sweep backwards to remove zero-use pure instructions.
    [[nodiscard]] bool compact_and_dce() noexcept {
        for (auto& bb : g.blocks)
            compact_block_insts(g, bb, [&](uint32_t id) {
                return id < killed.size() && killed[id] == 1u;
            });
        if (g.oom()) return false;

        arena_vec<uint32_t> uses(arena);
        if (!uses.resize(g.nodes.size(), 0u)) return false;
        auto bump = [&](uint32_t id) noexcept {
            if (id < uses.size()) ++uses[id];
        };
        for (const auto& bb : g.blocks) {
            for (uint32_t id : bb.insts.span()) for_each_node_use(g, g.nodes[id], bump);
            for (const auto& ea : bb.edge_args)
                for (uint32_t id : ea.span()) bump(id);
        }
        for (const auto& ev : g.local_events)
            if (ev.op == local_op::store) bump(ev.ssa_val_id);
        for (const auto& cp : g.cutpoints)
            if (decode_cp_slots(g, cp, sb_buf))
                for (const auto& b : sb_buf) bump(b.ssa_val_id);

        size_t total = 0u;
        for (size_t b = g.blocks.size(); b-- > 0u;) {
            auto& bb = g.blocks[b];
            for (uint32_t i = bb.insts.size; i-- > 0u;) {
                const uint32_t id = bb.insts.data[i];
                if (uses[id] != 0u || !node_is_pure_removable(g.nodes[id])) continue;
                for_each_node_use(g, g.nodes[id], [&](uint32_t u) {
                    if (u < uses.size() && uses[u]) --uses[u];
                });
                bb.insts.erase_at(i);
            }
            total += bb.insts.size;
        }
        if (metrics) metrics->prim_nodes_final = uint16_t(std::min<size_t>(total, UINT16_MAX));
        return !g.oom();
    }

    /// Count surviving guard_pred/guard_epoch nodes inside natural backedge loops.
    [[nodiscard]] bool count_guards_in_loop() noexcept {
        if (!metrics) return true;
        cfg_dom_tree dom(arena);
        if (!dom.build(g)) return false;
        const size_t        nbb = g.blocks.size();
        arena_vec<uint8_t>  in_loop(arena);
        arena_vec<uint32_t> seen(arena), stack(arena);
        if (!in_loop.resize_zeroed(nbb) || !seen.resize_zeroed(nbb)) return false;
        uint32_t stamp = 0u;
        for (uint32_t u : dom.rpo) {
            const bool ok = for_each_term_edge(g, u, [&](uint32_t h, uint8_t) noexcept {
                if (h == PRIM_RETURN_BB || h >= nbb || !dom.dominates(h, u)) return true;
                ++stamp;
                seen[h]    = stamp;
                in_loop[h] = 1u;
                if (u != h && seen[u] != stamp) {
                    seen[u]    = stamp;
                    in_loop[u] = 1u;
                    if (!stack.push_back(u)) return false;
                    while (!stack.empty()) {
                        const uint32_t cur = stack[stack.size() - 1u];
                        stack.pop_back();
                        for (const cfg_edge& e : dom.preds_of(cur)) {
                            const uint32_t p = e.pred_bb;
                            if (p < nbb && seen[p] != stamp) {
                                seen[p]    = stamp;
                                in_loop[p] = 1u;
                                if (!stack.push_back(p)) return false;
                            }
                        }
                    }
                }
                return true;
            });
            if (!ok) return false;
        }
        size_t count = 0u;
        for (uint32_t b = 0; b < nbb; ++b) {
            if (!in_loop[b]) continue;
            for (uint32_t id : g.blocks[b].insts.span()) {
                const auto op = prim_op(g.nodes[id].op);
                if (op == prim_op::guard_pred || op == prim_op::guard_epoch) ++count;
            }
        }
        metrics->guards_in_loop = uint16_t(std::min<size_t>(count, UINT16_MAX));
        return !arena.oom();
    }

    /// Run constant folding, local guard deduplication, substitution, LICM, and DCE.
    [[nodiscard]] bool run() noexcept {
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& n = g.nodes[i];
            if (prim_op(n.op) == prim_op::constant && const_kind(n.subop) == const_kind::literal
                && !record(uint32_t(i), n.lhs))
                return false;
        }
        for (uint32_t b = 0; b < g.blocks.size(); ++b) {
            arena_vec<uint32_t> seen(arena);
            const uint32_t      cnt = g.blocks[b].insts.size;
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t id = g.blocks[b].insts.data[i];
                prim_node      n  = g.nodes[id];
                remap_node_operands(g, n, [&](uint32_t& v) { v = subst.lookup(v); });
                g.nodes[id] = n;
                if (!fold(id, n)) return false;
                const auto op = prim_op(n.op);
                if (op != prim_op::guard_pred && op != prim_op::guard_epoch) continue;
                bool dup = false;
                for (uint32_t pr : seen) {
                    const auto& p = g.nodes[pr];
                    if (p.op == n.op && p.lhs == n.lhs
                        && (op == prim_op::guard_pred
                            || (p.subop == n.subop && p.extra_u16 == n.extra_u16
                                && p.rhs == n.rhs))) {
                        dup = true;
                        break;
                    }
                }
                if (dup ? !mark_dead(id) : !seen.push_back(id)) return false;
            }
        }
        return apply_subst_to_graph(g, subst) && licm() && compact_and_dce()
               && count_guards_in_loop();
    }
};

}   // namespace

/// Encode cutpoint slot bindings as packed base-128 varints in g.slot_map_bytes.
uint32_t encode_slot_map(prim_graph& g, std::span<const slot_binding> bindings) noexcept {
    if (g.oom()) return 0u;
    const auto start = uint32_t(g.slot_map_bytes.size());
    for (const auto& b : bindings) {
        write_varint(g.slot_map_bytes, b.ssa_val_id);
        write_varint(g.slot_map_bytes, b.slot_idx);
        write_varint(g.slot_map_bytes, uint8_t(b.rep));
    }
    return start;
}

/// Decode count varint-encoded cutpoint slot bindings starting at byte offset.
bool decode_slot_map(
    std::span<const uint8_t> stream, uint32_t offset, uint16_t count, std::span<slot_binding> out
) noexcept {
    if (out.size() < count || offset > stream.size()) return false;
    size_t pos = offset;
    for (uint16_t i = 0; i < count; ++i) {
        uint32_t vid = 0u, sidx = 0u, rtag = 0u;
        if (!read_varint(stream, pos, vid) || !read_varint(stream, pos, sidx)
            || !read_varint(stream, pos, rtag) || sidx > UINT16_MAX || rtag >= V16_REP_COUNT)
            return false;
        out[i] = {vid, uint16_t(sidx), val_rep(rtag)};
    }
    return true;
}

/// Project selected hot blocks of resume_g into a fresh optimization graph.
prim_graph* project_opt_graph(prim_graph& resume_g, std::span<const uint8_t> sel) noexcept {
    if (resume_g.oom() || resume_g.blocks.empty() || !resume_g.arena) return nullptr;
    ProjectCtx ctx(resume_g, &resume_g);
    if (!ctx.select_blocks(sel) || !ctx.clone_hot() || !ctx.analyze_boundary())
        return ctx.rollback();
    return ctx.wire_cfg();
}

/// Optimize opt_g with constant folding, algebraic rewrites, guard dedup, LICM, and DCE.
bool simplify_graph(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    size_t init = 0u;
    for (const auto& bb : opt_g.blocks) init += bb.insts.size;
    if (metrics) metrics->prim_nodes_initial = uint16_t(std::min<size_t>(init, UINT16_MAX));
    const auto  cap = uint32_t(opt_g.nodes.size() + init + 16u);
    SimplifyCtx ctx(opt_g, metrics, cap);
    return ctx.init(cap) && ctx.run();
}

}   // namespace v16::prim
