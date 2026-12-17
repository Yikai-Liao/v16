// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <algorithm>

#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {
namespace {

/// Return true if executing node n can observe or mutate an escaped virtual container.
[[nodiscard]] bool node_clobbers_exposed_virt(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    return op == prim_op::call_direct || op == prim_op::store_indexed
           || op == prim_op::stream_kernel
           || (op == prim_op::call_frame_pure
               && static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect);
}

}   // namespace

bool sroa_containers(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    if (opt_g.virt_count == 0u || opt_g.blocks.empty()) return true;
    auto* arena = opt_g.arena;

    const uint16_t vcount = opt_g.virt_count;
    const size_t   ncount = opt_g.nodes.size();
    const auto     bcount = static_cast<uint32_t>(opt_g.blocks.size());

    cfg_dom_tree dom(*arena);
    if (!dom.build(opt_g)) return false;

    substrate::arena_vec<uint32_t> def_bb(*arena), def_ord(*arena);
    substrate::arena_vec<uint16_t> virt_of(*arena), field_cnt(*arena);
    substrate::arena_vec<uint8_t>  has_alloc(*arena);
    if (!def_bb.resize(ncount, UINT32_MAX) || !def_ord.resize(ncount, 0u)
        || !virt_of.resize(ncount, UINT16_MAX) || !field_cnt.resize(vcount, 0u)
        || !has_alloc.resize(vcount, 0u)) {
        return false;
    }

    uint32_t ord_seq    = 0u;
    uint16_t max_fields = 0u;
    for (uint32_t b : dom.rpo) {
        for (uint32_t pid : opt_g.blocks[b].params.span()) {
            if (pid < ncount) def_bb[pid] = b, def_ord[pid] = ++ord_seq;
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (id >= ncount) continue;
            def_bb[id] = b, def_ord[id] = ++ord_seq;
            const auto& n = opt_g.nodes[id];
            if (static_cast<prim_op>(n.op) == prim_op::alloc_virt && n.rhs < vcount) {
                const auto vid = static_cast<uint16_t>(n.rhs);
                virt_of[id]    = vid;
                has_alloc[vid] = 1u;
                field_cnt[vid] = std::max<uint16_t>(field_cnt[vid], n.extra_u16);
                max_fields     = std::max<uint16_t>(max_fields, n.extra_u16);
            }
        }
    }

    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t b : dom.rpo) {
            const auto& bb    = opt_g.blocks[b];
            const auto  preds = dom.preds_of(b);
            for (uint32_t p = 0; b > 0u && !preds.empty() && p < bb.params.size; ++p) {
                const uint32_t pid = bb.params.data[p];
                if (pid >= ncount) continue;
                uint16_t common = UINT16_MAX;
                bool     first = true, bad = false;
                for (const cfg_edge& e : preds) {
                    const auto& ea = opt_g.blocks[e.pred_bb].edge_args[e.branch_arm];
                    if (p >= ea.size || ea.data[p] >= ncount) {
                        bad = true;
                        break;
                    }
                    const uint32_t aid = ea.data[p];
                    if (aid == pid) continue;
                    if (virt_of[aid] == UINT16_MAX || (!first && virt_of[aid] != common)) {
                        bad = true;
                        break;
                    }
                    common = virt_of[aid], first = false;
                }
                const uint16_t nv = (!bad && !first) ? common : UINT16_MAX;
                if (virt_of[pid] != nv) virt_of[pid] = nv, changed = true;
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n  = opt_g.nodes[id];
                const auto  op = static_cast<prim_op>(n.op);
                uint16_t    nv = virt_of[id];
                if (op == prim_op::borrow_pin && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX
                    && (n.rhs == UINT32_MAX
                        || (n.rhs < ncount && virt_of[n.rhs] == virt_of[n.lhs])))
                    nv = virt_of[n.lhs];
                else if (
                    op == prim_op::retain_ref && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX
                )
                    nv = virt_of[n.lhs];
                else if (
                    op == prim_op::select && n.lhs < ncount && n.rhs < ncount
                    && virt_of[n.lhs] != UINT16_MAX && virt_of[n.lhs] == virt_of[n.rhs]
                )
                    nv = virt_of[n.lhs];
                if (virt_of[id] != nv) virt_of[id] = nv, changed = true;
            }
        }
    }

    substrate::arena_vec<uint32_t> repl(*arena);
    substrate::arena_vec<uint8_t>  dead(*arena);
    if (!repl.resize(ncount, UINT32_MAX) || !dead.resize(ncount, 0u)) return false;
    auto resolve = [&](uint32_t id) noexcept -> uint32_t {
        for (size_t s = 0; s < ncount && id < repl.size() && repl[id] != UINT32_MAX; ++s)
            id = repl[id];
        return id;
    };

    const size_t                   stride  = max_fields > 0u ? max_fields : 1u;
    const size_t                   vstride = static_cast<size_t>(vcount) * stride;
    substrate::arena_vec<uint32_t> out_fields(*arena), cur_fields(*arena);
    substrate::arena_vec<uint32_t> out_commit(*arena), cur_commit(*arena);
    substrate::arena_vec<uint32_t> out_heap(*arena), cur_heap(*arena);
    substrate::arena_vec<uint8_t>  out_exposed(*arena), cur_exposed(*arena);
    substrate::arena_vec<uint8_t>  out_dirty(*arena), cur_dirty(*arena);
    if (!out_fields.resize(static_cast<size_t>(bcount) * vstride, K_LATTICE_TOP)
        || !cur_fields.resize(vstride, K_LATTICE_BOT)
        || !out_commit.resize(static_cast<size_t>(bcount) * vcount, K_LATTICE_TOP)
        || !cur_commit.resize(vcount, K_LATTICE_BOT)
        || !out_heap.resize(static_cast<size_t>(bcount) * vcount, K_LATTICE_TOP)
        || !cur_heap.resize(vcount, K_LATTICE_BOT)
        || !out_exposed.resize(static_cast<size_t>(bcount) * vcount, 0u)
        || !cur_exposed.resize(vcount, 0u)
        || !out_dirty.resize(static_cast<size_t>(bcount) * vcount, 0u)
        || !cur_dirty.resize(vcount, 0u)) {
        return false;
    }

    auto val_dominates_inst = [&](uint32_t val_id, uint32_t use_bb, uint32_t use_ord) noexcept {
        if (val_id >= ncount || def_bb[val_id] == UINT32_MAX) return false;
        return (def_bb[val_id] == use_bb) ? (def_ord[val_id] < use_ord) :
                                            dom.dominates(def_bb[val_id], use_bb);
    };

    bool sroa_err   = false;
    auto eval_block = [&](uint32_t b, bool apply_rewrites) noexcept -> bool {
        const auto&    bb       = opt_g.blocks[b];
        const uint32_t init_lat = (b == 0u) ? K_LATTICE_BOT : K_LATTICE_TOP;
        std::fill(cur_fields.begin(), cur_fields.end(), init_lat);
        std::fill(cur_commit.begin(), cur_commit.end(), init_lat);
        std::fill(cur_heap.begin(), cur_heap.end(), init_lat);
        std::fill(cur_exposed.begin(), cur_exposed.end(), uint8_t{0u});
        std::fill(cur_dirty.begin(), cur_dirty.end(), uint8_t{0u});
        if (b > 0u) {
            const auto preds = dom.preds_of(b);
            for (const cfg_edge& e : preds) {
                const size_t pf = static_cast<size_t>(e.pred_bb) * vstride;
                const size_t pv = static_cast<size_t>(e.pred_bb) * vcount;
                for (size_t k = 0; k < vstride; ++k)
                    cur_fields[k] = meet_lattice_val(cur_fields[k], out_fields[pf + k]);
                for (uint16_t v = 0; v < vcount; ++v) {
                    cur_commit[v]  = meet_lattice_val(cur_commit[v], out_commit[pv + v]);
                    cur_heap[v]    = meet_lattice_val(cur_heap[v], out_heap[pv + v]);
                    cur_exposed[v] = static_cast<uint8_t>(cur_exposed[v] | out_exposed[pv + v]);
                    cur_dirty[v]   = static_cast<uint8_t>(cur_dirty[v] | out_dirty[pv + v]);
                }
                const auto& ea = opt_g.blocks[e.pred_bb].edge_args[e.branch_arm];
                for (uint32_t p = 0; p < ea.size && p < bb.params.size; ++p) {
                    const uint32_t aid = ea.data[p];
                    if (aid < ncount && virt_of[aid] != UINT16_MAX
                        && virt_of[bb.params.data[p]] != virt_of[aid])
                        cur_exposed[virt_of[aid]] = 1u;
                }
            }
            if (preds.empty()) {
                std::fill(cur_fields.begin(), cur_fields.end(), K_LATTICE_BOT);
                std::fill(cur_commit.begin(), cur_commit.end(), K_LATTICE_BOT);
                std::fill(cur_heap.begin(), cur_heap.end(), K_LATTICE_BOT);
            }
        }

        auto clobber_exposed = [&]() noexcept {
            for (uint16_t v = 0; v < vcount; ++v) {
                if (cur_exposed[v] == 0u) continue;
                std::fill_n(
                    cur_fields.data() + static_cast<size_t>(v) * stride, stride, K_LATTICE_BOT
                );
                cur_commit[v] = K_LATTICE_BOT;
            }
        };

        for (uint32_t id : bb.insts.span()) {
            auto&      n  = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::alloc_virt && n.rhs < vcount) {
                const auto vid  = static_cast<uint16_t>(n.rhs);
                const auto args = opt_g.extra_args_of(n);
                for (size_t f = 0; f < stride; ++f) {
                    uint32_t fv = K_LATTICE_BOT;
                    if (f < args.size()) {
                        fv = resolve(args[f]);
                        if (fv < ncount && virt_of[fv] != UINT16_MAX) cur_exposed[virt_of[fv]] = 1u;
                    }
                    cur_fields[static_cast<size_t>(vid) * stride + f] = fv;
                }
                cur_commit[vid]  = K_LATTICE_BOT;
                cur_heap[vid]    = K_LATTICE_BOT;
                cur_exposed[vid] = 0u;
                cur_dirty[vid]   = 0u;
                continue;
            }
            if (op == prim_op::load_field && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                const uint16_t vid = virt_of[n.lhs];
                if (apply_rewrites) {
                    bool forwarded = false;
                    if (n.aux_id < field_cnt[vid]) {
                        const size_t   foff = static_cast<size_t>(vid) * stride + n.aux_id;
                        const uint32_t rf   = cur_fields[foff];
                        const uint32_t fval = (rf < ncount) ? resolve(rf) : K_LATTICE_BOT;
                        if (fval < ncount && opt_g.nodes[fval].rep == n.rep
                            && val_dominates_inst(fval, b, def_ord[id])) {
                            repl[id] = fval, dead[id] = 1u, forwarded = true;
                        }
                    }
                    if (!forwarded) {
                        const uint32_t hh
                            = (cur_heap[vid] < ncount) ? resolve(cur_heap[vid]) : K_LATTICE_BOT;
                        if (hh < ncount && val_dominates_inst(hh, b, def_ord[id])) n.lhs = hh;
                    }
                }
                continue;
            }
            if (op == prim_op::store_field) {
                const uint32_t val_id = resolve(opt_g.stored_val_id(n));
                if (val_id < ncount && virt_of[val_id] != UINT16_MAX)
                    cur_exposed[virt_of[val_id]] = 1u;
                if (n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                    const uint16_t vid = virt_of[n.lhs];
                    if (n.aux_id < field_cnt[vid])
                        cur_fields[static_cast<size_t>(vid) * stride + n.aux_id] = val_id;
                    cur_commit[vid] = K_LATTICE_BOT;
                    const uint32_t hh
                        = (cur_heap[vid] < ncount) ? resolve(cur_heap[vid]) : K_LATTICE_BOT;
                    if (hh < ncount && val_dominates_inst(hh, b, def_ord[id])) {
                        if (apply_rewrites) n.lhs = hh;
                    } else {
                        cur_dirty[vid] = 1u;
                    }
                } else {
                    clobber_exposed();
                }
                continue;
            }
            if (op == prim_op::commit_virt && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                const uint16_t vid     = virt_of[n.lhs];
                const auto     cargs   = opt_g.extra_args_of(n);
                auto           eff_arg = [&](size_t f) noexcept -> uint32_t {
                    if (cur_dirty[vid] != 0u && cargs.size() == field_cnt[vid]
                        && f < field_cnt[vid]) {
                        const uint32_t rf = cur_fields[static_cast<size_t>(vid) * stride + f];
                        const uint32_t fv = (rf < ncount) ? resolve(rf) : K_LATTICE_BOT;
                        return (fv < ncount && val_dominates_inst(fv, b, def_ord[id])) ?
                                   fv :
                                   K_LATTICE_BOT;
                    }
                    return resolve(cargs[f]);
                };
                if (apply_rewrites && cur_dirty[vid] != 0u) {
                    if (cargs.size() != field_cnt[vid]) {
                        sroa_err = true;
                    } else {
                        for (size_t f = 0; f < cargs.size(); ++f) {
                            const uint32_t fv = eff_arg(f);
                            if (fv >= ncount)
                                sroa_err = true;
                            else
                                opt_g.arg_pool[n.rhs + f] = fv;
                        }
                    }
                }
                for (size_t f = 0; f < cargs.size(); ++f) {
                    const uint32_t ra = eff_arg(f);
                    if (ra < ncount && virt_of[ra] != UINT16_MAX) cur_exposed[virt_of[ra]] = 1u;
                }
                const uint32_t hval
                    = (cur_commit[vid] < ncount) ? resolve(cur_commit[vid]) : K_LATTICE_BOT;
                bool can_dedup = hval < ncount && val_dominates_inst(hval, b, def_ord[id])
                                 && opt_g.nodes[hval].aux_id == n.aux_id
                                 && opt_g.nodes[hval].extra_u16 == n.extra_u16;
                if (can_dedup) {
                    const auto pargs = opt_g.extra_args_of(opt_g.nodes[hval]);
                    for (size_t f = 0; f < cargs.size(); ++f) {
                        if (f >= pargs.size() || resolve(pargs[f]) != eff_arg(f)) {
                            can_dedup = false;
                            break;
                        }
                    }
                }
                if (can_dedup) {
                    if (apply_rewrites) repl[id] = hval, dead[id] = 1u;
                    cur_heap[vid] = hval;
                } else {
                    cur_commit[vid] = id;
                    cur_heap[vid]   = (cur_heap[vid] < ncount) ? K_LATTICE_BOT : id;
                }
                cur_exposed[vid] = 1u;
                continue;
            }
            if (((op == prim_op::borrow_pin || op == prim_op::retain_ref || op == prim_op::select)
                 && virt_of[id] != UINT16_MAX)
                || op == prim_op::release_ref) {
                continue;
            }
            for_each_node_use(opt_g, n, [&](uint32_t u) noexcept {
                const uint32_t ru = resolve(u);
                if (ru < ncount && virt_of[ru] != UINT16_MAX) cur_exposed[virt_of[ru]] = 1u;
            });
            if (node_clobbers_exposed_virt(n)) clobber_exposed();
        }

        if (apply_rewrites) return false;
        bool         chg = false;
        const size_t bf = static_cast<size_t>(b) * vstride, bv = static_cast<size_t>(b) * vcount;
        for (size_t k = 0; k < vstride; ++k)
            if (out_fields[bf + k] != cur_fields[k]) out_fields[bf + k] = cur_fields[k], chg = true;
        for (uint16_t v = 0; v < vcount; ++v) {
            if (out_commit[bv + v] != cur_commit[v]) out_commit[bv + v] = cur_commit[v], chg = true;
            if (out_heap[bv + v] != cur_heap[v]) out_heap[bv + v] = cur_heap[v], chg = true;
            if (out_exposed[bv + v] != cur_exposed[v])
                out_exposed[bv + v] = cur_exposed[v], chg = true;
            if (out_dirty[bv + v] != cur_dirty[v]) out_dirty[bv + v] = cur_dirty[v], chg = true;
        }
        return chg;
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t b : dom.rpo) changed = eval_block(b, false) || changed;
    }
    for (uint32_t b : dom.rpo) (void)eval_block(b, true);
    if (sroa_err) return false;

    substrate::arena_vec<uint8_t> escaped(*arena), raw_escaped(*arena);
    if (!escaped.resize(vcount, 0u) || !raw_escaped.resize(vcount, 0u)) return false;
    auto mark_esc = [&](uint32_t id, bool is_raw) noexcept {
        if (id < ncount && virt_of[id] != UINT16_MAX) {
            escaped[virt_of[id]] = 1u;
            if (is_raw) raw_escaped[virt_of[id]] = 1u;
        }
    };

    auto remap = [&](uint32_t& v) noexcept { v = resolve(v); };
    for (uint32_t& a : opt_g.arg_pool) remap(a);
    for (auto& bb : opt_g.blocks) {
        for (auto& ea : bb.edge_args)
            for (uint32_t& a : ea.span()) remap(a);
        for (uint32_t id : bb.insts.span())
            if (dead[id] == 0u) remap_node_operands(opt_g, opt_g.nodes[id], remap);
    }
    for (auto& cp : opt_g.cutpoints) {
        if (cp.slot_count == 0u) continue;
        auto tmp = arena->alloc_array<slot_binding>(cp.slot_count);
        if (tmp.empty()
            || !decode_slot_map(
                {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                tmp
            ))
            return false;
        bool changed = false;
        for (auto& sb : tmp) {
            const uint32_t mapped = resolve(sb.ssa_val_id);
            if (mapped != sb.ssa_val_id && mapped < ncount && opt_g.nodes[mapped].rep == sb.rep)
                sb.ssa_val_id = mapped, changed = true;
            mark_esc(sb.ssa_val_id, true);
        }
        if (changed && (cp.slot_map_offset = encode_slot_map(opt_g, tmp), opt_g.oom()))
            return false;
    }

    for (uint32_t b : dom.rpo) {
        const auto& bb = opt_g.blocks[b];
        for (const auto& ea : bb.edge_args)
            for (uint32_t a : ea.span()) mark_esc(a, true);
        for (uint32_t id : bb.insts.span()) {
            if (dead[id] != 0u) continue;
            const auto& n  = opt_g.nodes[id];
            const auto  op = static_cast<prim_op>(n.op);
            if (op == prim_op::alloc_virt) {
                for (uint32_t a : opt_g.extra_args_of(n)) mark_esc(a, true);
                continue;
            }
            if ((op == prim_op::borrow_pin || op == prim_op::retain_ref)
                && virt_of[id] != UINT16_MAX) {
                continue;
            }
            if (op == prim_op::critical_enter && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX
                && escaped[virt_of[n.lhs]] == 0u) {
                continue;
            }
            if (op == prim_op::release_ref && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX)
                continue;
            if (op == prim_op::load_field && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX)
                return false;
            if (op == prim_op::store_field && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                mark_esc(opt_g.stored_val_id(n), true);
                continue;
            }
            if (op == prim_op::commit_virt && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                if (metrics != nullptr)
                    metrics->virt_commits_emitted
                        = static_cast<uint16_t>(metrics->virt_commits_emitted + 1u);
                mark_esc(n.lhs, false);
                for (uint32_t a : opt_g.extra_args_of(n)) mark_esc(a, true);
                continue;
            }
            for_each_node_use(opt_g, n, [&](uint32_t u) noexcept { mark_esc(u, true); });
        }
    }

    for (uint16_t v = 0; v < vcount; ++v)
        if (has_alloc[v] != 0u && escaped[v] == 0u && metrics != nullptr)
            metrics->virt_allocs_elided = static_cast<uint16_t>(metrics->virt_allocs_elided + 1u);

    size_t surviving = 0;
    for (auto& bb : opt_g.blocks) {
        compact_block_insts(opt_g, bb, [&](uint32_t id) noexcept {
            if (dead[id] != 0u) return true;
            const auto& n  = opt_g.nodes[id];
            const auto  op = static_cast<prim_op>(n.op);
            if ((op == prim_op::alloc_virt || op == prim_op::borrow_pin
                 || op == prim_op::retain_ref)
                && virt_of[id] != UINT16_MAX && escaped[virt_of[id]] == 0u)
                return true;
            if (op == prim_op::critical_enter && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX
                && escaped[virt_of[n.lhs]] == 0u)
                return true;
            if (op == prim_op::critical_exit && n.lhs < ncount) {
                const auto& enter = opt_g.nodes[n.lhs];
                if (static_cast<prim_op>(enter.op) == prim_op::critical_enter && enter.lhs < ncount
                    && virt_of[enter.lhs] != UINT16_MAX && escaped[virt_of[enter.lhs]] == 0u)
                    return true;
            }
            if (op == prim_op::release_ref && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX
                && escaped[virt_of[n.lhs]] == 0u)
                return true;
            if (op == prim_op::store_field && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX) {
                if (raw_escaped[virt_of[n.lhs]] != 0u) sroa_err = true;
                return true;
            }
            return false;
        });
        surviving += bb.insts.size;
    }
    if (sroa_err) return false;
    if (metrics != nullptr)
        metrics->prim_nodes_final
            = static_cast<uint16_t>(surviving > UINT16_MAX ? UINT16_MAX : surviving);
    return !opt_g.oom();
}

}   // namespace v16::prim
