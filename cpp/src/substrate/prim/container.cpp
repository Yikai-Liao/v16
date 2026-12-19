// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <algorithm>

#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {
namespace {

struct VirtState {
    uint32_t commit = K_LATTICE_TOP, heap = K_LATTICE_TOP;
    uint8_t  exposed = 0, dirty = 0;

    bool operator==(const VirtState&) const noexcept = default;
    void meet(const VirtState& o) noexcept {
        commit  = meet_lattice_val(commit, o.commit);
        heap    = meet_lattice_val(heap, o.heap);
        exposed = uint8_t(exposed | o.exposed);
        dirty   = uint8_t(dirty | o.dirty);
    }
};

/// Return true if executing node n can observe or mutate an escaped virtual container.
[[nodiscard]] bool clobbers_exposed(const prim_node& n) noexcept {
    using enum prim_op;
    const auto op = prim_op(n.op);
    return op == call_direct || op == store_indexed || op == stream_kernel
           || (op == call_frame_pure && pure_call_eff(n.subop) == pure_call_eff::frame_effect);
}

struct SroaCtx {
    using enum prim_op;
    prim_graph&                     g;
    substrate::compile_arena&       a;
    cfg_dom_tree                    dom;
    uint16_t                        vc, max_f  = 0;
    size_t                          nc, stride = 1, vstride = 1;
    uint32_t                        bc;
    bool                            err = false;
    substrate::arena_vec<uint32_t>  def_bb, def_ord, repl, out_f, cur_f;
    substrate::arena_vec<uint16_t>  virt_of, fcnt;
    substrate::arena_vec<uint8_t>   has_alloc, dead, esc, raw_esc;
    substrate::arena_vec<VirtState> out_st, cur_st;

    explicit SroaCtx(prim_graph& gr) noexcept :
        g(gr), a(*gr.arena), dom(a), vc(gr.virt_count), nc(gr.nodes.size()),
        bc(uint32_t(gr.blocks.size())), def_bb(a), def_ord(a), repl(a), out_f(a), cur_f(a),
        virt_of(a), fcnt(a), has_alloc(a), dead(a), esc(a), raw_esc(a), out_st(a), cur_st(a) {}

    [[nodiscard]] uint32_t resolve(uint32_t id) const noexcept {
        for (size_t s = 0; s < nc && id < repl.size() && repl[id] != UINT32_MAX; ++s) id = repl[id];
        return id;
    }
    [[nodiscard]] bool doms(uint32_t vid, uint32_t ubb, uint32_t uord) const noexcept {
        if (vid >= nc || def_bb[vid] == UINT32_MAX) return false;
        return def_bb[vid] == ubb ? def_ord[vid] < uord : dom.dominates(def_bb[vid], ubb);
    }
    void expose(uint32_t id) noexcept {
        if (id < nc && virt_of[id] != UINT16_MAX) cur_st[virt_of[id]].exposed = 1u;
    }
    void mark_esc(uint32_t id, bool raw) noexcept {
        if (id >= nc || virt_of[id] == UINT16_MAX) return;
        esc[virt_of[id]] = 1u;
        if (raw) raw_esc[virt_of[id]] = 1u;
    }
    void clobber_all() noexcept {
        for (uint16_t v = 0; v < vc; ++v) {
            if (!cur_st[v].exposed) continue;
            std::fill_n(cur_f.data() + size_t(v) * stride, stride, K_LATTICE_BOT);
            cur_st[v].commit = K_LATTICE_BOT;
        }
    }

    [[nodiscard]] bool eval_block(uint32_t b, bool rw) noexcept {
        const auto&    bb   = g.blocks[b];
        const uint32_t init = (b == 0u) ? K_LATTICE_BOT : K_LATTICE_TOP;
        std::fill(cur_f.begin(), cur_f.end(), init);
        std::fill(cur_st.begin(), cur_st.end(), VirtState{init, init, 0u, 0u});
        if (b > 0u) {
            const auto preds = dom.preds_of(b);
            for (const cfg_edge& e : preds) {
                const size_t pf = size_t(e.pred_bb) * vstride, pv = size_t(e.pred_bb) * vc;
                for (size_t k = 0; k < vstride; ++k)
                    cur_f[k] = meet_lattice_val(cur_f[k], out_f[pf + k]);
                for (uint16_t v = 0; v < vc; ++v) cur_st[v].meet(out_st[pv + v]);
                const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                for (uint32_t p = 0; p < ea.size && p < bb.params.size; ++p)
                    if (ea.data[p] < nc && virt_of[ea.data[p]] != virt_of[bb.params.data[p]])
                        expose(ea.data[p]);
            }
            if (preds.empty()) {
                std::fill(cur_f.begin(), cur_f.end(), K_LATTICE_BOT);
                std::fill(
                    cur_st.begin(), cur_st.end(), VirtState{K_LATTICE_BOT, K_LATTICE_BOT, 0u, 0u}
                );
            }
        }
        for (uint32_t id : bb.insts.span()) step_inst(b, id, rw);
        if (rw) return false;
        bool         chg = false;
        const size_t bf = size_t(b) * vstride, bv = size_t(b) * vc;
        for (size_t k = 0; k < vstride; ++k) {
            if (out_f[bf + k] == cur_f[k]) continue;
            out_f[bf + k] = cur_f[k];
            chg           = true;
        }
        for (uint16_t v = 0; v < vc; ++v) {
            if (out_st[bv + v] == cur_st[v]) continue;
            out_st[bv + v] = cur_st[v];
            chg            = true;
        }
        return chg;
    }

    void step_inst(uint32_t b, uint32_t id, bool rw) noexcept {
        auto&      n   = g.nodes[id];
        const auto op  = prim_op(n.op);
        const auto lv  = n.lhs < nc ? virt_of[n.lhs] : UINT16_MAX;
        const auto ord = def_ord[id];
        if (op == alloc_virt && n.rhs < vc) {
            const auto vid  = uint16_t(n.rhs);
            const auto args = g.extra_args_of(n);
            for (size_t f = 0; f < stride; ++f) {
                const uint32_t fv = f < args.size() ? resolve(args[f]) : K_LATTICE_BOT;
                if (f < args.size()) expose(fv);
                cur_f[size_t(vid) * stride + f] = fv;
            }
            cur_st[vid] = {K_LATTICE_BOT, K_LATTICE_BOT, 0u, 0u};
            return;
        }
        if (op == load_field && lv != UINT16_MAX) {
            if (!rw) return;
            if (n.aux_id < fcnt[lv]) {
                const uint32_t rf = cur_f[size_t(lv) * stride + n.aux_id];
                const uint32_t fv = rf < nc ? resolve(rf) : K_LATTICE_BOT;
                if (fv < nc && g.nodes[fv].rep == n.rep && doms(fv, b, ord)) {
                    repl[id] = fv;
                    dead[id] = 1u;
                    return;
                }
            }
            const uint32_t hh = cur_st[lv].heap < nc ? resolve(cur_st[lv].heap) : K_LATTICE_BOT;
            if (hh < nc && doms(hh, b, ord)) n.lhs = hh;
            return;
        }
        if (op == store_field) {
            const uint32_t vid = resolve(g.stored_val_id(n));
            expose(vid);
            if (lv == UINT16_MAX) return clobber_all();
            if (n.aux_id < fcnt[lv]) cur_f[size_t(lv) * stride + n.aux_id] = vid;
            cur_st[lv].commit = K_LATTICE_BOT;
            const uint32_t hh = cur_st[lv].heap < nc ? resolve(cur_st[lv].heap) : K_LATTICE_BOT;
            if (hh < nc && doms(hh, b, ord)) {
                if (rw) n.lhs = hh;
            } else {
                cur_st[lv].dirty = 1u;
            }
            return;
        }
        if (op == commit_virt && lv != UINT16_MAX) {
            const auto cargs = g.extra_args_of(n);
            auto       eff   = [&](size_t f) noexcept -> uint32_t {
                if (cur_st[lv].dirty && cargs.size() == fcnt[lv] && f < fcnt[lv]) {
                    const uint32_t rf = cur_f[size_t(lv) * stride + f];
                    const uint32_t fv = rf < nc ? resolve(rf) : K_LATTICE_BOT;
                    return (fv < nc && doms(fv, b, ord)) ? fv : K_LATTICE_BOT;
                }
                return resolve(cargs[f]);
            };
            if (rw && cur_st[lv].dirty) {
                if (cargs.size() != fcnt[lv]) err = true;
                for (size_t f = 0; cargs.size() == fcnt[lv] && f < cargs.size(); ++f) {
                    const uint32_t fv = eff(f);
                    if (fv >= nc)
                        err = true;
                    else
                        g.arg_pool[n.rhs + f] = fv;
                }
            }
            for (size_t f = 0; f < cargs.size(); ++f) expose(eff(f));
            const uint32_t hv = cur_st[lv].commit < nc ? resolve(cur_st[lv].commit) : K_LATTICE_BOT;
            bool           dedup = hv < nc && doms(hv, b, ord) && g.nodes[hv].aux_id == n.aux_id
                                   && g.nodes[hv].extra_u16 == n.extra_u16;
            if (dedup) {
                const auto pargs = g.extra_args_of(g.nodes[hv]);
                for (size_t f = 0; f < cargs.size(); ++f)
                    if (f >= pargs.size() || resolve(pargs[f]) != eff(f)) dedup = false;
            }
            if (dedup) {
                if (rw) {
                    repl[id] = hv;
                    dead[id] = 1u;
                }
                cur_st[lv].heap = hv;
            } else {
                cur_st[lv].commit = id;
                cur_st[lv].heap   = (cur_st[lv].heap < nc) ? K_LATTICE_BOT : id;
            }
            cur_st[lv].exposed = 1u;
            return;
        }
        if (((op == borrow_pin || op == retain_ref || op == select) && virt_of[id] != UINT16_MAX)
            || op == release_ref)
            return;
        for_each_node_use(g, n, [&](uint32_t u) noexcept { expose(resolve(u)); });
        if (clobbers_exposed(n)) clobber_all();
    }
};

}   // namespace

/// Eliminate non-escaping virtual containers and forward dominating virtual field stores/loads.
bool sroa_containers(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    using enum prim_op;
    if (opt_g.oom()) return false;
    if (opt_g.virt_count == 0u || opt_g.blocks.empty()) return true;
    SroaCtx c(opt_g);
    if (!c.dom.build(opt_g) || !c.def_bb.resize(c.nc, UINT32_MAX) || !c.def_ord.resize(c.nc, 0u)
        || !c.virt_of.resize(c.nc, UINT16_MAX) || !c.fcnt.resize(c.vc, 0u)
        || !c.has_alloc.resize(c.vc, 0u) || !c.repl.resize(c.nc, UINT32_MAX)
        || !c.dead.resize(c.nc, 0u) || !c.esc.resize(c.vc, 0u) || !c.raw_esc.resize(c.vc, 0u))
        return false;

    uint32_t ord = 0u;
    for (uint32_t b : c.dom.rpo) {
        for (uint32_t pid : opt_g.blocks[b].params.span()) {
            if (pid >= c.nc) continue;
            c.def_bb[pid]  = b;
            c.def_ord[pid] = ++ord;
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (id >= c.nc) continue;
            c.def_bb[id]  = b;
            c.def_ord[id] = ++ord;
            const auto& n = opt_g.nodes[id];
            if (prim_op(n.op) == alloc_virt && n.rhs < c.vc) {
                const auto vid   = uint16_t(n.rhs);
                c.virt_of[id]    = vid;
                c.has_alloc[vid] = 1u;
                c.fcnt[vid]      = std::max<uint16_t>(c.fcnt[vid], n.extra_u16);
                c.max_f          = std::max<uint16_t>(c.max_f, n.extra_u16);
            }
        }
    }
    propagate_virt_origins_fixpoint(
        opt_g, c.dom.rpo.span(), c.dom.reachable.span(), c.virt_of.span()
    );

    c.stride  = c.max_f > 0u ? c.max_f : 1u;
    c.vstride = size_t(c.vc) * c.stride;
    if (!c.out_f.resize(size_t(c.bc) * c.vstride, K_LATTICE_TOP)
        || !c.cur_f.resize(c.vstride, K_LATTICE_BOT)
        || !c.out_st.resize(size_t(c.bc) * c.vc, VirtState{})
        || !c.cur_st.resize(c.vc, VirtState{K_LATTICE_BOT, K_LATTICE_BOT, 0u, 0u}))
        return false;

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t b : c.dom.rpo) chg = c.eval_block(b, false) || chg;
    }
    for (uint32_t b : c.dom.rpo) (void)c.eval_block(b, true);
    if (c.err) return false;

    auto remap = [&](uint32_t& v) noexcept { v = c.resolve(v); };
    for (uint32_t& x : opt_g.arg_pool) remap(x);
    for (auto& bb : opt_g.blocks) {
        for (auto& ea : bb.edge_args)
            for (uint32_t& x : ea.span()) remap(x);
        for (uint32_t id : bb.insts.span())
            if (!c.dead[id]) remap_node_operands(opt_g, opt_g.nodes[id], remap);
    }
    substrate::arena_vec<slot_binding> cp_slots(c.a);
    for (auto& cp : opt_g.cutpoints) {
        if (!remap_cp_slots(opt_g, cp, cp_slots, [&](uint32_t id) noexcept {
                const uint32_t m = c.resolve(id);
                return m < c.nc && opt_g.nodes[m].rep == opt_g.nodes[id].rep ? m : id;
            }))
            return false;
        for (const auto& sb : cp_slots) c.mark_esc(sb.ssa_val_id, true);
    }

    for (uint32_t b : c.dom.rpo) {
        const auto& bb = opt_g.blocks[b];
        for (const auto& ea : bb.edge_args)
            for (uint32_t x : ea.span()) c.mark_esc(x, true);
        for (uint32_t id : bb.insts.span()) {
            if (c.dead[id]) continue;
            const auto& n  = opt_g.nodes[id];
            const auto  op = prim_op(n.op);
            const auto  lv = n.lhs < c.nc ? c.virt_of[n.lhs] : UINT16_MAX;
            if (op == alloc_virt) {
                for (uint32_t x : opt_g.extra_args_of(n)) c.mark_esc(x, true);
            } else if ((op == borrow_pin || op == retain_ref) && c.virt_of[id] != UINT16_MAX) {
            } else if (
                (op == critical_enter && lv != UINT16_MAX && !c.esc[lv])
                || (op == release_ref && lv != UINT16_MAX)
            ) {
            } else if (op == load_field && lv != UINT16_MAX) {
                return false;
            } else if (op == store_field && lv != UINT16_MAX) {
                c.mark_esc(opt_g.stored_val_id(n), true);
            } else if (op == commit_virt && lv != UINT16_MAX) {
                if (metrics)
                    metrics->virt_commits_emitted = uint16_t(metrics->virt_commits_emitted + 1u);
                c.mark_esc(n.lhs, false);
                for (uint32_t x : opt_g.extra_args_of(n)) c.mark_esc(x, true);
            } else {
                for_each_node_use(opt_g, n, [&](uint32_t u) noexcept { c.mark_esc(u, true); });
            }
        }
    }

    for (uint16_t v = 0; metrics && v < c.vc; ++v)
        if (c.has_alloc[v] && !c.esc[v])
            metrics->virt_allocs_elided = uint16_t(metrics->virt_allocs_elided + 1u);

    size_t surv = 0;
    for (auto& bb : opt_g.blocks) {
        compact_block_insts(opt_g, bb, [&](uint32_t id) noexcept {
            if (c.dead[id]) return true;
            const auto& n  = opt_g.nodes[id];
            const auto  op = prim_op(n.op);
            const auto  lv = n.lhs < c.nc ? c.virt_of[n.lhs] : UINT16_MAX;
            if ((op == alloc_virt || op == borrow_pin || op == retain_ref)
                && c.virt_of[id] != UINT16_MAX && !c.esc[c.virt_of[id]])
                return true;
            if ((op == critical_enter || op == release_ref) && lv != UINT16_MAX && !c.esc[lv])
                return true;
            if (op == critical_exit && n.lhs < c.nc) {
                const auto& en = opt_g.nodes[n.lhs];
                const auto  ev = en.lhs < c.nc ? c.virt_of[en.lhs] : UINT16_MAX;
                if (prim_op(en.op) == critical_enter && ev != UINT16_MAX && !c.esc[ev]) return true;
            }
            if (op == store_field && lv != UINT16_MAX) {
                if (c.raw_esc[lv]) c.err = true;
                return true;
            }
            return false;
        });
        surv += bb.insts.size;
    }
    if (c.err) return false;
    if (metrics) metrics->prim_nodes_final = uint16_t(surv > UINT16_MAX ? UINT16_MAX : surv);
    return !opt_g.oom();
}

}   // namespace v16::prim
