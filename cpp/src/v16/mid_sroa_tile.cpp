// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <cstring>

namespace v16 {

using namespace v16::substrate;

namespace {

struct VirtState {
    uint16_t schema_id = 0xFFFFu;
    uint8_t is_tuple = 0u;
    uint8_t active = 0u;
    uint8_t materialized = 0u;
    uint8_t crosses_loop = 0u;
    EscapeTier escape = EscapeTier::NoEscape;
    ValId mat_val = INVALID_VAL;
    ValId fields[MAX_SROA_FIELDS]{};
};

[[nodiscard]] bool sroa_can_reach(const MidGraph& g, BlockId src, BlockId dst,
                                  ArenaVec<uint8_t>& vis, ArenaVec<BlockId>& wk) noexcept {
    if (src == dst) return true;
    const size_t nb = g.blocks.size();
    for (size_t i = 0; i < vis.size(); ++i) vis[i] = 0u;
    wk.clear();
    if (src >= nb) return false;
    vis[src] = 1u;
    (void)wk.push_back(src);
    while (!wk.empty()) {
        const BlockId cur = wk.back(); wk.pop_back();
        const auto& blk = g.blocks[cur];
        for (BlockId s : {blk.succ0, blk.succ1}) {
            if (s == dst) return true;
            if (s != INVALID_BLOCK && s < nb && !vis[s] && (g.blocks[s].flags & block_flags::BF_DEAD) == 0u) {
                vis[s] = 1u;
                (void)wk.push_back(s);
            }
        }
    }
    return false;
}

ValId emit_box_for_commit(MidGraph& g, ArenaVec<MidInst>& out, ValId fv, uint16_t pc) noexcept {
    if (fv == INVALID_VAL || fv >= g.vals.size()) {
        const ValId nv = g.new_val(ValMeta{RepKind::PyObj, OwnKind::Immortal, val_flags::VF_NULLABLE});
        (void)out.push_back(MidInst{.op = MidOp::ConstNull, .bc_pc = pc, .dst = nv});
        return nv;
    }
    const RepKind rep = g.vals[fv].rep;
    if (rep == RepKind::PyObj) return fv;
    MidOp bop = MidOp::Copy;
    PyTypeObject* tp = nullptr;
    OwnKind own = OwnKind::Owned;
    if (rep == RepKind::Int64) { bop = MidOp::BoxI64; tp = &PyLong_Type; }
    else if (rep == RepKind::Float64) { bop = MidOp::BoxF64; tp = &PyFloat_Type; }
    else if (rep == RepKind::Bool) { bop = MidOp::BoxBool; tp = &PyBool_Type; own = OwnKind::Immortal; }
    else return fv;
    const ValId bv = g.new_val(ValMeta{RepKind::PyObj, own,
                                       val_flags::VF_NON_NULL | val_flags::VF_EXACT_TYPE | val_flags::VF_NO_REENTER_DEALLOC,
                                       0u, g.intern_type(tp)});
    (void)out.push_back(MidInst{.op = bop, .bc_pc = pc, .dst = bv, .a = fv});
    return bv;
}

// Recursively materialize nested `VirtualObj` / `VirtualTuple` fields before 2-phase `CommitAlloc` / `PyBuildTuple`.
ValId materialize_val_for_commit(
    MidGraph& g, ArenaVec<MidInst>& out, VirtState* cur_vs, const ArenaVec<uint16_t>& val_to_virt,
    const ArenaVec<ValId>& sub, ValId fv, uint16_t pc, ValId forced_dst = INVALID_VAL, int depth = 0) noexcept {
    fv = chase_val_alias(sub, fv);
    if (fv != INVALID_VAL && fv < val_to_virt.size() && val_to_virt[fv] != 0xFFFFu && depth < 8) {
        auto& vs = cur_vs[val_to_virt[fv]];
        if (!vs.active) return emit_box_for_commit(g, out, fv, pc);
        if (vs.materialized && vs.mat_val != INVALID_VAL) return vs.mat_val;
        if (const uint16_t sid = vs.schema_id; sid < g.virtual_schemas.size()) {
            const auto& sc = g.virtual_schemas[sid];
            ValId packed[MAX_SROA_FIELDS]{};
            for (uint8_t fi = 0; fi < sc.num_fields; ++fi) {
                packed[fi] = materialize_val_for_commit(g, out, cur_vs, val_to_virt, sub, vs.fields[fi], pc, INVALID_VAL, depth + 1);
            }
            const uint16_t off = g.push_op_args({packed, sc.num_fields});
            ValId mv = forced_dst;
            if (mv == INVALID_VAL) {
                ValMeta om{RepKind::PyObj, OwnKind::Owned, val_flags::VF_NON_NULL};
                if (vs.is_tuple) { om.type_id = g.intern_type(&PyTuple_Type); om.flags |= val_flags::VF_EXACT_TYPE; }
                mv = g.new_val(om);
            }
            if (mv != INVALID_VAL) {
                (void)out.push_back(vs.is_tuple
                    ? MidInst{.op = MidOp::PyBuildTuple, .bc_pc = pc, .dst = mv, .a = off, .b = sc.num_fields}
                    : MidInst{.op = MidOp::CommitAlloc, .bc_pc = pc, .dst = mv, .a = off, .b = sc.num_fields, .imm = static_cast<int32_t>(sid)});
                vs.materialized = 1u;
                vs.mat_val = mv;
                g.vals[fv].flags |= val_flags::VF_VIRTUAL_ESCAPED;
                return mv;
            }
        }
    }
    return emit_box_for_commit(g, out, fv, pc);
}

void invalidate_materialized_fields(VirtState* cur_vs, size_t nv_virt) noexcept {
    for (size_t vi = 0; vi < nv_virt; ++vi) {
        if (cur_vs[vi].active && cur_vs[vi].materialized && !cur_vs[vi].is_tuple) {
            for (size_t fi = 0; fi < MAX_SROA_FIELDS; ++fi) cur_vs[vi].fields[fi] = INVALID_VAL;
        }
    }
}

} // namespace

void run_mid_sroa_tile(MidGraph& g) noexcept {
    if (!g.arena || g.blocks.empty() || g.oom()) return;
    CompileArena& arena = *g.arena;

    ArenaVec<BlockId> rpo(arena);
    compute_rpo_order(g, rpo);
    if (rpo.empty() || arena.oom()) return;

    const size_t nv = g.vals.size(), nb = g.blocks.size();
    ArenaVec<ValId> sub(arena);
    ArenaVec<uint16_t> val_to_virt(arena);
    ArenaVec<uint8_t> escapes_val(arena), loop_carried(arena);
    MidPredGraph pg(arena);
    if (!sub.resize(nv) || !val_to_virt.resize(nv, 0xFFFFu) || !escapes_val.resize_zeroed(nv) ||
        !loop_carried.resize_zeroed(nv) || !pg.build(g, rpo, true)) return;
    for (size_t i = 0; i < nv; ++i) sub[i] = static_cast<ValId>(i);

    auto is_virt_rep = [&](ValId v) noexcept {
        return v < nv && (g.vals[v].rep == RepKind::VirtualObj || g.vals[v].rep == RepKind::VirtualTuple);
    };

    // 1. Collect virtual allocations, loop-carried flags, and escape sinks.
    ArenaVec<ValId> virt_vals(arena);
    ArenaVec<BlockId> virt_def_blk(arena);
    ArenaVec<uint32_t> virt_last_def_store(arena);

    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        if ((blk.flags & block_flags::BF_LOOP_HEADER) != 0u) {
            for (ValId pv : g.block_param_span(b)) if (is_virt_rep(pv)) loop_carried[pv] = 1u;
        }
        auto mark_loop_edge = [&](BlockId succ, uint32_t sidx) noexcept {
            if (succ == INVALID_BLOCK || succ >= nb || (g.blocks[succ].flags & block_flags::BF_LOOP_HEADER) == 0u) return;
            for (ValId ev : g.edge_arg_span(b, sidx)) if (is_virt_rep(ev)) loop_carried[ev] = 1u;
        };
        mark_loop_edge(blk.succ0, 0u);
        mark_loop_edge(blk.succ1, 1u);

        const auto ispan = g.block_insts(b);
        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            const auto& inst = ispan[ii];
            if ((inst.op == MidOp::AllocVirtualObj || inst.op == MidOp::AllocVirtualTuple) &&
                inst.dst != INVALID_VAL && inst.dst < nv && val_to_virt[inst.dst] == 0xFFFFu) {
                const uint16_t vi = static_cast<uint16_t>(virt_vals.size());
                if (virt_vals.push_back(inst.dst) && virt_def_blk.push_back(b) && virt_last_def_store.push_back(ii)) {
                    val_to_virt[inst.dst] = vi;
                }
            } else if (inst.op == MidOp::StoreVirtualField && inst.a < nv && val_to_virt[inst.a] != 0xFFFFu) {
                if (virt_def_blk[val_to_virt[inst.a]] == b) virt_last_def_store[val_to_virt[inst.a]] = ii;
            }
            if (inst.op == MidOp::CommitAlloc && inst.a < nv) escapes_val[inst.a] = 1u;
            if ((mid_op_flags(inst.op) & mid_flags::MOF_ESCAPE_SINK) != 0u ||
                inst.op == MidOp::Return || inst.op == MidOp::Raise) {
                if (is_virt_rep(inst.a)) escapes_val[inst.a] = 1u;
                if (is_virt_rep(inst.b)) escapes_val[inst.b] = 1u;
            }
        }
    }

    const size_t nv_virt = virt_vals.size();
    ArenaVec<uint8_t> eager_mat(arena);
    ArenaVec<BlockId> idom(arena);
    if (nv_virt > 0u) {
        ArenaVec<uint8_t> rvis(arena);
        ArenaVec<BlockId> rwk(arena);
        ArenaVec<ArenaVec<BlockId>*> commit_blks(arena), use_blks(arena);
        if (!eager_mat.resize_zeroed(nv_virt) || !rvis.resize_zeroed(nb) || !rwk.reserve(nb) ||
            !commit_blks.resize(nv_virt, nullptr) || !use_blks.resize(nv_virt, nullptr)) return;
        compute_mid_dominators(g, rpo, pg, idom);
        for (size_t vi = 0; vi < nv_virt; ++vi) {
            commit_blks[vi] = arena_new<ArenaVec<BlockId>>(arena, arena);
            use_blks[vi] = arena_new<ArenaVec<BlockId>>(arena, arena);
            if (!commit_blks[vi] || !use_blks[vi]) return;
        }
        for (BlockId b : rpo) {
            if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (inst.a >= nv || val_to_virt[inst.a] == 0xFFFFu) continue;
                const uint16_t vi = val_to_virt[inst.a];
                if (inst.op == MidOp::CommitAlloc || (inst.op == MidOp::StoreVirtualField && b != virt_def_blk[vi])) {
                    (void)commit_blks[vi]->push_back(b);
                    (void)use_blks[vi]->push_back(b);
                    if (g.blocks[b].loop_depth > g.blocks[virt_def_blk[vi]].loop_depth) {
                        eager_mat[vi] = 1u;
                    }
                } else if (inst.op == MidOp::LoadVirtualField && b != virt_def_blk[vi]) {
                    (void)use_blks[vi]->push_back(b);
                }
            }
        }
        for (size_t vi = 0; vi < nv_virt; ++vi) {
            if (loop_carried[virt_vals[vi]] && escapes_val[virt_vals[vi]]) { eager_mat[vi] = 1u; continue; }
            for (BlockId cb : *commit_blks[vi]) {
                for (BlockId ub : *use_blks[vi]) {
                    if (cb != ub && !mid_dominates(idom, cb, ub) && sroa_can_reach(g, cb, ub, rvis, rwk)) {
                        eager_mat[vi] = 1u; break;
                    }
                }
                if (eager_mat[vi]) break;
            }
        }
    }

    // 2. Per-Block Stadler 1-Pass Forward CFG Partial Escape Analysis + Scalar Replacement!
    ArenaVec<VirtState*> out_vs(arena);
    ArenaVec<uint8_t> blk_visited(arena);
    ArenaVec<MidInst> new_insts(arena);
    if (!out_vs.resize(nb, nullptr) || !blk_visited.resize_zeroed(nb) || !new_insts.reserve(g.insts.size() + 64u)) return;
    VirtState* cur_vs = (nv_virt > 0u) ? arena.alloc_array<VirtState>(nv_virt).data() : nullptr;
    if (nv_virt > 0u && !cur_vs) return;

    for (BlockId b : rpo) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        if (nv_virt > 0u) {
            bool first_p = true;
            for (uint32_t pe = pg.head[b]; pe < pg.head[b] + pg.count[b]; ++pe) {
                const BlockId p = static_cast<BlockId>(pg.entries[pe] >> 2u);
                if (!blk_visited[p] || !out_vs[p]) continue;
                if (first_p) { std::memcpy(cur_vs, out_vs[p], nv_virt * sizeof(VirtState)); first_p = false; }
                else {
                    const VirtState* pvs = out_vs[p];
                    for (size_t vi = 0; vi < nv_virt; ++vi) {
                        if (!cur_vs[vi].active || !pvs[vi].active) { cur_vs[vi].active = 0u; continue; }
                        if (cur_vs[vi].materialized != pvs[vi].materialized || cur_vs[vi].mat_val != pvs[vi].mat_val) {
                            cur_vs[vi].materialized = 0u; cur_vs[vi].mat_val = INVALID_VAL;
                        }
                        for (size_t fi = 0; fi < MAX_SROA_FIELDS; ++fi) {
                            if (cur_vs[vi].fields[fi] != pvs[vi].fields[fi]) cur_vs[vi].fields[fi] = INVALID_VAL;
                        }
                    }
                }
            }
            if (first_p) for (size_t vi = 0; vi < nv_virt; ++vi) cur_vs[vi] = VirtState{};
        }

        const uint32_t nhead = static_cast<uint32_t>(new_insts.size());
        const auto inst_span = g.block_insts(b);

        auto emit_virt_attr_pic = [&](const VirtualSchema& sc, int fidx, MidOp op, uint8_t sub_op,
                                      uint16_t pc, ValId dst, ValId obj, ValId val) noexcept {
            if (!sc.field_names[fidx]) return;
            const uint16_t asid = static_cast<uint16_t>(g.attr_sites.size());
            if (g.attr_sites.push_back(AttrSiteMeta{.name = sc.field_names[fidx], .seed_tp = sc.cls}))
                (void)new_insts.push_back(MidInst{.op = op, .sub_op = sub_op, .bc_pc = pc, .dst = dst, .a = obj, .b = val, .imm = static_cast<int32_t>(asid)});
        };
        for (size_t ii = 0; ii < inst_span.size(); ++ii) {
            MidInst inst = inst_span[ii];
            for_each_inst_use(g, inst, [&](ValId& v) noexcept { v = chase_val_alias(sub, v); });
            if (inst.op == MidOp::Copy && inst.dst == INVALID_VAL) continue;

            if ((inst.op == MidOp::AllocVirtualObj || inst.op == MidOp::AllocVirtualTuple) &&
                inst.dst != INVALID_VAL && inst.dst < nv && val_to_virt[inst.dst] != 0xFFFFu) {
                const uint16_t vi = val_to_virt[inst.dst];
                auto& vs = cur_vs[vi];
                vs = VirtState{.schema_id = static_cast<uint16_t>(inst.imm),
                               .is_tuple = static_cast<uint8_t>(inst.op == MidOp::AllocVirtualTuple),
                               .active = 1u, .crosses_loop = loop_carried[inst.dst],
                               .escape = escapes_val[inst.dst] ? EscapeTier::ArgOrRetEscape : EscapeTier::NoEscape};
                if (vs.schema_id < g.virtual_schemas.size()) {
                    g.virtual_schemas[vs.schema_id].escape = vs.escape;
                    if (vs.escape == EscapeTier::NoEscape && !vs.is_tuple && g.unit && g.virtual_schemas[vs.schema_id].cls) {
                        record_intrinsic(g.unit, g.line_for_pc(inst.bc_pc), "sroa_virt_struct", g.virtual_schemas[vs.schema_id].cls->tp_name);
                    }
                }
                if (eager_mat[vi] && virt_last_def_store[vi] == ii) {
                    (void)materialize_val_for_commit(g, new_insts, cur_vs, val_to_virt, sub, inst.dst, inst.bc_pc);
                }
                continue;
            }

            if (inst.op == MidOp::StoreVirtualField && inst.a < nv &&
                val_to_virt[inst.a] != 0xFFFFu && cur_vs[val_to_virt[inst.a]].active) {
                const uint16_t vi = val_to_virt[inst.a];
                auto& vs = cur_vs[vi];
                const int fidx = inst.imm;
                if (fidx >= 0 && fidx < static_cast<int>(MAX_SROA_FIELDS)) {
                    vs.fields[fidx] = inst.b;
                    if (vs.materialized && !vs.is_tuple && vs.schema_id < g.virtual_schemas.size()) {
                        const auto& sc = g.virtual_schemas[vs.schema_id];
                        const ValId boxed = materialize_val_for_commit(g, new_insts, cur_vs, val_to_virt, sub, inst.b, inst.bc_pc);
                        if (sc.is_slotted) {
                            (void)new_insts.push_back(MidInst{.op = MidOp::StoreSlot, .sub_op = 1u, .bc_pc = inst.bc_pc,
                                                              .a = vs.mat_val, .b = boxed, .imm = sc.field_offs[fidx]});
                        } else {
                            emit_virt_attr_pic(sc, fidx, MidOp::StoreAttrPic,
                                               (sc.cls && sc.cls->tp_setattro != PyObject_GenericSetAttr) ? 3u : 0u,
                                               inst.bc_pc, INVALID_VAL, vs.mat_val, boxed);
                        }
                    }
                }
                if (eager_mat[vi] && virt_def_blk[vi] == b && virt_last_def_store[vi] == ii && !vs.materialized) {
                    (void)materialize_val_for_commit(g, new_insts, cur_vs, val_to_virt, sub, inst.a, inst.bc_pc);
                }
                continue;
            }

            if (inst.op == MidOp::LoadVirtualField && inst.a < nv &&
                val_to_virt[inst.a] != 0xFFFFu && cur_vs[val_to_virt[inst.a]].active &&
                inst.dst != INVALID_VAL && inst.dst < nv) {
                const auto& vs = cur_vs[val_to_virt[inst.a]];
                const int fidx = inst.imm;
                if (fidx >= 0 && fidx < static_cast<int>(MAX_SROA_FIELDS) && vs.fields[fidx] != INVALID_VAL) {
                    if (const ValId fv = chase_val_alias(sub, vs.fields[fidx]); g.vals[fv].rep == g.vals[inst.dst].rep) {
                        sub[inst.dst] = fv;
                        continue;
                    }
                }
                if (vs.materialized && !vs.is_tuple && vs.mat_val != INVALID_VAL &&
                    vs.schema_id < g.virtual_schemas.size() && fidx >= 0 && fidx < static_cast<int>(MAX_SROA_FIELDS)) {
                    const auto& sc = g.virtual_schemas[vs.schema_id];
                    const RepKind drep = g.vals[inst.dst].rep;
                    const OwnKind lown = sc.is_slotted ? OwnKind::BorrowedHeap : OwnKind::Owned;
                    ValId load_dst = inst.dst;
                    if (drep != RepKind::PyObj) {
                        load_dst = g.new_val(ValMeta{RepKind::PyObj, lown, val_flags::VF_NON_NULL});
                        if (load_dst == INVALID_VAL) return;
                        while (sub.size() < g.vals.size()) (void)sub.push_back(INVALID_VAL);
                        while (val_to_virt.size() < g.vals.size()) (void)val_to_virt.push_back(0xFFFFu);
                    } else {
                        g.vals[load_dst].own = lown;
                        g.vals[load_dst].flags |= val_flags::VF_NON_NULL;
                    }
                    if (sc.is_slotted) {
                        const ValId nb = sc.field_names[fidx] ? static_cast<ValId>(g.intern_pool(g.name_table, sc.field_names[fidx]) + 1) : 0u;
                        (void)new_insts.push_back(MidInst{.op = MidOp::LoadSlot, .sub_op = 1u, .bc_pc = inst.bc_pc,
                                                          .dst = load_dst, .a = vs.mat_val, .b = nb, .imm = sc.field_offs[fidx]});
                    } else {
                        emit_virt_attr_pic(sc, fidx, MidOp::LoadAttrPic, 0u, inst.bc_pc, load_dst, vs.mat_val, INVALID_VAL);
                    }
                    if (drep == RepKind::Int64 || drep == RepKind::Float64 || drep == RepKind::Bool) {
                        const MidOp uop = (drep == RepKind::Int64) ? MidOp::UnboxI64
                                        : (drep == RepKind::Float64 ? MidOp::UnboxF64 : MidOp::ToBool);
                        (void)new_insts.push_back(MidInst{.op = uop, .sub_op = static_cast<uint8_t>((drep == RepKind::Float64) ? 1u : 0u),
                                                          .bc_pc = inst.bc_pc, .dst = inst.dst, .a = load_dst});
                    }
                    continue;
                }
            }

            if (inst.op == MidOp::CommitAlloc && inst.a < nv &&
                val_to_virt[inst.a] != 0xFFFFu && cur_vs[val_to_virt[inst.a]].active &&
                inst.dst != INVALID_VAL && inst.dst < nv) {
                auto& vs = cur_vs[val_to_virt[inst.a]];
                if (vs.materialized && vs.mat_val != INVALID_VAL) { sub[inst.dst] = vs.mat_val; continue; }
                if (vs.schema_id < g.virtual_schemas.size()) {
                    (void)materialize_val_for_commit(g, new_insts, cur_vs, val_to_virt, sub, inst.a, inst.bc_pc, inst.dst);
                    if (!vs.is_tuple) invalidate_materialized_fields(cur_vs, nv_virt);
                    continue;
                }
            }

            // 3. Promote seeded `CallMethodPic` -> `CallTablePoly` (`k <= 3` inline polymorphic dispatch)!
            if (inst.op == MidOp::CallMethodPic && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.meth_sites.size()) {
                const auto& ms = g.meth_sites[static_cast<size_t>(inst.imm)];
                if (ms.seed_tp && ms.seed_fn && ms.seed_ver != 0u && !ms.kwnames) {
                    PolyTargetTable pt{.meth_name = ms.name, .count = 1u, .meth_site_idx = static_cast<uint16_t>(inst.imm)};
                    pt.types[0] = ms.seed_tp; pt.tp_vers[0] = ms.seed_ver; pt.funcs[0] = ms.seed_fn;
                    const uint16_t pt_id = static_cast<uint16_t>(g.poly_tables.size());
                    if (g.poly_tables.push_back(pt)) { inst.op = MidOp::CallTablePoly; inst.imm = static_cast<int32_t>(pt_id); }
                }
            }

            if (nv_virt > 0u && mid_eff::invalidates_heap_loads(mid_op_effects(inst.op))) {
                invalidate_materialized_fields(cur_vs, nv_virt);
            }
            if (!new_insts.push_back(inst)) return;
        }

        if (nv_virt > 0u) {
            if (VirtState* saved = arena.alloc_array<VirtState>(nv_virt).data()) {
                std::memcpy(saved, cur_vs, nv_virt * sizeof(VirtState));
                out_vs[b] = saved;
            }
        }
        blk_visited[b] = 1u;
        blk.inst_head = nhead;
        blk.inst_count = static_cast<uint32_t>(new_insts.size()) - nhead;

        const uint32_t total_ea = static_cast<uint32_t>(blk.edge0_argc) + blk.edge1_argc;
        for (uint32_t k = 0; k < total_ea && blk.edge_arg_off + k < g.edge_args.size(); ++k) {
            g.edge_args[blk.edge_arg_off + k] = chase_val_alias(sub, g.edge_args[blk.edge_arg_off + k]);
        }
    }

    for (BlockId b = 0u; b < nb; ++b) {
        if (!blk_visited[b]) { g.blocks[b].flags |= block_flags::BF_DEAD; g.blocks[b].inst_head = 0u; g.blocks[b].inst_count = 0u; }
    }
    if (g.unit) {
        for (const auto& ld : g.local_dicts) {
            if (!ld.escaped) { record_intrinsic(g.unit, 1u, "unboxed_local_dict", "stria::ordered_map"); break; }
        }
    }
    g.insts.clear();
    (void)g.insts.append(new_insts.span());
}

} // namespace v16
