// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#include "speculative_env.hpp"

namespace v16 {

using namespace v16::substrate;

namespace {

struct KnaFact {
    uint16_t type_id = 0u;
    uint8_t non_null = 0u;
    uint8_t has_ci64 = 0u;
    uint8_t has_cf64 = 0u;
    uint8_t is_unshadowed_name = 0u;
    uint32_t unshadowed_epoch = 0u;
    int64_t ci64 = 0;
    double cf64 = 0.0;
    PyObject* const_py = nullptr;
};

struct GvnKey {
    uint8_t op = 0u, sub_op = 0u;
    ValId a = INVALID_VAL, b = INVALID_VAL, c = INVALID_VAL;
    int32_t imm = 0;
    [[nodiscard]] bool operator==(const GvnKey& o) const noexcept {
        return op == o.op && sub_op == o.sub_op && a == o.a && b == o.b && c == o.c && imm == o.imm;
    }
};

struct GvnKeyHash {
    [[nodiscard]] uint64_t operator()(const GvnKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.op) << 56) ^ (static_cast<uint64_t>(k.sub_op) << 48) ^
                     (static_cast<uint64_t>(k.a) << 32) ^ (static_cast<uint64_t>(k.b) << 16) ^ k.c;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.imm)) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 27);
    }
};

struct LoadKey {
    ValId base = INVALID_VAL;
    int32_t off = 0;
    uint32_t epoch = 0u;
    uint8_t kind = 0u; // 0=LoadSlot, 1=SeqLenFast, 2=LoadVirtualField
    [[nodiscard]] bool operator==(const LoadKey& o) const noexcept {
        return base == o.base && off == o.off && epoch == o.epoch && kind == o.kind;
    }
};

struct LoadKeyHash {
    [[nodiscard]] uint64_t operator()(const LoadKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.base) << 40) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k.off)) << 8) ^ k.kind;
        h ^= static_cast<uint64_t>(k.epoch) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 30; h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    }
};

struct CondEdgeFact {
    ValId target = INVALID_VAL;
    uint16_t narrowed_type_id = 0u;
    uint8_t set_non_null = 0u;
    uint8_t active = 0u;
};

struct FactUndo {
    ValId v = INVALID_VAL;
    KnaFact prev{};
};

template <typename T>
[[nodiscard]] bool eval_cmp(CondCode cc, T a, T b) noexcept {
    switch (cc) {
        case CondCode::Eq: return a == b;
        case CondCode::Ne: return a != b;
        case CondCode::Lt: return a < b;
        case CondCode::Le: return a <= b;
        case CondCode::Gt: return a > b;
        case CondCode::Ge: return a >= b;
        default: return false;
    }
}

} // namespace

void run_mid_bbv_opt(MidGraph& g) noexcept {
    if (!g.arena || g.blocks.empty() || g.oom()) return;
    CompileArena& arena = *g.arena;

    ArenaVec<BlockId> rpo(arena);
    compute_rpo_order(g, rpo);
    if (rpo.empty() || arena.oom()) return;

    const size_t nv = g.vals.size(), nb = g.blocks.size();
    ArenaVec<ValId> alias(arena);
    ArenaVec<KnaFact> facts(arena);
    ArenaVec<MidInst> def_inst(arena), new_insts(arena);
    ArenaVec<uint8_t> has_def(arena);
    ArenaVec<CondEdgeFact> blk_cond_in(arena);
    MidPredGraph pg(arena);
    ArenaVec<BlockId> idom(arena), dom_first(arena), dom_next(arena);
    if (!alias.resize(nv) || !facts.resize(nv) || !def_inst.resize(nv) || !has_def.resize_zeroed(nv) ||
        !blk_cond_in.resize(nb) || !new_insts.reserve(g.insts.size()) || !pg.build(g, rpo, true) ||
        !dom_first.resize(nb, INVALID_BLOCK) || !dom_next.resize(nb, INVALID_BLOCK)) return;

    for (size_t i = 0; i < nv; ++i) {
        alias[i] = static_cast<ValId>(i);
        if ((g.vals[i].flags & val_flags::VF_NON_NULL) != 0u) facts[i].non_null = 1u;
    }

    // Eliminate trivial loop/join block parameters to fixpoint (O(E) via `MidPredGraph`!).
    for (int iter = 0; iter < 8; ++iter) {
        bool changed = false;
        for (BlockId b : rpo) {
            const auto params = g.block_param_span(b);
            for (size_t pi = 0; pi < params.size(); ++pi) {
                const ValId pv = params[pi];
                if (alias[pv] != pv) continue;
                ValId unique_src = INVALID_VAL;
                bool ok = true;
                for (uint32_t pe = pg.head[b]; pe < pg.head[b] + pg.count[b]; ++pe) {
                    const uint32_t tag = static_cast<uint32_t>(pg.entries[pe] & 3ULL);
                    if (tag > 1u) { ok = false; break; }
                    const auto ea = g.edge_arg_span(static_cast<BlockId>(pg.entries[pe] >> 2u), tag);
                    if (pi >= ea.size()) { ok = false; break; }
                    const ValId av = chase_val_alias(alias, ea[pi]);
                    if (av == pv) continue;
                    if (unique_src == INVALID_VAL) unique_src = av;
                    else if (unique_src != av) { ok = false; break; }
                }
                if (ok && unique_src != INVALID_VAL && g.vals[unique_src].rep == g.vals[pv].rep) {
                    alias[pv] = unique_src;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    uint32_t global_epoch = 1u;
    compute_mid_dominators(g, rpo, pg, idom);
    for (size_t ri = rpo.size(); ri-- > 0;) {
        const BlockId b = rpo[ri];
        if (b == g.entry_block || (g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        if (const BlockId p = idom[b]; p != INVALID_BLOCK && p < nb && p != b) { dom_next[b] = dom_first[p]; dom_first[p] = b; }
    }

    ArenaVec<FactUndo> undo_log(arena);
    auto set_fact = [&](ValId v) noexcept -> KnaFact& {
        (void)undo_log.push_back(FactUndo{v, facts[v]});
        return facts[v];
    };

    struct DfsFrame {
        BlockId blk = INVALID_BLOCK;
        uint32_t undo_mark = 0u;
        uint32_t in_epoch = 1u;
        uint8_t exiting = 0u;
    };
    ArenaVec<DfsFrame> dfs(arena);
    ArenaVec<uint8_t> visited(arena);
    if (!visited.resize_zeroed(nb) || !dfs.reserve(rpo.size() * 2u) || !dfs.push_back(DfsFrame{g.entry_block, 0u, 1u, 0u})) return;

    while (!dfs.empty()) {
        const DfsFrame fr = dfs.back();
        dfs.pop_back();
        if (fr.exiting) {
            while (undo_log.size() > fr.undo_mark) {
                const FactUndo u = undo_log.back();
                undo_log.pop_back();
                facts[u.v] = u.prev;
            }
            continue;
        }
        const BlockId b = fr.blk;
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const uint32_t undo_mark = static_cast<uint32_t>(undo_log.size());
        if (!dfs.push_back(DfsFrame{b, undo_mark, fr.in_epoch, 1u})) return;

        uint32_t cur_epoch = fr.in_epoch;
        if (pg.count[b] > 1u || (blk.flags & block_flags::BF_LOOP_HEADER) != 0u) cur_epoch = ++global_epoch;

        // Apply Julia CondFact narrowing from dominating single-predecessor branch edge (scoped to dom-tree subtree!).
        if (pg.count[b] == 1u && blk_cond_in[b].active && blk_cond_in[b].target < nv) {
            const ValId tv = chase_val_alias(alias, blk_cond_in[b].target);
            if (blk_cond_in[b].set_non_null) set_fact(tv).non_null = 1u;
            if (blk_cond_in[b].narrowed_type_id != 0u) set_fact(tv).type_id = blk_cond_in[b].narrowed_type_id;
        }

        ArenaHashMap<GvnKey, ValId, GvnKeyHash> gvn(arena);
        ArenaHashMap<LoadKey, ValId, LoadKeyHash> load_tbl(arena);
        const uint32_t new_head = static_cast<uint32_t>(new_insts.size());

        for (MidInst inst : g.block_insts(b)) {
            for_each_inst_use(g, inst, [&](ValId& v) noexcept { v = chase_val_alias(alias, v); });

            if (inst.op == MidOp::Copy && inst.dst != INVALID_VAL && inst.a != INVALID_VAL &&
                g.vals[inst.dst].rep == g.vals[inst.a].rep) {
                alias[inst.dst] = inst.a;
                continue;
            }

            if (inst.op == MidOp::ConstI64 && inst.dst < nv && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.const_i64_pool.size()) {
                auto& f = set_fact(inst.dst); f.has_ci64 = 1u; f.ci64 = g.const_i64_pool[static_cast<size_t>(inst.imm)];
            } else if (inst.op == MidOp::ConstBool && inst.dst < nv) {
                auto& f = set_fact(inst.dst); f.has_ci64 = 1u; f.ci64 = inst.imm ? 1 : 0;
            } else if (inst.op == MidOp::ConstF64 && inst.dst < nv && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.const_f64_pool.size()) {
                auto& f = set_fact(inst.dst); f.has_cf64 = 1u; f.cf64 = g.const_f64_pool[static_cast<size_t>(inst.imm)];
            } else if (inst.op == MidOp::ConstPyObj && inst.dst < nv && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.const_py_pool.size()) {
                PyObject* co = g.const_py_pool[static_cast<size_t>(inst.imm)];
                auto& f = set_fact(inst.dst);
                f.const_py = co;
                f.non_null = (co != nullptr) ? 1u : 0u;
                if (co) f.type_id = g.intern_type(Py_TYPE(co));
            }

            // Guard elimination via dominator-scoped KnaFact
            if (inst.op == MidOp::GuardType && inst.a < nv) {
                const uint16_t want = static_cast<uint16_t>(inst.imm);
                if (facts[inst.a].type_id == want && want != 0u) continue;
                auto& f = set_fact(inst.a); f.type_id = want; f.non_null = 1u;
            } else if (inst.op == MidOp::GuardNotNull && inst.a < nv) {
                if (facts[inst.a].non_null != 0u) continue;
                set_fact(inst.a).non_null = 1u;
            } else if (inst.op == MidOp::GuardMethodUnshad && inst.a < nv && inst.sub_op == 0u) {
                if (facts[inst.a].unshadowed_epoch == cur_epoch &&
                    facts[inst.a].is_unshadowed_name == static_cast<uint8_t>(inst.b & 0xFFu)) continue;
                auto& f = set_fact(inst.a);
                f.unshadowed_epoch = cur_epoch;
                f.is_unshadowed_name = static_cast<uint8_t>(inst.b & 0xFFu);
            }

            // Constant folding (I64 / F64 / Bool / PyIsOp / PyIsExactType / M1 quasiconstant)
            bool folded = false;
            auto fold_i64 = [&](int64_t v) noexcept {
                inst.op = MidOp::ConstI64; inst.a = inst.b = INVALID_VAL; inst.imm = g.add_const_i64(v);
                auto& f = set_fact(inst.dst); f.has_ci64 = 1u; f.ci64 = v; folded = true;
            };
            auto fold_bool = [&](bool bv) noexcept {
                inst.op = MidOp::ConstBool; inst.a = inst.b = INVALID_VAL; inst.imm = bv ? 1 : 0;
                auto& f = set_fact(inst.dst); f.has_ci64 = 1u; f.ci64 = inst.imm; folded = true;
            };
            if (inst.dst != INVALID_VAL && inst.dst < nv) {
                const bool a_ci = (inst.a < nv && facts[inst.a].has_ci64 != 0u);
                const bool b_ci = (inst.b < nv && facts[inst.b].has_ci64 != 0u);
                const bool a_cf = (inst.a < nv && facts[inst.a].has_cf64 != 0u);
                const bool b_cf = (inst.b < nv && facts[inst.b].has_cf64 != 0u);

                if (a_ci && b_ci) {
                    const int64_t av = facts[inst.a].ci64, bv = facts[inst.b].ci64;
                    int64_t res = 0;
                    if (inst.op == MidOp::CmpI64) fold_bool(eval_cmp(static_cast<CondCode>(inst.sub_op), av, bv));
                    else {
                        bool ok_i = false;
                        switch (inst.op) {
                            case MidOp::AddI64: res = av + bv; ok_i = true; break;
                            case MidOp::SubI64: res = av - bv; ok_i = true; break;
                            case MidOp::MulI64: res = av * bv; ok_i = true; break;
                            case MidOp::AddI64Ovf: ok_i = !__builtin_add_overflow(av, bv, &res); break;
                            case MidOp::SubI64Ovf: ok_i = !__builtin_sub_overflow(av, bv, &res); break;
                            case MidOp::MulI64Ovf: ok_i = !__builtin_mul_overflow(av, bv, &res); break;
                            case MidOp::BitAndI64: res = av & bv; ok_i = true; break;
                            case MidOp::BitOrI64: res = av | bv; ok_i = true; break;
                            case MidOp::BitXorI64: res = av ^ bv; ok_i = true; break;
                            case MidOp::MinI64: res = (av < bv) ? av : bv; ok_i = true; break;
                            case MidOp::MaxI64: res = (av > bv) ? av : bv; ok_i = true; break;
                            default: break;
                        }
                        if (ok_i) fold_i64(res);
                    }
                } else if (a_ci) {
                    const int64_t av = facts[inst.a].ci64;
                    if (inst.op == MidOp::NegI64 || (inst.op == MidOp::NegI64Ovf && av != INT64_MIN)) fold_i64(-av);
                    else if (inst.op == MidOp::InvertI64) fold_i64(~av);
                    else if (inst.op == MidOp::ToBoolPure) fold_bool(av != 0);
                    else if (inst.op == MidOp::CvtI64ToF64) {
                        const double dv = static_cast<double>(av);
                        inst.op = MidOp::ConstF64; inst.a = INVALID_VAL; inst.imm = g.add_const_f64(dv);
                        auto& f = set_fact(inst.dst); f.has_cf64 = 1u; f.cf64 = dv; folded = true;
                    }
                } else if (a_cf && b_cf && inst.op == MidOp::CmpF64) {
                    fold_bool(eval_cmp(static_cast<CondCode>(inst.sub_op), facts[inst.a].cf64, facts[inst.b].cf64));
                } else if (inst.op == MidOp::PyIsOp && inst.a < nv && inst.b < nv) {
                    PyObject* pa = facts[inst.a].const_py; PyObject* pb = facts[inst.b].const_py;
                    const bool inv = (inst.sub_op != 0u);
                    if (pa && pb) fold_bool(inv ? (pa != pb) : (pa == pb));
                    else if (pb == Py_None && facts[inst.a].type_id != 0u &&
                             g.type_table[facts[inst.a].type_id] != Py_TYPE(Py_None)) fold_bool(inv);
                } else if (inst.op == MidOp::LoadSubscr && g.unit && inst.a < nv && inst.b < nv &&
                           facts[inst.a].const_py && facts[inst.b].const_py) {
                    if (QuasiConstResult qr = spec_resolve_quasiconst_subscr(facts[inst.a].const_py, facts[inst.b].const_py, *g.unit);
                        qr.ok && qr.value) {
                        PyObject* keep = g.keep_py_ref(qr.value); Py_DECREF(qr.value);
                        inst.op = MidOp::ConstPyObj; inst.a = inst.b = INVALID_VAL; inst.imm = g.add_const_py(keep);
                        auto& f = set_fact(inst.dst);
                        f.const_py = keep; f.non_null = 1u;
                        f.type_id = g.intern_type(Py_TYPE(keep)); folded = true;
                    }
                }
            }

            // Load elimination & Store-to-Load forwarding keyed by O(1) `cur_epoch`
            if (!folded && inst.dst != INVALID_VAL &&
                (inst.op == MidOp::LoadSlot || inst.op == MidOp::SeqLenFast || inst.op == MidOp::LoadVirtualField)) {
                const uint8_t lk_kind = (inst.op == MidOp::LoadSlot) ? 0u : (inst.op == MidOp::SeqLenFast ? 1u : 2u);
                const uint32_t lk_ep = (inst.op == MidOp::LoadVirtualField && inst.a < nv && g.vals[inst.a].rep == RepKind::VirtualTuple) ? 0u : cur_epoch;
                const LoadKey lk{inst.a, inst.imm, lk_ep, lk_kind};
                if (const ValId* prev = load_tbl.find(lk); prev && g.vals[*prev].rep == g.vals[inst.dst].rep) {
                    alias[inst.dst] = *prev;
                    continue;
                }
                (void)load_tbl.insert(lk, inst.dst);
            }

            // Pure GVN / CSE
            if (!folded && inst.dst != INVALID_VAL && mid_op_is_pure(inst.op) && inst.op != MidOp::ConstNull) {
                ValId ka = inst.a, kb = inst.b;
                if ((mid_op_flags(inst.op) & mid_flags::MOF_COMMUTATIVE) != 0u && ka > kb) std::swap(ka, kb);
                const GvnKey gk{static_cast<uint8_t>(inst.op), inst.sub_op, ka, kb, inst.c, inst.imm};
                if (const ValId* hit = gvn.find(gk); hit && g.vals[*hit].rep == g.vals[inst.dst].rep) {
                    alias[inst.dst] = *hit;
                    continue;
                }
                (void)gvn.insert(gk, inst.dst);
            }

            // Effect epoch invalidation + Store-to-Load forwarding
            if (mid_eff::invalidates_heap_loads(mid_op_effects(inst.op))) {
                cur_epoch = ++global_epoch;
                if (inst.op == MidOp::StoreSlot && inst.a < nv && inst.b < nv) {
                    (void)load_tbl.insert(LoadKey{inst.a, inst.imm, cur_epoch, 0u}, inst.b);
                }
            }
            if (inst.op == MidOp::StoreVirtualField && inst.a < nv && inst.b < nv) {
                const uint32_t vf_ep = (g.vals[inst.a].rep == RepKind::VirtualTuple) ? 0u : cur_epoch;
                (void)load_tbl.insert(LoadKey{inst.a, inst.imm, vf_ep, 2u}, inst.b);
            }

            // Branch specialization & CondFact extraction
            if (inst.op == MidOp::BranchIf && inst.a < nv) {
                if (facts[inst.a].has_ci64 != 0u) {
                    const bool take0 = (facts[inst.a].ci64 != 0);
                    const BlockId target = take0 ? blk.succ0 : blk.succ1;
                    if (!take0) {
                        if (blk.edge1_argc > 0u) {
                            const uint32_t new_off = static_cast<uint32_t>(g.edge_args.size());
                            for (uint8_t k = 0; k < blk.edge1_argc; ++k) (void)g.edge_args.push_back(g.edge_args[blk.edge_arg_off + blk.edge0_argc + k]);
                            blk.edge_arg_off = new_off;
                        }
                        blk.edge0_argc = blk.edge1_argc;
                    }
                    blk.edge1_argc = 0u; blk.succ0 = target; blk.succ1 = INVALID_BLOCK;
                    inst.op = MidOp::Jump; inst.a = INVALID_VAL; inst.imm = static_cast<int32_t>(target);
                } else if (has_def[inst.a]) {
                    const MidInst& cd = def_inst[inst.a];
                    if (cd.op == MidOp::PyIsOp && cd.b < nv && facts[cd.b].const_py == Py_None) {
                        const BlockId nn_blk = (cd.sub_op != 0u) ? blk.succ0 : blk.succ1;
                        if (nn_blk != INVALID_BLOCK && nn_blk < nb && pg.count[nn_blk] == 1u) blk_cond_in[nn_blk] = CondEdgeFact{cd.a, 0u, 1u, 1u};
                    } else if (cd.op == MidOp::CmpI64) {
                        inst.op = MidOp::BranchCmpI64; inst.sub_op = cd.sub_op;
                        inst.a = chase_val_alias(alias, cd.a); inst.b = chase_val_alias(alias, cd.b);
                    }
                }
            }

            if (inst.dst != INVALID_VAL && inst.dst < nv) { def_inst[inst.dst] = inst; has_def[inst.dst] = 1u; }
            if (!new_insts.push_back(inst)) return;
        }

        visited[b] = 1u;
        blk.inst_head = new_head;
        blk.inst_count = static_cast<uint32_t>(new_insts.size()) - new_head;

        // Push dom-tree children in reverse order so stack pops them in RPO order!
        ArenaVec<BlockId> ch(arena);
        for (BlockId c = dom_first[b]; c != INVALID_BLOCK; c = dom_next[c]) (void)ch.push_back(c);
        for (size_t ci = ch.size(); ci-- > 0;) {
            if (!dfs.push_back(DfsFrame{ch[ci], 0u, cur_epoch, 0u})) return;
        }
    }

    for (BlockId b = 0u; b < nb; ++b) {
        if (!visited[b]) { g.blocks[b].flags |= block_flags::BF_DEAD; g.blocks[b].inst_head = 0u; g.blocks[b].inst_count = 0u; }
    }
    g.insts.clear();
    (void)g.insts.append(new_insts.span());

    // Resolve edge-arg aliases & Pure Dead-Code Elimination
    ArenaVec<uint32_t> use_cnt(arena);
    ArenaVec<MidInst> dce_insts(arena);
    if (!use_cnt.resize_zeroed(nv) || !dce_insts.reserve(g.insts.size())) return;
    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            for_each_inst_use(g, g.insts[blk.inst_head + k], [&](ValId& u) noexcept { if (u != INVALID_VAL && u < nv) ++use_cnt[u]; });
        }
        const uint32_t tot_ea = static_cast<uint32_t>(blk.edge0_argc) + blk.edge1_argc;
        for (uint32_t k = 0; k < tot_ea && blk.edge_arg_off + k < g.edge_args.size(); ++k) {
            const ValId ev = chase_val_alias(alias, g.edge_args[blk.edge_arg_off + k]);
            g.edge_args[blk.edge_arg_off + k] = ev;
            if (ev != INVALID_VAL && ev < nv) ++use_cnt[ev];
        }
    }
    for (BlockId b = 0u; b < nb; ++b) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const uint32_t nhead = static_cast<uint32_t>(dce_insts.size());
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            const MidInst& inst = g.insts[blk.inst_head + k];
            const bool pure_dce =
                inst.dst != INVALID_VAL && inst.dst < nv && use_cnt[inst.dst] == 0u &&
                mid_op_effects(inst.op) == mid_eff::EFF_NONE &&
                (mid_op_flags(inst.op) & (mid_flags::MOF_TERMINATOR | mid_flags::MOF_GUARD | mid_flags::MOF_CALL)) == 0u &&
                inst.op != MidOp::Param && inst.op != MidOp::PyUnpackSeq;
            if (!pure_dce && !dce_insts.push_back(inst)) return;
        }
        blk.inst_head = nhead;
        blk.inst_count = static_cast<uint32_t>(dce_insts.size()) - nhead;
    }
    g.insts.clear();
    (void)g.insts.append(dce_insts.span());
}

} // namespace v16
