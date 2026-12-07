// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace v16 {

using namespace v16::substrate;

bool MidPredGraph::build(const MidGraph& g, const ArenaVec<BlockId>& rpo, bool) noexcept {
    const size_t nb = g.blocks.size();
    if (!head.resize_zeroed(nb) || !count.resize_zeroed(nb)) return false;
    auto visit_edges = [&](auto&& fn) noexcept {
        for (BlockId b : rpo) {
            const auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            if (blk.succ0 != INVALID_BLOCK && blk.succ0 < nb) fn(b, blk.succ0, 0u);
            if (blk.succ1 != INVALID_BLOCK && blk.succ1 < nb) fn(b, blk.succ1, 1u);
        }
    };
    visit_edges([&](BlockId, BlockId dst, uint32_t) noexcept { ++count[dst]; });
    uint32_t sum = 0u;
    for (BlockId b = 0u; b < nb; ++b) { head[b] = sum; sum += count[b]; }
    ArenaVec<uint32_t> cur(*g.arena);
    if (!entries.resize_zeroed(sum) || !cur.resize(nb)) return false;
    for (BlockId b = 0u; b < nb; ++b) cur[b] = head[b];
    visit_edges([&](BlockId src, BlockId dst, uint32_t tag) noexcept { entries[cur[dst]++] = (static_cast<uint64_t>(src) << 2u) | tag; });
    return true;
}

bool mid_dominates(const ArenaVec<BlockId>& idom, BlockId a, BlockId b) noexcept {
    int guard = 0;
    while (b != INVALID_BLOCK && b < idom.size() && guard++ < 4096) {
        if (b == a) return true;
        if (idom[b] == b) break;
        b = idom[b];
    }
    return false;
}

void compute_mid_dominators(const MidGraph& g, const ArenaVec<BlockId>& rpo,
                            const MidPredGraph& pg, ArenaVec<BlockId>& idom) noexcept {
    const size_t nb = g.blocks.size();
    ArenaVec<uint32_t> rpo_num(*g.arena);
    if (!idom.resize(nb, INVALID_BLOCK) || !rpo_num.resize(nb, 0xFFFFFFFFu)) return;
    for (uint32_t i = 0; i < rpo.size(); ++i) rpo_num[rpo[i]] = i;
    idom[g.entry_block] = g.entry_block;

    auto intersect = [&](BlockId b1, BlockId b2) noexcept -> BlockId {
        int guard = 0;
        while (b1 != b2 && guard++ < 4096) {
            while (rpo_num[b1] > rpo_num[b2]) b1 = idom[b1];
            while (rpo_num[b2] > rpo_num[b1]) b2 = idom[b2];
        }
        return b1;
    };

    bool changed = true;
    for (int iter = 0; changed && iter < 64; ++iter) {
        changed = false;
        for (BlockId b : rpo) {
            if (b == g.entry_block) continue;
            BlockId new_idom = INVALID_BLOCK;
            for (uint32_t pe = pg.head[b]; pe < pg.head[b] + pg.count[b]; ++pe) {
                const BlockId p = static_cast<BlockId>(pg.entries[pe] >> 2u);
                if (idom[p] == INVALID_BLOCK) continue;
                new_idom = (new_idom == INVALID_BLOCK) ? p : intersect(p, new_idom);
            }
            if (new_idom != INVALID_BLOCK && idom[b] != new_idom) {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
}

namespace {

[[nodiscard]] bool is_add_i64(MidOp op) noexcept { return op == MidOp::AddI64 || op == MidOp::AddI64Ovf; }
[[nodiscard]] bool is_sub_i64(MidOp op) noexcept { return op == MidOp::SubI64 || op == MidOp::SubI64Ovf; }
[[nodiscard]] bool is_mul_i64(MidOp op) noexcept { return op == MidOp::MulI64 || op == MidOp::MulI64Ovf; }
[[nodiscard]] bool is_sar_i64(MidOp op) noexcept { return op == MidOp::SarI64 || op == MidOp::SarI64Unchecked; }

template <typename Fn>
bool for_each_pred(const MidPredGraph& pg, BlockId b, Fn&& fn) noexcept {
    for (uint32_t pe = pg.head[b]; pe < pg.head[b] + pg.count[b]; ++pe) {
        if (!fn(static_cast<BlockId>(pg.entries[pe] >> 2u), static_cast<uint32_t>(pg.entries[pe] & 3ULL))) return false;
    }
    return true;
}

template <typename Fn>
void for_each_non_body_use(MidGraph& g, const ArenaVec<uint8_t>& in_body, size_t max_nb, Fn&& fn) noexcept {
    for (BlockId ob = 0u; ob < max_nb; ++ob) {
        if (in_body[ob] || (g.blocks[ob].flags & block_flags::BF_DEAD) != 0u) continue;
        const auto& oblk = g.blocks[ob];
        for (uint32_t k = 0; k < oblk.inst_count; ++k) for_each_inst_use(g, g.insts[oblk.inst_head + k], fn);
        const uint32_t tot_ea = static_cast<uint32_t>(oblk.edge0_argc) + oblk.edge1_argc;
        for (uint32_t k = 0; k < tot_ea && oblk.edge_arg_off + k < g.edge_args.size(); ++k) fn(g.edge_args[oblk.edge_arg_off + k]);
    }
}

[[nodiscard]] Interval128 iv_range(int64_t lo, int64_t hi) noexcept {
    return Interval128{static_cast<__int128>(lo), static_cast<__int128>(hi), lo <= hi};
}
[[nodiscard]] Interval128 iv_const(int64_t v) noexcept { return iv_range(v, v); }
[[nodiscard]] Interval128 iv_add(const Interval128& a, const Interval128& b) noexcept {
    return (a.valid && b.valid) ? Interval128{a.lo + b.lo, a.hi + b.hi, true} : Interval128{};
}
[[nodiscard]] Interval128 iv_sub(const Interval128& a, const Interval128& b) noexcept {
    return (a.valid && b.valid) ? Interval128{a.lo - b.hi, a.hi - b.lo, true} : Interval128{};
}
[[nodiscard]] Interval128 iv_mul(const Interval128& a, const Interval128& b) noexcept {
    if (!a.valid || !b.valid || !a.fits_i64() || !b.fits_i64()) return {};
    const __int128 p0 = a.lo * b.lo, p1 = a.lo * b.hi, p2 = a.hi * b.lo, p3 = a.hi * b.hi;
    return Interval128{std::min(std::min(p0, p1), std::min(p2, p3)), std::max(std::max(p0, p1), std::max(p2, p3)), true};
}
void merge_iv(Interval128& dst, const Interval128& src) noexcept {
    if (!src.valid) return;
    if (!dst.valid) { dst = src; return; }
    dst.lo = std::min(dst.lo, src.lo);
    dst.hi = std::max(dst.hi, src.hi);
}

// Verify that `iv` (at `iv_pi` in `li.header` params) updates monotonically on EVERY back-edge into `li.header`.
// Returns min proven step (>= 1 if `require_positive`, else >= 0), or -1 if unverified.
int64_t verify_iv_backedge_min_step(const MidGraph& g, const LoopInfo& li, const MidPredGraph& pg,
                                    const ArenaVec<const MidInst*>& def_of, ValId iv, size_t iv_pi,
                                    size_t nv, bool require_positive) noexcept {
    int64_t min_step = INT64_MAX;
    bool saw_be = false;
    const bool ok = for_each_pred(pg, li.header, [&](BlockId p, uint32_t tag) noexcept {
        if (p == li.preheader) return true;
        if (tag > 1u) return false;
        saw_be = true;
        const auto ea = g.edge_arg_span(p, tag);
        if (iv_pi >= ea.size()) return false;
        const ValId next_v = ea[iv_pi];
        if (next_v == iv) {
            if (require_positive) return false;
            min_step = std::min<int64_t>(min_step, 0);
            return true;
        }
        const MidInst* ui = (next_v < nv) ? def_of[next_v] : nullptr;
        if (!ui || !is_add_i64(ui->op) || (ui->a != iv && ui->b != iv)) return false;
        const ValId sv = (ui->a == iv) ? ui->b : ui->a;
        if (sv >= nv) return false;
        int64_t step_lo = -1;
        if ((g.vals[sv].flags & val_flags::VF_CONST_VAL) != 0u && g.vals[sv].extra_id < g.const_i64_pool.size())
            step_lo = g.const_i64_pool[g.vals[sv].extra_id];
        else if (g.val_intervals[sv].valid && g.val_intervals[sv].fits_i64())
            step_lo = static_cast<int64_t>(g.val_intervals[sv].lo);
        else return false;
        if (step_lo < (require_positive ? 1 : 0)) return false;
        min_step = std::min(min_step, step_lo);
        return true;
    });
    return (ok && saw_be) ? min_step : -1;
}

// Compute tight upper trip count bound for a canonical `BranchCmpI64(Lt/Le, iv, stop)` loop; -1 if unknown.
__int128 compute_loop_trip_bound(const MidGraph& g, const LoopInfo& li, const MidPredGraph& pg,
                                 const ArenaVec<const MidInst*>& def_of, size_t nv, __int128 max_cap) noexcept {
    const size_t nb = g.blocks.size();
    if (li.header >= nb || li.preheader == INVALID_BLOCK || li.preheader >= nb) return -1;
    const auto hinsts = g.block_insts(li.header);
    if (hinsts.empty() || hinsts.back().op != MidOp::BranchCmpI64) return -1;
    const auto& ht = hinsts.back();
    const auto hcc = static_cast<CondCode>(ht.sub_op);
    if (hcc != CondCode::Lt && hcc != CondCode::Le) return -1;
    const auto hparams = g.block_param_span(li.header);
    const auto& pre = g.blocks[li.preheader];
    const auto pargs = g.edge_arg_span(li.preheader, (pre.succ0 == li.header) ? 0u : 1u);
    if (hparams.size() != pargs.size()) return -1;
    size_t iv_pi = hparams.size();
    Interval128 iv_init{}, stop_iv = (ht.b < nv) ? g.val_intervals[ht.b] : Interval128{};
    for (size_t pi = 0; pi < hparams.size(); ++pi) {
        if (hparams[pi] == ht.a && pargs[pi] < nv) { iv_init = g.val_intervals[pargs[pi]]; iv_pi = pi; break; }
    }
    if (iv_pi >= hparams.size() || !iv_init.valid || !stop_iv.valid) return -1;
    if (verify_iv_backedge_min_step(g, li, pg, def_of, ht.a, iv_pi, nv, true) < 1) return -1;
    const __int128 rt = (stop_iv.hi - iv_init.lo) + (hcc == CondCode::Le ? 1 : 0);
    return (rt >= 0 && rt <= max_cap) ? rt : -1;
}

// Evaluate one ALU instruction's Interval128 and downgrade proven-safe Ovf/Shift ops!
void eval_alu_interval(MidGraph& g, MidInst& inst, size_t nv) noexcept {
    const ValId d = inst.dst;
    const Interval128 ia = (inst.a < nv) ? g.val_intervals[inst.a] : Interval128{};
    const Interval128 ib = (inst.b < nv) ? g.val_intervals[inst.b] : Interval128{};
    auto apply_ovf = [&](const Interval128& r, MidOp non_ovf) noexcept {
        if (d < nv && r.valid) g.val_intervals[d] = r;
        if (r.fits_i64()) inst.op = non_ovf;
    };
    switch (inst.op) {
        case MidOp::AddI64: case MidOp::AddI64Ovf: apply_ovf(iv_add(ia, ib), MidOp::AddI64); break;
        case MidOp::SubI64: case MidOp::SubI64Ovf: apply_ovf(iv_sub(ia, ib), MidOp::SubI64); break;
        case MidOp::MulI64: case MidOp::MulI64Ovf: apply_ovf(iv_mul(ia, ib), MidOp::MulI64); break;
        case MidOp::NegI64: case MidOp::NegI64Ovf:
            if (ia.valid) apply_ovf(Interval128{-ia.hi, -ia.lo, true}, MidOp::NegI64);
            break;
        case MidOp::AbsI64: case MidOp::AbsI64Ovf:
            if (ia.valid && ia.lo > Interval128::I64_MIN_128 && ia.hi <= Interval128::I64_MAX_128) {
                const __int128 mlo = (ia.lo >= 0) ? ia.lo : (ia.hi <= 0 ? -ia.hi : 0);
                const __int128 mhi = std::max(ia.lo < 0 ? -ia.lo : ia.lo, ia.hi < 0 ? -ia.hi : ia.hi);
                apply_ovf(Interval128{mlo, mhi, true}, MidOp::AbsI64);
            }
            break;
        case MidOp::BitOrI64: case MidOp::BitXorI64:
            if (ia.valid && ib.valid) {
                const __int128 m = std::max(std::max(ia.lo < 0 ? -ia.lo : ia.lo, ia.hi < 0 ? -ia.hi : ia.hi),
                                            std::max(ib.lo < 0 ? -ib.lo : ib.lo, ib.hi < 0 ? -ib.hi : ib.hi));
                if (m < (1LL << 58)) {
                    uint64_t bound = 1ULL;
                    while (bound <= static_cast<uint64_t>(m)) bound <<= 1u;
                    const int64_t bs = static_cast<int64_t>(bound);
                    if (d < nv) g.val_intervals[d] = iv_range((ia.lo >= 0 && ib.lo >= 0) ? 0 : -bs, bs - 1);
                }
            }
            break;
        case MidOp::ModI64:
            if (d < nv && ib.is_const() && ib.lo > 0) g.val_intervals[d] = iv_range(0, static_cast<int64_t>(ib.lo - 1));
            break;
        case MidOp::BitAndI64:
            if (d < nv) {
                if (ib.is_const() && ib.lo >= 0 && ib.lo <= Interval128::I64_MAX_128) g.val_intervals[d] = Interval128{0, ib.lo, true};
                else if (ia.is_const() && ia.lo >= 0 && ia.lo <= Interval128::I64_MAX_128) g.val_intervals[d] = Interval128{0, ia.lo, true};
            }
            break;
        case MidOp::SarI64: case MidOp::SarI64Unchecked:
            if (ib.valid && ib.lo >= 0 && ib.hi <= 63) {
                inst.op = MidOp::SarI64Unchecked;
                if (d < nv && ia.valid && ib.is_const() && ia.fits_i64()) {
                    const int sh = static_cast<int>(ib.lo);
                    g.val_intervals[d] = iv_range(static_cast<int64_t>(ia.lo) >> sh, static_cast<int64_t>(ia.hi) >> sh);
                }
            }
            break;
        case MidOp::ShlI64: case MidOp::ShlI64Unchecked:
            if (ia.valid && ia.fits_i64() && ib.valid && ib.lo >= 0 && ib.hi <= 62) {
                const __int128 mlo = static_cast<__int128>(1) << static_cast<int>(ib.lo);
                const __int128 mhi = static_cast<__int128>(1) << static_cast<int>(ib.hi);
                apply_ovf(Interval128{(ia.lo < 0) ? (ia.lo * mhi) : (ia.lo * mlo), (ia.hi >= 0) ? (ia.hi * mhi) : (ia.hi * mlo), true}, MidOp::ShlI64Unchecked);
            }
            break;
        case MidOp::MinI64:
            if (d < nv && ia.valid && ib.valid) g.val_intervals[d] = Interval128{std::min(ia.lo, ib.lo), std::min(ia.hi, ib.hi), true};
            break;
        case MidOp::MaxI64:
            if (d < nv && ia.valid && ib.valid) g.val_intervals[d] = Interval128{std::max(ia.lo, ib.lo), std::max(ia.hi, ib.hi), true};
            break;
        default: break;
    }
}

void propagate_vt_field_interval(MidGraph& g, const ArenaVec<BlockId>& rpo, ValId vt_id, int32_t fidx, ValId dst, size_t nv) noexcept {
    for (BlockId sb : rpo) {
        if ((g.blocks[sb].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& si : g.block_insts(sb)) {
            if (si.op == MidOp::StoreVirtualField && si.a == vt_id && si.imm == fidx && si.b < nv && g.val_intervals[si.b].valid) {
                g.val_intervals[dst] = g.val_intervals[si.b];
                return;
            }
        }
    }
}

void propagate_edge_val_map(const MidGraph& g, const ArenaVec<BlockId>& rpo, ArenaVec<ValId>& m, int passes) noexcept {
    const size_t nv = g.vals.size(), nb = g.blocks.size();
    for (int rp = 0; rp < passes; ++rp) {
        for (BlockId b : rpo) {
            const auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            BlockId succs[2] = {blk.succ0, blk.succ1};
            for (uint32_t si = 0; si < 2u; ++si) {
                if (succs[si] == INVALID_BLOCK || succs[si] >= nb) continue;
                const auto ps = g.block_param_span(succs[si]), ea = g.edge_arg_span(b, si);
                for (size_t k = 0; k < ps.size() && k < ea.size(); ++k) {
                    if (ea[k] < nv && ps[k] < nv && m[ea[k]] != INVALID_VAL && m[ps[k]] == INVALID_VAL) m[ps[k]] = m[ea[k]];
                }
            }
        }
    }
}

[[nodiscard]] bool is_immutable_len_seq(const MidGraph& g, ValId seq) noexcept {
    if (seq == INVALID_VAL || seq >= g.vals.size()) return false;
    if (g.vals[seq].rep == RepKind::Span) return true;
    if ((g.vals[seq].flags & val_flags::VF_EXACT_TYPE) == 0u) return false;
    const PyTypeObject* tp = g.type_of(seq);
    return tp == &PyTuple_Type || tp == &PyBytes_Type || tp == &PyUnicode_Type;
}

[[nodiscard]] bool op_can_resize_mutable_seq(const MidGraph& g, const MidInst& inst) noexcept {
    const uint8_t eff = mid_op_effects(inst.op);
    if ((eff & (mid_eff::EFF_BARRIER | mid_eff::EFF_MAY_REENTER_PY)) != 0u && !is_pure_native_c(g, inst)) {
        const bool safe_ldict = (inst.op == MidOp::LocalDictIterNext) ||
            ((inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictPop || inst.op == MidOp::LocalDictDel) &&
             (inst.sub_op == static_cast<uint8_t>(LocalDictKind::I64ToI64) ||
              inst.sub_op == static_cast<uint8_t>(LocalDictKind::PairI64ToI64)));
        if (!safe_ldict) return true;
    }
    return inst.op == MidOp::PyListAppend || inst.op == MidOp::PyBytearrayAppend ||
           inst.op == MidOp::PyListPop || inst.op == MidOp::PyDelSubscr || inst.op == MidOp::PyStoreSlice ||
           (inst.op == MidOp::StoreListElem && inst.sub_op != 2u);
}

struct InbFact {
    ValId idx = INVALID_VAL;
    ValId seq = INVALID_VAL;
    BlockId dom_root = INVALID_BLOCK;
};

// Compute Wall-3 Interval128 bounds and upgrade proven-safe I64Ovf / bounds-checked ops!
void run_wall3_interval_analysis(MidGraph& g, const ArenaVec<BlockId>& rpo, const MidPredGraph& pg,
                                 const ArenaVec<BlockId>& idom,
                                 const ArenaVec<ArenaVec<BlockId>*>& loop_bodies) noexcept {
    CompileArena& arena = *g.arena;
    const size_t nv = g.vals.size(), nb = g.blocks.size();
    g.val_intervals.clear();
    ArenaVec<ValId> len_of_seq(arena);
    ArenaVec<BlockId> len_def_blk(arena);
    ArenaVec<uint32_t> len_def_idx(arena);
    ArenaVec<uint8_t> blk_can_resize(arena);
    ArenaVec<const MidInst*> def_of(arena);
    ArenaVec<BlockId> param_def_blk(arena);
    ArenaVec<uint16_t> param_def_idx(arena);
    ArenaVec<InbFact> inb_facts(arena);
    if (!g.val_intervals.resize(nv) || !len_of_seq.resize(nv, INVALID_VAL) ||
        !len_def_blk.resize(nv, INVALID_BLOCK) || !len_def_idx.resize_zeroed(nv) ||
        !blk_can_resize.resize_zeroed(nb) || !def_of.resize(nv, nullptr) ||
        !param_def_blk.resize(nv, INVALID_BLOCK) || !param_def_idx.resize_zeroed(nv)) return;

    bool func_has_mutable_resize = false;
    for (BlockId b : rpo) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        const auto bps = g.block_param_span(b);
        for (size_t pi = 0; pi < bps.size(); ++pi) {
            if (bps[pi] < nv) { param_def_blk[bps[pi]] = b; param_def_idx[bps[pi]] = static_cast<uint16_t>(pi); }
        }
        for (const auto& inst : g.block_insts(b)) {
            if (inst.dst != INVALID_VAL && inst.dst < nv) def_of[inst.dst] = &inst;
            if (op_can_resize_mutable_seq(g, inst)) { blk_can_resize[b] = 1u; func_has_mutable_resize = true; }
        }
    }

    auto mutable_len_still_fresh = [&](ValId len_v, BlockId at_blk, uint32_t at_inst_idx) noexcept -> bool {
        const ValId seq = (len_v < nv) ? len_of_seq[len_v] : INVALID_VAL;
        if (seq == INVALID_VAL) return false;
        if (is_immutable_len_seq(g, seq) || !func_has_mutable_resize) return true;
        const BlockId db = len_def_blk[len_v];
        if (db == INVALID_BLOCK || db != at_blk) return false;
        const auto ispan = g.block_insts(db);
        for (uint32_t k = len_def_idx[len_v] + 1u; k < at_inst_idx && k < ispan.size(); ++k) {
            if (op_can_resize_mutable_seq(g, ispan[k])) return false;
        }
        return true;
    };

    auto dom_subtree_has_resize = [&](BlockId root) noexcept -> bool {
        if (!func_has_mutable_resize) return false;
        for (BlockId x : rpo) if (blk_can_resize[x] && mid_dominates(idom, root, x)) return true;
        return false;
    };

    auto is_proven_inbounds = [&](ValId idx, ValId seq, BlockId at_blk, bool blk_resized_so_far) noexcept -> bool {
        const bool imm_len = is_immutable_len_seq(g, seq);
        if (!imm_len && blk_resized_so_far) return false;
        for (const auto& f : inb_facts) {
            if (f.idx != idx || f.seq != seq || f.dom_root == INVALID_BLOCK || !mid_dominates(idom, f.dom_root, at_blk)) continue;
            if (!imm_len && f.dom_root != at_blk && dom_subtree_has_resize(f.dom_root)) continue;
            return true;
        }
        return false;
    };

    // 1. Forward RPO pass: block params, sources, dominator-scoped bounds checks, and ALU intervals.
    for (BlockId b : rpo) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        if (blk.param_count > 0u) {
            const auto bparams = g.block_param_span(b);
            if ((blk.flags & block_flags::BF_LOOP_HEADER) != 0u) {
                for (const auto& li : g.loops) {
                    if (li.header != b || li.preheader == INVALID_BLOCK || li.preheader >= nb) continue;
                    const auto hinsts = g.block_insts(b);
                    if (hinsts.empty() || hinsts.back().op != MidOp::BranchCmpI64) continue;
                    const auto& term = hinsts.back();
                    const auto cc = static_cast<CondCode>(term.sub_op);
                    if (cc != CondCode::Lt && cc != CondCode::Le) continue;
                    const auto& pre = g.blocks[li.preheader];
                    const auto pargs = g.edge_arg_span(li.preheader, (pre.succ0 == b) ? 0u : 1u);
                    for (size_t pi = 0; pi < bparams.size() && pi < pargs.size(); ++pi) {
                        const ValId pv = bparams[pi], init_v = pargs[pi];
                        if (pv == term.a) {
                            const Interval128 si = (init_v < nv) ? g.val_intervals[init_v] : Interval128{};
                            const Interval128 ei = (term.b < nv) ? g.val_intervals[term.b] : Interval128{};
                            if (si.valid && verify_iv_backedge_min_step(g, li, pg, def_of, pv, pi, nv, false) >= 0) {
                                const __int128 hi = ei.valid ? ei.hi : (Interval128::I64_MAX_128 - 1);
                                g.val_intervals[pv] = Interval128{si.lo, std::max(si.lo, hi), true};
                            }
                        } else if (init_v < nv && g.val_intervals[init_v].valid) {
                            const bool inv = for_each_pred(pg, b, [&](BlockId p, uint32_t tag) noexcept {
                                if (tag > 1u) return false;
                                const auto ea = g.edge_arg_span(p, tag);
                                return pi < ea.size() && (ea[pi] == init_v || ea[pi] == pv);
                            });
                            if (inv) {
                                g.val_intervals[pv] = g.val_intervals[init_v];
                                if (len_of_seq[init_v] != INVALID_VAL) {
                                    len_of_seq[pv] = len_of_seq[init_v];
                                    len_def_blk[pv] = len_def_blk[init_v];
                                    len_def_idx[pv] = len_def_idx[init_v];
                                }
                            }
                        }
                    }
                }
            } else if (pg.count[b] > 0u) {
                for (size_t pi = 0; pi < bparams.size(); ++pi) {
                    const ValId pv = bparams[pi];
                    Interval128 merged{};
                    bool first_p = true;
                    ValId same_len_seq = INVALID_VAL, same_inb = INVALID_VAL;
                    const bool all_valid = for_each_pred(pg, b, [&](BlockId p, uint32_t tag) noexcept {
                        if (tag > 1u) return false;
                        const auto ea = g.edge_arg_span(p, tag);
                        if (pi >= ea.size() || ea[pi] >= nv) return false;
                        const ValId av = ea[pi];
                        Interval128 iv_a = g.val_intervals[av];
                        ValId inb_a = INVALID_VAL;
                        if (tag == 0u && g.blocks[p].inst_count > 0u) {
                            const auto& pterm = g.insts[g.blocks[p].inst_head + g.blocks[p].inst_count - 1u];
                            if (pterm.op == MidOp::BranchCmpI64 && pterm.a == av && pterm.b < nv) {
                                const auto cc = static_cast<CondCode>(pterm.sub_op);
                                const Interval128 rh = g.val_intervals[pterm.b];
                                if (iv_a.valid && rh.valid) {
                                    if (cc == CondCode::Lt) iv_a.hi = std::min(iv_a.hi, rh.hi - 1);
                                    else if (cc == CondCode::Le) iv_a.hi = std::min(iv_a.hi, rh.hi);
                                    if (iv_a.hi < iv_a.lo) iv_a.hi = iv_a.lo;
                                }
                                if (cc == CondCode::Lt && iv_a.valid && iv_a.lo >= 0 &&
                                    mutable_len_still_fresh(pterm.b, p, g.blocks[p].inst_count - 1u)) inb_a = len_of_seq[pterm.b];
                            }
                        }
                        if (inb_a == INVALID_VAL) {
                            for (const auto& f : inb_facts) {
                                if (f.idx == av && f.dom_root != INVALID_BLOCK && mid_dominates(idom, f.dom_root, p) &&
                                    (is_immutable_len_seq(g, f.seq) || !dom_subtree_has_resize(f.dom_root))) { inb_a = f.seq; break; }
                            }
                        }
                        if (!iv_a.valid) return false;
                        if (first_p) { merged = iv_a; same_len_seq = len_of_seq[av]; same_inb = inb_a; first_p = false; }
                        else {
                            merge_iv(merged, iv_a);
                            if (same_len_seq != len_of_seq[av]) same_len_seq = INVALID_VAL;
                            if (same_inb != inb_a) same_inb = INVALID_VAL;
                        }
                        return true;
                    });
                    if (all_valid && !first_p) {
                        g.val_intervals[pv] = merged;
                        if (same_len_seq != INVALID_VAL) len_of_seq[pv] = same_len_seq;
                        if (same_inb != INVALID_VAL) (void)inb_facts.push_back(InbFact{pv, same_inb, b});
                    }
                }
            }
        }

        bool blk_resized_so_far = false;
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            MidInst& inst = g.insts[blk.inst_head + k];
            const ValId d = inst.dst;
            if (inst.op == MidOp::GuardI64Range && inst.a < nv && inst.imm > 0) {
                g.val_intervals[inst.a] = iv_range(-static_cast<int64_t>(inst.imm), static_cast<int64_t>(inst.imm));
            } else if (inst.op == MidOp::SeqLenFast && d < nv) {
                len_of_seq[d] = inst.a;
                len_def_blk[d] = b;
                len_def_idx[d] = k;
                const PyTypeObject* tp = g.type_of(inst.a);
                const bool exact_builtin = (inst.sub_op != 0u) ||
                    (inst.a < nv && (g.vals[inst.a].flags & val_flags::VF_EXACT_TYPE) != 0u &&
                     (tp == &PyList_Type || tp == &PyTuple_Type || tp == &PyBytes_Type ||
                      tp == &PyByteArray_Type || tp == &PyUnicode_Type || tp == &PyDict_Type));
                const int64_t hi = (inst.a < nv && g.vals[inst.a].aux_tag == 7u) ? 65536LL : (exact_builtin ? (1LL << 44) : INT64_MAX);
                g.val_intervals[d] = iv_range(0, hi);
            } else if (inst.op == MidOp::ConstI64 && d < nv && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.const_i64_pool.size()) {
                g.val_intervals[d] = iv_const(g.const_i64_pool[static_cast<size_t>(inst.imm)]);
            } else if (inst.op == MidOp::ConstBool && d < nv) {
                g.val_intervals[d] = iv_const(inst.imm ? 1 : 0);
            } else if (inst.op == MidOp::LoadBytesElem && d < nv) {
                g.val_intervals[d] = iv_range(0, 255);
                if (inst.b < nv && is_proven_inbounds(inst.b, inst.a, b, blk_resized_so_far)) inst.imm = 1;
            } else if (inst.op == MidOp::LoadSpanElem && d < nv) {
                const auto dt = static_cast<SpanDType>(inst.sub_op);
                if (dt == SpanDType::U8) g.val_intervals[d] = iv_range(0, 255);
                else if (dt == SpanDType::I16) g.val_intervals[d] = iv_range(-32768, 32767);
                else if (dt == SpanDType::I32) g.val_intervals[d] = iv_range(INT32_MIN, INT32_MAX);
                else if (dt == SpanDType::I64) g.val_intervals[d] = iv_range(INT64_MIN, INT64_MAX);
                if (inst.b < nv && is_proven_inbounds(inst.b, inst.a, b, blk_resized_so_far)) inst.imm = 1;
            } else if ((inst.op == MidOp::StoreSpanElem || inst.op == MidOp::LoadListElem || inst.op == MidOp::StoreListElem) && inst.b < nv) {
                if (inst.op == MidOp::LoadListElem && inst.sub_op == 3u && d < nv) g.val_intervals[d] = iv_range(-(1LL << 20), (1LL << 20));
                if (is_proven_inbounds(inst.b, inst.a, b, blk_resized_so_far)) inst.imm = 1;
                else if (inst.imm == 0 && (inst.op == MidOp::LoadListElem || inst.op == MidOp::StoreListElem) && g.val_intervals[inst.b].is_non_negative()) inst.imm = 2;
            } else if (inst.op == MidOp::LocalDictLen && d < nv) {
                g.val_intervals[d] = iv_range(0, (1LL << 40));
            } else if (inst.op == MidOp::CallNativeC && d < nv && inst.sub_op >= 1u && inst.sub_op <= 4u) {
                g.val_intervals[d] = (inst.sub_op == 2u || inst.sub_op == 4u) ? iv_range(-256, 256) : iv_range(-(1LL << 20), (1LL << 20));
            } else if (inst.op == MidOp::LoadVirtualField && inst.a < nv && d < nv && g.vals[inst.a].rep == RepKind::VirtualTuple) {
                propagate_vt_field_interval(g, rpo, inst.a, inst.imm, d, nv);
            } else if (inst.op == MidOp::BranchCmpI64) {
                const BlockId t_blk = blk.succ0;
                if (static_cast<CondCode>(inst.sub_op) == CondCode::Lt && inst.a < nv && inst.b < nv &&
                    t_blk != INVALID_BLOCK && t_blk < nb && pg.count[t_blk] == 1u &&
                    g.val_intervals[inst.a].is_non_negative() && mutable_len_still_fresh(inst.b, b, k)) {
                    (void)inb_facts.push_back(InbFact{inst.a, len_of_seq[inst.b], t_blk});
                }
            } else {
                eval_alu_interval(g, inst, nv);
            }
            if (op_can_resize_mutable_seq(g, inst)) blk_resized_so_far = true;
        }
    }

    // 2. Wall-3 `AccumForm`: bound loop-carried additive accumulators (including 1-level conditional & nested loops!).
    ArenaVec<ValId> loop_acc_init(arena);
    ArenaVec<Interval128> loop_acc_delta(arena);
    if (!loop_acc_init.resize(nv, INVALID_VAL) || !loop_acc_delta.resize(nv)) return;

    auto extract_acc_step = [&](ValId upd, ValId acc, __int128& dlo, __int128& dhi) noexcept -> bool {
        auto check_one = [&](ValId u) noexcept -> bool {
            if (u == acc) return true;
            if (u < nv && loop_acc_init[u] == acc && loop_acc_delta[u].valid) {
                dlo = std::min(dlo, loop_acc_delta[u].lo);
                dhi = std::max(dhi, loop_acc_delta[u].hi);
                return true;
            }
            const MidInst* ui = (u < nv) ? def_of[u] : nullptr;
            if (ui && is_add_i64(ui->op) && (ui->a == acc || ui->b == acc)) {
                const ValId del = (ui->a == acc) ? ui->b : ui->a;
                if (del < nv && g.val_intervals[del].valid) {
                    dlo = std::min(dlo, g.val_intervals[del].lo); dhi = std::max(dhi, g.val_intervals[del].hi); return true;
                }
            } else if (ui && is_sub_i64(ui->op) && ui->a == acc && ui->b < nv && g.val_intervals[ui->b].valid) {
                dlo = std::min(dlo, -g.val_intervals[ui->b].hi); dhi = std::max(dhi, -g.val_intervals[ui->b].lo); return true;
            }
            return false;
        };
        if (check_one(upd)) return true;
        // 1-level conditional merge param (e.g. `if mask: acc += delta`)!
        if (upd < nv && param_def_blk[upd] != INVALID_BLOCK &&
            (g.blocks[param_def_blk[upd]].flags & block_flags::BF_LOOP_HEADER) == 0u) {
            const BlockId mb = param_def_blk[upd];
            const uint16_t mpi = param_def_idx[upd];
            return pg.count[mb] > 0u && for_each_pred(pg, mb, [&](BlockId p, uint32_t tag) noexcept {
                if (tag > 1u) return false;
                const auto ea = g.edge_arg_span(p, tag);
                return mpi < ea.size() && check_one(ea[mpi]);
            });
        }
        return false;
    };

    for (int apass = 0; apass < 3; ++apass) {
        bool any_acc_bound = false;
        for (size_t li_idx = g.loops.size(); li_idx-- > 0;) {
            const auto& li = g.loops[li_idx];
            const __int128 t_max = compute_loop_trip_bound(g, li, pg, def_of, nv, (1LL << 45));
            if (t_max < 0) continue;
            const ValId iv = g.block_insts(li.header).back().a;
            const auto hparams = g.block_param_span(li.header);
            const auto& pre = g.blocks[li.preheader];
            const auto pargs = g.edge_arg_span(li.preheader, (pre.succ0 == li.header) ? 0u : 1u);

            for (size_t pi = 0; pi < hparams.size(); ++pi) {
                const ValId acc = hparams[pi], init_v = pargs[pi];
                if (acc == iv || acc >= nv || g.vals[acc].rep != RepKind::Int64 || init_v >= nv) continue;
                __int128 dlo = 0, dhi = 0;
                const bool ok_accum = for_each_pred(pg, li.header, [&](BlockId p, uint32_t tag) noexcept {
                    if (p == li.preheader) return true;
                    if (tag > 1u) return false;
                    const auto ea = g.edge_arg_span(p, tag);
                    return pi < ea.size() && extract_acc_step(ea[pi], acc, dlo, dhi);
                });
                if (!ok_accum || dlo < -(1LL << 44) || dhi > (1LL << 44)) continue;
                const __int128 tot_lo = t_max * dlo, tot_hi = t_max * dhi;
                if (tot_lo >= Interval128::I64_MIN_128 && tot_hi <= Interval128::I64_MAX_128 &&
                    !loop_acc_delta[acc].valid) {
                    loop_acc_init[acc] = init_v;
                    loop_acc_delta[acc] = Interval128{tot_lo, tot_hi, true};
                    any_acc_bound = true;
                }
                if (!g.val_intervals[init_v].valid) continue;
                const Interval128 a0 = g.val_intervals[init_v];
                const __int128 acc_lo = a0.lo + tot_lo, acc_hi = a0.hi + tot_hi;
                if (acc_lo >= Interval128::I64_MIN_128 && acc_hi <= Interval128::I64_MAX_128 &&
                    acc_lo + dlo >= Interval128::I64_MIN_128 && acc_hi + dhi <= Interval128::I64_MAX_128) {
                    if (!g.val_intervals[acc].valid || g.val_intervals[acc].lo != acc_lo || g.val_intervals[acc].hi != acc_hi) {
                        g.val_intervals[acc] = Interval128{acc_lo, acc_hi, true};
                        any_acc_bound = true;
                    }
                    for (BlockId sb : rpo) {
                        auto& sblk = g.blocks[sb];
                        if ((sblk.flags & block_flags::BF_DEAD) != 0u) continue;
                        for (uint32_t k = 0; k < sblk.inst_count; ++k) {
                            MidInst& inst = g.insts[sblk.inst_head + k];
                            if ((inst.op == MidOp::AddI64Ovf && (inst.a == acc || inst.b == acc)) ||
                                (inst.op == MidOp::SubI64Ovf && inst.a == acc)) {
                                eval_alu_interval(g, inst, nv);
                            }
                        }
                    }
                }
            }
        }
        if (!any_acc_bound) break;
    }

    // 3. Wall-3 `LocalDict` Monotone Value & Key Interval Proof!
    if (g.local_dicts.empty()) return;
    ArenaVec<ValId> ld_root(arena), vt_root(arena), iter_dict(arena);
    ArenaVec<int64_t> blk_max_trips(arena);
    if (!ld_root.resize(nv, INVALID_VAL) || !vt_root.resize(nv, INVALID_VAL) ||
        !iter_dict.resize(nv, INVALID_VAL) || !blk_max_trips.resize(nb, 1)) return;

    ArenaVec<const MidInst*> vt_stores(arena);
    for (BlockId b : rpo) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op == MidOp::AllocLocalDict && inst.dst < nv) ld_root[inst.dst] = inst.dst;
            else if (inst.op == MidOp::AllocVirtualTuple && inst.dst < nv) vt_root[inst.dst] = inst.dst;
            else if (inst.op == MidOp::StoreVirtualField) (void)vt_stores.push_back(&inst);
        }
    }
    propagate_edge_val_map(g, rpo, ld_root, 4);
    for (int rp = 0; rp < 4; ++rp) {
        for (BlockId b : rpo) {
            if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (inst.op != MidOp::LoadVirtualField || inst.dst >= nv || inst.a >= nv || vt_root[inst.a] == INVALID_VAL) continue;
                for (const MidInst* si : vt_stores) {
                    if (si->a == vt_root[inst.a] && si->imm == inst.imm && si->b < nv && vt_root[si->b] != INVALID_VAL) { vt_root[inst.dst] = vt_root[si->b]; break; }
                }
            }
        }
        propagate_edge_val_map(g, rpo, vt_root, 1);
    }
    for (BlockId b : rpo) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op == MidOp::LocalDictIterInit && inst.dst < nv && inst.a < nv) iter_dict[inst.dst] = ld_root[inst.a];
        }
    }
    propagate_edge_val_map(g, rpo, iter_dict, 2);

    for (size_t li_idx = 0; li_idx < g.loops.size(); ++li_idx) {
        const __int128 tcap = compute_loop_trip_bound(g, g.loops[li_idx], pg, def_of, nv, 65536);
        for (BlockId b : *loop_bodies[li_idx]) {
            if (b >= nb) continue;
            if (tcap < 0) blk_max_trips[b] = -1;
            else if (blk_max_trips[b] > 0) blk_max_trips[b] = std::min<int64_t>(65536, blk_max_trips[b] * std::max<int64_t>(1, static_cast<int64_t>(tcap)));
        }
    }

    for (int ld_pass = 0; ld_pass < 2; ++ld_pass) {
        bool changed = false;
        for (const auto& ld : g.local_dicts) {
            const ValId droot = ld.dict_val;
            if (droot >= nv) continue;
            const auto ldk = static_cast<LocalDictKind>(g.vals[droot].aux_tag);
            const bool is_pair = (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::PairI64ToObj);
            const bool is_i64v = (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::I64ToI64);
            bool ok_k0 = true, ok_k1 = is_pair, ok_v = is_i64v, saw_set = false, is_acc = false;
            Interval128 k0_iv{}, k1_iv{}, dir_iv{}, del_iv{};
            int64_t max_t = 1;
            for (BlockId b : rpo) {
                if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
                for (const auto& inst : g.block_insts(b)) {
                    if (inst.op != MidOp::LocalDictSet || inst.a >= nv || ld_root[inst.a] != droot) continue;
                    saw_set = true;
                    if (blk_max_trips[b] < 0) max_t = -1;
                    else if (max_t > 0) max_t = std::max(max_t, blk_max_trips[b]);
                    const ValId k0 = g.op_args[inst.b];
                    if (k0 < nv && g.val_intervals[k0].valid) merge_iv(k0_iv, g.val_intervals[k0]); else ok_k0 = false;
                    if (is_pair) {
                        const ValId k1 = g.op_args[inst.b + 1u];
                        if (k1 < nv && g.val_intervals[k1].valid) merge_iv(k1_iv, g.val_intervals[k1]); else ok_k1 = false;
                    }
                    if (!ok_v) continue;
                    const ValId vv = g.op_args[inst.b + (is_pair ? 2u : 1u)];
                    if (vv < nv && g.val_intervals[vv].valid) { merge_iv(dir_iv, g.val_intervals[vv]); continue; }
                    const MidInst* ad = (vv < nv) ? def_of[vv] : nullptr;
                    auto is_get = [&](ValId u) noexcept { return u < nv && def_of[u] && def_of[u]->op == MidOp::LocalDictGet && def_of[u]->a < nv && ld_root[def_of[u]->a] == droot; };
                    if (ad && (ad->op == MidOp::AddI64 || ad->op == MidOp::AddI64Ovf)) {
                        if (is_get(ad->a) && ad->b < nv && g.val_intervals[ad->b].valid) { merge_iv(del_iv, g.val_intervals[ad->b]); is_acc = true; continue; }
                        if (is_get(ad->b) && ad->a < nv && g.val_intervals[ad->a].valid) { merge_iv(del_iv, g.val_intervals[ad->a]); is_acc = true; continue; }
                    }
                    ok_v = false;
                }
            }
            if (!saw_set) continue;
            Interval128 val_bound{};
            if (ok_v) {
                if (!is_acc && dir_iv.valid) val_bound = dir_iv;
                else if (is_acc && max_t > 0 && max_t <= 65536) {
                    __int128 dlo = 0, dhi = 0;
                    if (dir_iv.valid) { dlo = std::min(dlo, dir_iv.lo); dhi = std::max(dhi, dir_iv.hi); }
                    if (del_iv.valid) { dlo = std::min(dlo, del_iv.lo); dhi = std::max(dhi, del_iv.hi); }
                    if (dlo >= -(1LL << 40) && dhi <= (1LL << 40) && dlo * max_t >= Interval128::I64_MIN_128 && dhi * max_t <= Interval128::I64_MAX_128) {
                        val_bound = Interval128{dlo * max_t, dhi * max_t, true};
                    }
                }
            }
            for (BlockId b : rpo) {
                if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
                for (const auto& inst : g.block_insts(b)) {
                    if (val_bound.valid && (inst.op == MidOp::LocalDictGet || inst.op == MidOp::LocalDictPop) &&
                        inst.a < nv && ld_root[inst.a] == droot && inst.dst < nv && !g.val_intervals[inst.dst].valid) {
                        Interval128 r = val_bound;
                        const uint16_t def_idx = is_pair ? 2u : 1u;
                        if (inst.c > def_idx && g.op_args[inst.b + def_idx] < nv) merge_iv(r, g.val_intervals[g.op_args[inst.b + def_idx]]);
                        g.val_intervals[inst.dst] = r;
                        changed = true;
                    } else if (inst.op == MidOp::LocalDictIterField && inst.a < nv && iter_dict[inst.a] == droot &&
                               inst.dst < nv && !g.val_intervals[inst.dst].valid) {
                        if (inst.imm == 0 && ok_k0 && k0_iv.valid) { g.val_intervals[inst.dst] = k0_iv; changed = true; }
                        else if (inst.imm == 1 && ok_k1 && k1_iv.valid) { g.val_intervals[inst.dst] = k1_iv; changed = true; }
                        else if (inst.imm == 2 && val_bound.valid) { g.val_intervals[inst.dst] = val_bound; changed = true; }
                    }
                }
            }
        }
        if (!changed) break;
        for (BlockId b : rpo) {
            auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            const auto bparams = g.block_param_span(b);
            if (!bparams.empty() && pg.count[b] > 0u) {
                for (size_t pi = 0; pi < bparams.size(); ++pi) {
                    const ValId pv = bparams[pi];
                    if (pv >= nv || g.val_intervals[pv].valid || g.vals[pv].rep != RepKind::Int64) continue;
                    Interval128 merged{};
                    const bool all_v = for_each_pred(pg, b, [&](BlockId p, uint32_t tag) noexcept {
                        if (tag > 1u) return false;
                        const auto ea = g.edge_arg_span(p, tag);
                        if (pi >= ea.size() || ea[pi] >= nv || !g.val_intervals[ea[pi]].valid) return false;
                        merge_iv(merged, g.val_intervals[ea[pi]]);
                        return true;
                    });
                    if (all_v && merged.valid) g.val_intervals[pv] = merged;
                }
            }
            for (uint32_t k = 0; k < blk.inst_count; ++k) {
                MidInst& inst = g.insts[blk.inst_head + k];
                if (inst.dst == INVALID_VAL || inst.dst >= nv) continue;
                if (inst.op == MidOp::LoadVirtualField && inst.a < nv && vt_root[inst.a] != INVALID_VAL) {
                    propagate_vt_field_interval(g, rpo, vt_root[inst.a], inst.imm, inst.dst, nv);
                } else {
                    eval_alu_interval(g, inst, nv);
                }
            }
        }
    }
}

void hoist_loop_invariants(MidGraph& g, const LoopInfo& li, const ArenaVec<BlockId>& body_blks) noexcept {
    if (li.vectorized || !li.is_innermost || li.preheader == INVALID_BLOCK || li.preheader >= g.blocks.size()) return;
    if ((g.blocks[li.header].flags & block_flags::BF_DEAD) != 0u) return;
    CompileArena& arena = *g.arena;
    const size_t nv = g.vals.size();
    ArenaVec<uint8_t> def_in_loop(arena);
    if (!def_in_loop.resize_zeroed(nv)) return;
    for (BlockId b : body_blks) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (ValId pv : g.block_param_span(b)) if (pv < nv) def_in_loop[pv] = 1u;
        for (const auto& inst : g.block_insts(b)) if (inst.dst != INVALID_VAL && inst.dst < nv) def_in_loop[inst.dst] = 1u;
    }
    ArenaVec<MidInst> hoisted(arena);
    for (BlockId b : body_blks) {
        if (b == li.header || (g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        auto& blk = g.blocks[b];
        ArenaVec<MidInst> kept(arena);
        if (!kept.reserve(blk.inst_count)) return;
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            const MidInst& inst = g.insts[blk.inst_head + k];
            const bool inv = (inst.op == MidOp::ConstI64 || inst.op == MidOp::ConstF64 || inst.op == MidOp::ConstBool) ||
                             (inst.op == MidOp::CvtI64ToF64 && inst.a < nv && !def_in_loop[inst.a]);
            if (inv && inst.dst != INVALID_VAL && inst.dst < nv) { (void)hoisted.push_back(inst); def_in_loop[inst.dst] = 0u; continue; }
            (void)kept.push_back(inst);
        }
        if (kept.size() != blk.inst_count) {
            blk.inst_head = static_cast<uint32_t>(g.insts.size());
            (void)g.insts.append(kept.span());
            blk.inst_count = static_cast<uint32_t>(kept.size());
        }
    }
    auto& pblk = g.blocks[li.preheader];
    if (hoisted.empty() || pblk.inst_count == 0u) return;
    const uint32_t nhead = static_cast<uint32_t>(g.insts.size());
    for (uint32_t k = 0; k + 1u < pblk.inst_count; ++k) (void)g.insts.push_back(g.insts[pblk.inst_head + k]);
    for (const auto& hi : hoisted) (void)g.insts.push_back(hi);
    (void)g.insts.push_back(g.insts[pblk.inst_head + pblk.inst_count - 1u]);
    pblk.inst_head = nhead;
    pblk.inst_count = static_cast<uint32_t>(g.insts.size()) - nhead;
}

// Bounded 1-Iteration Copy-Substitution Loop Peeling (<= 48 insts, <= 4 blocks).
void try_peel_loop(MidGraph& g, LoopInfo& li, const ArenaVec<BlockId>& body_blks,
                   const MidPredGraph& pg, const ArenaVec<BlockId>& idom) noexcept {
    if (li.peeled || li.vectorized || !li.is_innermost || li.block_count == 0u ||
        li.block_count > MAX_PEEL_BLOCKS || li.inst_count > MAX_PEEL_INSTS ||
        li.preheader == INVALID_BLOCK || li.latch == INVALID_BLOCK || li.exit_block == INVALID_BLOCK) return;
    const size_t orig_nb = g.blocks.size();
    if (li.header >= orig_nb || li.latch >= orig_nb || li.exit_block >= orig_nb) return;

    // Validate preheader edge arity BEFORE mutating `g`!
    const auto hdr_params_chk = g.block_param_span(li.header);
    const auto& pre_chk = g.blocks[li.preheader];
    if (g.edge_arg_span(li.preheader, (pre_chk.succ0 == li.header) ? 0u : 1u).size() != hdr_params_chk.size()) return;

    uint32_t num_backedges = 0u;
    (void)for_each_pred(pg, li.header, [&](BlockId p, uint32_t) noexcept { if (p != li.preheader) ++num_backedges; return true; });

    CompileArena& arena = *g.arena;
    ArenaVec<uint8_t> in_body(arena), def_in_body(arena);
    if (!in_body.resize_zeroed(orig_nb) || !def_in_body.resize_zeroed(g.vals.size())) return;
    for (BlockId b : body_blks) if (b < orig_nb) in_body[b] = 1u;

    bool has_hoistable = false;
    for (BlockId b : body_blks) {
        const auto& blk = g.blocks[b];
        if ((blk.succ0 != INVALID_BLOCK && blk.succ0 < orig_nb && !in_body[blk.succ0] && (b != li.header || blk.succ0 != li.exit_block)) ||
            (blk.succ1 != INVALID_BLOCK && blk.succ1 < orig_nb && !in_body[blk.succ1] && (b != li.header || blk.succ1 != li.exit_block))) return;
        for (ValId pv : g.block_param_span(b)) if (pv < def_in_body.size()) def_in_body[pv] = 1u;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op == MidOp::PyUnpackSeq || inst.op == MidOp::AllocLocalDict || inst.op == MidOp::AcquireSpan) return;
            if (inst.dst != INVALID_VAL && inst.dst < def_in_body.size()) def_in_body[inst.dst] = 1u;
            if ((mid_op_flags(inst.op) & mid_flags::MOF_GUARD) != 0u || inst.op == MidOp::SeqLenFast || inst.op == MidOp::LoadSlot) has_hoistable = true;
        }
    }
    if (!has_hoistable) return;
    for (BlockId b = 0u; b < orig_nb; ++b) {
        if (!in_body[b] && (g.blocks[b].flags & block_flags::BF_DEAD) == 0u &&
            (g.blocks[b].succ0 == li.exit_block || g.blocks[b].succ1 == li.exit_block)) return;
    }

    ArenaVec<ValId> live_outs(arena), exit_map(arena);
    if (!exit_map.resize(g.vals.size(), INVALID_VAL)) return;
    auto rewrite_live_out = [&](ValId& u) noexcept {
        if (u != INVALID_VAL && u < def_in_body.size() && def_in_body[u]) {
            if (exit_map[u] == INVALID_VAL) {
                const ValId epv = g.new_val(g.vals[u]);
                if (epv != INVALID_VAL && live_outs.push_back(u)) exit_map[u] = epv;
            }
            if (exit_map[u] != INVALID_VAL) u = exit_map[u];
        }
    };
    for_each_non_body_use(g, in_body, orig_nb, rewrite_live_out);
    if (arena.oom()) return;

    if (!live_outs.empty()) {
        const auto old_ep = g.block_param_span(li.exit_block);
        const uint32_t new_poff = static_cast<uint32_t>(g.block_params.size());
        for (ValId pv : old_ep) (void)g.block_params.push_back(pv);
        for (ValId v : live_outs) (void)g.block_params.push_back(exit_map[v]);
        g.blocks[li.exit_block].param_off = new_poff;
        g.blocks[li.exit_block].param_count = static_cast<uint16_t>(old_ep.size() + live_outs.size());
    }

    ArenaVec<BlockId> blk_map(arena);
    ArenaVec<ValId> val_map(arena);
    if (!blk_map.resize(orig_nb, INVALID_BLOCK) || !val_map.resize(g.vals.size(), INVALID_VAL)) return;
    for (size_t i = 0; i < g.vals.size(); ++i) val_map[i] = static_cast<ValId>(i);

    const BlockId peeled_header = static_cast<BlockId>(g.blocks.size());
    for (BlockId ob : body_blks) {
        const BlockId nb_id = static_cast<BlockId>(g.blocks.size());
        blk_map[ob] = nb_id;
        MidBlock nb = g.blocks[ob];
        nb.flags = static_cast<uint8_t>((nb.flags & ~block_flags::BF_LOOP_HEADER) | block_flags::BF_PEELED);
        if (!g.blocks.push_back(nb)) return;
        const auto oparams = g.block_param_span(ob);
        if (ob == li.header) {
            const auto& pre = g.blocks[li.preheader];
            const auto pargs = g.edge_arg_span(li.preheader, (pre.succ0 == li.header) ? 0u : 1u);
            if (pargs.size() != oparams.size()) return;
            for (size_t pi = 0; pi < oparams.size(); ++pi) val_map[oparams[pi]] = pargs[pi];
            g.blocks[nb_id].param_off = 0u;
            g.blocks[nb_id].param_count = 0u;
        } else {
            g.blocks[nb_id].param_off = static_cast<uint32_t>(g.block_params.size());
            g.blocks[nb_id].param_count = static_cast<uint16_t>(oparams.size());
            for (ValId pv : oparams) {
                const ValId npv = g.new_val(g.vals[pv]);
                if (npv == INVALID_VAL || !g.block_params.push_back(npv)) return;
                val_map[pv] = npv;
            }
        }
        for (const auto& inst : g.block_insts(ob)) {
            if (inst.dst != INVALID_VAL) {
                const ValId nd = g.new_val(g.vals[inst.dst]);
                if (nd == INVALID_VAL) return;
                val_map[inst.dst] = nd;
            }
        }
    }

    auto remap_v = [&](ValId v) noexcept -> ValId { return (v != INVALID_VAL && v < val_map.size()) ? val_map[v] : v; };
    auto append_exit_edges = [&](BlockId src_b, BlockId dst_b, bool apply_remap, bool append_lo) noexcept {
        const auto oe0 = g.edge_arg_span(src_b, 0u), oe1 = g.edge_arg_span(src_b, 1u);
        auto& db = g.blocks[dst_b];
        const uint32_t eoff = static_cast<uint32_t>(g.edge_args.size());
        auto emit_one = [&](std::span<const ValId> oe, BlockId succ) noexcept -> uint8_t {
            for (ValId v : oe) (void)g.edge_args.push_back(apply_remap ? remap_v(v) : v);
            uint8_t n = static_cast<uint8_t>(oe.size());
            if (append_lo && succ == li.exit_block) {
                for (ValId v : live_outs) (void)g.edge_args.push_back(apply_remap ? remap_v(v) : v);
                n = static_cast<uint8_t>(n + live_outs.size());
            }
            return n;
        };
        const uint8_t n0 = emit_one(oe0, db.succ0);
        const uint8_t n1 = emit_one(oe1, db.succ1);
        db.edge_arg_off = eoff; db.edge0_argc = n0; db.edge1_argc = n1;
    };

    for (BlockId ob : body_blks) {
        const BlockId nb_id = blk_map[ob];
        const uint32_t nhead = static_cast<uint32_t>(g.insts.size());
        for (MidInst inst : g.block_insts(ob)) {
            const MidOp op = inst.op;
            if (inst.dst != INVALID_VAL) inst.dst = remap_v(inst.dst);
            const bool a_opargs = (op == MidOp::PyBuildTuple || op == MidOp::PyBuildList || op == MidOp::PyBuildSet ||
                                   op == MidOp::PyBuildMap || op == MidOp::PyStoreSlice || op == MidOp::CallNativeC ||
                                   op == MidOp::CallMethodPic || op == MidOp::CallTablePoly || op == MidOp::CallSelfDirect ||
                                   (op == MidOp::CommitAlloc && inst.b > 0u));
            const bool b_opargs = (op == MidOp::CallVectorcall || op == MidOp::LocalDictGet || op == MidOp::LocalDictSet ||
                                   op == MidOp::LocalDictPop || op == MidOp::LocalDictContains || op == MidOp::LocalDictDel);
            auto clone_op_args = [&](uint16_t off, uint32_t cnt) noexcept -> uint16_t {
                const uint16_t noff = static_cast<uint16_t>(g.op_args.size());
                for (uint32_t i = 0; i < cnt && off + i < g.op_args.size(); ++i) (void)g.op_args.push_back(g.op_args[off + i]);
                return noff;
            };
            if (a_opargs) inst.a = clone_op_args(inst.a, (op == MidOp::PyBuildMap) ? static_cast<uint32_t>(inst.b) * 2u : inst.b);
            else if (b_opargs) inst.b = clone_op_args(inst.b, inst.c);
            for_each_inst_use(g, inst, [&](ValId& u) noexcept { u = remap_v(u); });
            if (op == MidOp::Jump || op == MidOp::BranchIf || op == MidOp::BranchCmpI64 || op == MidOp::BranchCmpF64) {
                const BlockId tgt = static_cast<BlockId>(inst.imm);
                if (tgt != li.header && tgt < orig_nb && blk_map[tgt] != INVALID_BLOCK) inst.imm = static_cast<int32_t>(blk_map[tgt]);
            }
            if (!g.insts.push_back(inst)) return;
        }
        auto& nb = g.blocks[nb_id];
        nb.inst_head = nhead;
        nb.inst_count = static_cast<uint32_t>(g.insts.size()) - nhead;
        auto map_s = [&](BlockId s) noexcept -> BlockId { return (s != INVALID_BLOCK && s != li.header && s < orig_nb && blk_map[s] != INVALID_BLOCK) ? blk_map[s] : s; };
        nb.succ0 = map_s(g.blocks[ob].succ0);
        nb.succ1 = map_s(g.blocks[ob].succ1);
        append_exit_edges(ob, nb_id, true, ob == li.header);
    }
    if (!live_outs.empty()) append_exit_edges(li.header, li.header, false, true);

    auto& pre = g.blocks[li.preheader];
    if (pre.succ0 == li.header) { pre.succ0 = peeled_header; pre.edge_arg_off += pre.edge0_argc; pre.edge0_argc = 0u; }
    else if (pre.succ1 == li.header) { pre.succ1 = peeled_header; pre.edge1_argc = 0u; }
    if (pre.inst_count > 0u) {
        MidInst& pt = g.insts[pre.inst_head + pre.inst_count - 1u];
        if ((pt.op == MidOp::Jump || pt.op == MidOp::BranchIf || pt.op == MidOp::BranchCmpI64 || pt.op == MidOp::BranchCmpF64) &&
            static_cast<BlockId>(pt.imm) == li.header) pt.imm = static_cast<int32_t>(peeled_header);
    }
    for (BlockId ob : body_blks) {
        if (num_backedges != 1u || !mid_dominates(idom, ob, li.latch)) continue;
        auto& blk = g.blocks[ob];
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            MidInst& inst = g.insts[blk.inst_head + k];
            if ((inst.op == MidOp::GuardType || inst.op == MidOp::GuardNotNull) && inst.a < val_map.size() && val_map[inst.a] == inst.a) {
                inst.op = MidOp::Copy; inst.dst = INVALID_VAL; inst.a = INVALID_VAL;
            }
        }
    }
    li.peeled = 1u;
}

// Shared helper replacing a recognized inner loop with a single `VecLoopKernel` + `Jump(exit)`!
bool commit_vec_plan(MidGraph& g, LoopInfo& li, const ArenaVec<BlockId>& body_blks, VecKernelPlan plan,
                     ValId acc_param, RepKind res_rep, ValId k_a, ValId k_b, ValId k_c,
                     const MidInst* preserved_stop, const char* intr_name, const char* intr_desc) noexcept {
    plan.bc_pc = g.blocks[li.header].bc_start;
    const uint16_t plan_id = static_cast<uint16_t>(g.vec_plans.size());
    if (!g.vec_plans.push_back(plan)) return false;

    ValId vres = INVALID_VAL;
    if (res_rep != RepKind::Void) {
        ValMeta rm{}; rm.rep = res_rep; rm.own = OwnKind::Unboxed;
        vres = g.new_val(rm);
        if (vres == INVALID_VAL) return false;
    }

    auto& hblk = g.blocks[li.header];
    const uint32_t nhead = static_cast<uint32_t>(g.insts.size());
    if (preserved_stop) (void)g.insts.push_back(*preserved_stop);
    (void)g.insts.push_back(MidInst{.op = MidOp::VecLoopKernel, .sub_op = static_cast<uint8_t>(plan.kind),
                                    .bc_pc = hblk.bc_start, .dst = vres, .a = k_a, .b = k_b, .c = k_c, .imm = static_cast<int32_t>(plan_id)});
    (void)g.insts.push_back(MidInst{.op = MidOp::Jump, .bc_pc = hblk.bc_start, .imm = static_cast<int32_t>(li.exit_block)});
    hblk.inst_head = nhead;
    hblk.inst_count = static_cast<uint32_t>(g.insts.size()) - nhead;
    hblk.flags = static_cast<uint8_t>((hblk.flags & ~block_flags::BF_LOOP_HEADER) | block_flags::BF_VECTORIZED);

    const auto old_exit_args = g.edge_arg_span(li.header, 1u);
    const uint32_t new_eoff = static_cast<uint32_t>(g.edge_args.size());
    for (ValId ev : old_exit_args) (void)g.edge_args.push_back((acc_param != INVALID_VAL && ev == acc_param) ? vres : ev);
    hblk.succ0 = li.exit_block; hblk.succ1 = INVALID_BLOCK;
    hblk.edge_arg_off = new_eoff; hblk.edge0_argc = static_cast<uint8_t>(old_exit_args.size()); hblk.edge1_argc = 0u;

    for (BlockId b : body_blks) if (b != li.header) g.blocks[b].flags |= block_flags::BF_DEAD;
    if (acc_param != INVALID_VAL && vres != INVALID_VAL) {
        ArenaVec<uint8_t> skip_hdr(*g.arena);
        if (skip_hdr.resize_zeroed(g.blocks.size())) {
            skip_hdr[li.header] = 1u;
            for_each_non_body_use(g, skip_hdr, g.blocks.size(), [&](ValId& u) noexcept { if (u == acc_param) u = vres; });
        }
    }
    li.vectorized = 1u;
    g.uses_vec_ops = 1u;
    if (g.unit) record_intrinsic(g.unit, g.line_for_pc(hblk.bc_start), intr_name, intr_desc);
    return true;
}

// Native MachProgram `Vec*` + `ExternalSpan` Loop Vectorizer (Retires hwy_splice!)
bool try_vectorize_loop(MidGraph& g, LoopInfo& li, const ArenaVec<BlockId>& body_blks,
                        const ArenaVec<BlockId>& rpo, const MidPredGraph& pg,
                        const ArenaVec<BlockId>& idom) noexcept {
    if (li.vectorized || !li.is_innermost || li.header >= g.blocks.size() ||
        li.preheader == INVALID_BLOCK || li.exit_block == INVALID_BLOCK) return false;
    const size_t nv = g.vals.size(), nb = g.blocks.size();
    const auto hinsts = g.block_insts(li.header);
    if (hinsts.empty() || hinsts.back().op != MidOp::BranchCmpI64 || static_cast<CondCode>(hinsts.back().sub_op) != CondCode::Lt) return false;
    const ValId iv = hinsts.back().a, stop_v = hinsts.back().b;
    BlockId back_blks[2]{INVALID_BLOCK, INVALID_BLOCK};
    uint32_t back_sidx[2]{0u, 0u}, n_be = 0u, n_pre = 0u;
    if (!for_each_pred(pg, li.header, [&](BlockId p, uint32_t tag) noexcept {
            if (tag > 1u) return false;
            if (p == li.preheader) { ++n_pre; return true; }
            if (n_be >= 2u) return false;
            back_blks[n_be] = p; back_sidx[n_be++] = tag;
            return true;
        }) || n_pre != 1u || n_be == 0u) return false;

    const auto hparams = g.block_param_span(li.header);
    const auto& pre = g.blocks[li.preheader];
    const auto pargs = g.edge_arg_span(li.preheader, (pre.succ0 == li.header) ? 0u : 1u);
    if (hparams.size() != pargs.size()) return false;
    std::span<const ValId> bargs[2];
    for (uint32_t bi = 0u; bi < n_be; ++bi) {
        bargs[bi] = g.edge_arg_span(back_blks[bi], back_sidx[bi]);
        if (bargs[bi].size() != hparams.size()) return false;
    }

    size_t iv_pi = hparams.size();
    ValId start_v = INVALID_VAL, iv_next_v = INVALID_VAL;
    for (size_t pi = 0; pi < hparams.size(); ++pi) {
        if (hparams[pi] == iv) {
            iv_pi = pi; start_v = pargs[pi]; iv_next_v = bargs[0][pi];
            if (n_be == 2u && bargs[1][pi] != iv_next_v) return false;
            break;
        }
    }
    if (iv_pi >= hparams.size() || start_v == INVALID_VAL || iv_next_v == INVALID_VAL) return false;

    // Track interior blocks, defs, and verify NO interior def (other than the single acc param) escapes `body_blks`!
    CompileArena& arena = *g.arena;
    ArenaVec<uint8_t> in_body(arena), def_in_body(arena);
    ArenaVec<const MidInst*> def_of(arena);
    ArenaVec<BlockId> def_blk(arena);
    if (!in_body.resize_zeroed(nb) || !def_in_body.resize_zeroed(nv) || !def_of.resize(nv, nullptr) ||
        !def_blk.resize(nv, INVALID_BLOCK)) return false;
    for (BlockId b : body_blks) {
        if (b >= nb) return false;
        in_body[b] = 1u;
        for (ValId pv : g.block_param_span(b)) if (pv < nv) { def_in_body[pv] = 1u; def_blk[pv] = b; }
        for (const auto& inst : g.block_insts(b)) {
            if (inst.dst != INVALID_VAL && inst.dst < nv) { def_in_body[inst.dst] = 1u; def_of[inst.dst] = &inst; def_blk[inst.dst] = b; }
        }
    }
    // Check that no block in `body_blks` exits anywhere except `li.header -> li.exit_block`!
    for (BlockId b : body_blks) {
        const auto& blk = g.blocks[b];
        if ((blk.succ0 != INVALID_BLOCK && blk.succ0 < nb && !in_body[blk.succ0] && (b != li.header || blk.succ0 != li.exit_block)) ||
            (blk.succ1 != INVALID_BLOCK && blk.succ1 < nb && !in_body[blk.succ1] && (b != li.header || blk.succ1 != li.exit_block))) {
            return false;
        }
    }

    ValId body_iv = iv;
    if (const BlockId sb = g.blocks[li.header].succ0; sb != INVALID_BLOCK && sb < nb) {
        const auto sp = g.block_param_span(sb), sa = g.edge_arg_span(li.header, 0u);
        for (size_t k = 0; k < sp.size() && k < sa.size(); ++k) if (sa[k] == iv) { body_iv = sp[k]; break; }
    }
    auto is_iv = [&](ValId v) noexcept { return v == iv || v == body_iv; };
    auto get_const_i64 = [&](ValId v, int64_t& out) noexcept -> bool {
        if (v >= nv) return false;
        if ((g.vals[v].flags & val_flags::VF_CONST_VAL) != 0u && g.vals[v].extra_id < g.const_i64_pool.size()) {
            out = g.const_i64_pool[g.vals[v].extra_id]; return true;
        }
        if (def_of[v] && def_of[v]->op == MidOp::ConstI64 && def_of[v]->imm >= 0 &&
            static_cast<size_t>(def_of[v]->imm) < g.const_i64_pool.size()) {
            out = g.const_i64_pool[static_cast<size_t>(def_of[v]->imm)]; return true;
        }
        return false;
    };
    auto is_const_eq = [&](ValId v, int64_t val) noexcept { int64_t c = 0; return get_const_i64(v, c) && c == val; };

    auto is_comm_pair = [](const MidInst& ins, ValId x, ValId y) noexcept {
        return x != INVALID_VAL && y != INVALID_VAL && ((ins.a == x && ins.b == y) || (ins.a == y && ins.b == x));
    };
    auto is_comm_const = [&](const MidInst& ins, ValId x, int64_t c) noexcept {
        return x != INVALID_VAL && ((ins.a == x && is_const_eq(ins.b, c)) || (ins.b == x && is_const_eq(ins.a, c)));
    };
    auto is_span_ld = [&](const MidInst& ins, SpanDType dt, ValId idx_v) noexcept {
        return ins.op == MidOp::LoadSpanElem && static_cast<SpanDType>(ins.sub_op) == dt &&
               idx_v != INVALID_VAL && ins.b == idx_v && !def_in_body[ins.a];
    };

    // Strictly verify `iv_next_v == iv + 1` (unit step == +1)!
    const MidInst* iv_step_inst = (iv_next_v < nv) ? def_of[iv_next_v] : nullptr;
    if (!iv_step_inst || !is_add_i64(iv_step_inst->op) ||
        !((is_iv(iv_step_inst->a) && is_const_eq(iv_step_inst->b, 1)) || (is_iv(iv_step_inst->b) && is_const_eq(iv_step_inst->a, 1)))) return false;

    auto is_body_skip = [&](const MidInst& ins) noexcept {
        return &ins == iv_step_inst || ins.op == MidOp::Jump || ins.op == MidOp::EvalFuelCheck ||
               ins.op == MidOp::Copy || ins.op == MidOp::ConstI64;
    };

    // Header may only contain EvalFuelCheck, optional SeqLenFast(stop_v), optional iv_step_inst, and BranchCmpI64!
    for (size_t hi = 0; hi + 1u < hinsts.size(); ++hi) {
        const auto& ins = hinsts[hi];
        if (ins.op == MidOp::EvalFuelCheck || &ins == iv_step_inst || (ins.op == MidOp::SeqLenFast && ins.dst == stop_v)) continue;
        return false;
    }

    // Helper: verify all other header params are invariant across ALL back-edges and no other body def escapes `body_blks`.
    auto verify_loop_interface = [&](ValId allowed_acc) noexcept -> bool {
        for (size_t pi = 0; pi < hparams.size(); ++pi) {
            if (pi == iv_pi || hparams[pi] == allowed_acc) continue;
            for (uint32_t bi = 0u; bi < n_be; ++bi) if (bargs[bi][pi] != hparams[pi] && bargs[bi][pi] != pargs[pi]) return false;
        }
        bool bad_esc = false;
        for_each_non_body_use(g, in_body, nb, [&](ValId& u) noexcept {
            if (u != INVALID_VAL && u < nv && def_in_body[u] && u != allowed_acc) bad_esc = true;
        });
        for (ValId ev : g.edge_arg_span(li.header, 1u)) {
            if (ev != INVALID_VAL && ev < nv && def_in_body[ev] && ev != allowed_acc) bad_esc = true;
        }
        return !bad_esc;
    };

    const bool header_post_se = (li.header < g.block_post_se.size() && g.block_post_se[li.header] != 0u);
    const auto largs = bargs[0];

    // 1. Canonical 2-block / 3-block straight-line F64 Span/List Sum or Dot!
    if (n_be == 1u && (body_blks.size() == 2u || body_blks.size() == 3u)) {
        BlockId chain[2]{INVALID_BLOCK, INVALID_BLOCK};
        size_t nchain = 0u;
        const BlockId fb = g.blocks[li.header].succ0;
        if (fb != INVALID_BLOCK && fb != li.header && fb < nb && g.blocks[fb].succ1 == INVALID_BLOCK) {
            if (body_blks.size() == 2u && g.blocks[fb].succ0 == li.header) { chain[0] = fb; nchain = 1u; }
            else if (body_blks.size() == 3u) {
                const BlockId sb = g.blocks[fb].succ0;
                if (sb != INVALID_BLOCK && sb != li.header && sb != fb && sb < nb &&
                    g.blocks[sb].succ0 == li.header && g.blocks[sb].succ1 == INVALID_BLOCK) {
                    chain[0] = fb; chain[1] = sb; nchain = 2u;
                }
            }
        }
        ValId span_a = INVALID_VAL, span_b = INVALID_VAL, load_a = INVALID_VAL, load_b = INVALID_VAL;
        ValId acc_param = INVALID_VAL, acc_init = INVALID_VAL, mul_res = INVALID_VAL, add_res = INVALID_VAL;
        size_t acc_pi = hparams.size();
        bool saw_mul = false, saw_add = false, saw_bad = (nchain == 0u);
        uint8_t rank_mode = 0u;
        for (size_t ci = 0u; ci < nchain && !saw_bad; ++ci) {
            for (const auto& inst : g.block_insts(chain[ci])) {
                if (&inst == iv_step_inst) continue;
                if (inst.op == MidOp::Jump || inst.op == MidOp::EvalFuelCheck || inst.op == MidOp::Copy ||
                    inst.op == MidOp::ConstI64 || inst.op == MidOp::ConstF64) continue;
                if ((inst.op == MidOp::LoadSpanElem && static_cast<SpanDType>(inst.sub_op) == SpanDType::F64 && is_iv(inst.b)) ||
                    (inst.op == MidOp::LoadListElem && is_iv(inst.b) && g.type_of(inst.a) == &PyList_Type)) {
                    if (def_in_body[inst.a]) { saw_bad = true; break; }
                    if (inst.op == MidOp::LoadListElem) rank_mode = 2u;
                    if (span_a == INVALID_VAL) { span_a = inst.a; load_a = inst.dst; }
                    else if (span_b == INVALID_VAL) { span_b = inst.a; load_b = inst.dst; }
                    else { saw_bad = true; break; }
                } else if (inst.op == MidOp::UnboxF64 && (inst.a == load_a || inst.a == load_b)) {
                    if (inst.a == load_a) load_a = inst.dst; else load_b = inst.dst;
                } else if (inst.op == MidOp::MulF64 && !saw_mul && load_a != INVALID_VAL && load_b != INVALID_VAL &&
                           ((inst.a == load_a && inst.b == load_b) || (inst.a == load_b && inst.b == load_a))) {
                    saw_mul = true; mul_res = inst.dst;
                } else if (inst.op == MidOp::AddF64 && !saw_add) {
                    const ValId term = saw_mul ? mul_res : load_a;
                    if (term != INVALID_VAL && (inst.a == term || inst.b == term)) {
                        const ValId other = (inst.a == term) ? inst.b : inst.a;
                        for (size_t pi = 0; pi < hparams.size(); ++pi) {
                            if (hparams[pi] == other && g.vals[other].rep == RepKind::Float64) {
                                acc_param = other; acc_init = pargs[pi]; acc_pi = pi; add_res = inst.dst; saw_add = true; break;
                            }
                        }
                    }
                    if (!saw_add) { saw_bad = true; break; }
                } else { saw_bad = true; break; }
            }
        }
        const bool is_dot = (saw_mul && span_b != INVALID_VAL);
        const bool sum_or_dot_ok = !saw_bad && saw_add && span_a != INVALID_VAL && acc_param != INVALID_VAL &&
                                   acc_pi < largs.size() && largs[acc_pi] == add_res &&
                                   (is_dot || span_b == INVALID_VAL) &&
                                   (rank_mode == 0u || !header_post_se ||
                                    (start_v < g.val_intervals.size() && g.val_intervals[start_v].is_non_negative())) &&
                                   verify_loop_interface(acc_param);
        if (sum_or_dot_ok) {
            MidInst preserved_stop{};
            bool has_ps = false;
            for (const auto& hi : hinsts) if (hi.dst == stop_v && hi.op == MidOp::SeqLenFast) { preserved_stop = hi; has_ps = true; break; }
            VecKernelPlan plan{.kind = is_dot ? VecKernelKind::Dot1DF64 : VecKernelKind::Sum1DF64, .rank_mode = rank_mode,
                               .ptr_a = span_a, .ptr_b = span_b, .start_v = start_v, .end_v = stop_v, .acc_in = acc_init};
            return commit_vec_plan(g, li, body_blks, plan, acc_param, RepKind::Float64, acc_init, start_v, stop_v,
                                   has_ps ? &preserved_stop : nullptr,
                                   is_dot ? "vec_dot_f64" : "ieee_tile_sum",
                                   is_dot ? "ieee_tile::dot_f64[8KiB]" : "ieee_tile::sum_f64[8KiB]");
        }
    }

    // 2. Strict exact-dataflow `PianorollFillU8I16`:
    //    cell = row + t; if v > u8[cell]: u8[cell] = v; cur = i16[cell] + v; i16[cell] = cur if cur < C else C
    if (n_be == 1u && verify_loop_interface(INVALID_VAL)) {
        ValId u8_span = INVALID_VAL, i16_span = INVALID_VAL, row_v = INVALID_VAL, cell_v = INVALID_VAL;
        ValId u8_ld_v = INVALID_VAL, i16_ld_v = INVALID_VAL, v_val = INVALID_VAL, cur_add_v = INVALID_VAL;
        ValId u8_cmp_v = INVALID_VAL, clamp_cmp_v = INVALID_VAL, i16_store_val = INVALID_VAL;
        BlockId u8_cmp_blk = INVALID_BLOCK, u8_store_blk = INVALID_BLOCK;
        BlockId clamp_cmp_blk = INVALID_BLOCK, i16_store_blk = INVALID_BLOCK;
        int64_t clamp_const = 0;
        bool has_u8_cmp = false, has_u8_store = false, has_clamp_cmp = false, has_i16_store = false, ok_fill = true;
        int n_u8_stores = 0, n_i16_stores = 0;

        // First scan in RPO order (defs strictly before uses!): reject ANY unknown op!
        for (BlockId b : rpo) {
            if (!in_body[b] || b == li.header || !ok_fill) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (is_body_skip(inst)) continue;
                if (is_add_i64(inst.op) && (is_iv(inst.a) || is_iv(inst.b)) && cell_v == INVALID_VAL) {
                    const ValId rv = is_iv(inst.a) ? inst.b : inst.a;
                    if (rv >= nv || def_in_body[rv]) { ok_fill = false; break; }
                    row_v = rv; cell_v = inst.dst;
                } else if (is_span_ld(inst, SpanDType::U8, cell_v) && u8_ld_v == INVALID_VAL) {
                    u8_span = inst.a; u8_ld_v = inst.dst;
                } else if (is_span_ld(inst, SpanDType::I16, cell_v) && i16_ld_v == INVALID_VAL) {
                    i16_span = inst.a; i16_ld_v = inst.dst;
                } else if ((inst.op == MidOp::CmpI64 || inst.op == MidOp::BranchCmpI64) && !has_u8_cmp && u8_ld_v != INVALID_VAL &&
                           ((static_cast<CondCode>(inst.sub_op) == CondCode::Gt && inst.b == u8_ld_v && !def_in_body[inst.a]) ||
                            (static_cast<CondCode>(inst.sub_op) == CondCode::Lt && inst.a == u8_ld_v && !def_in_body[inst.b]))) {
                    v_val = (static_cast<CondCode>(inst.sub_op) == CondCode::Gt) ? inst.a : inst.b;
                    has_u8_cmp = true; u8_cmp_v = inst.dst; u8_cmp_blk = b;
                } else if (inst.op == MidOp::StoreSpanElem && static_cast<SpanDType>(inst.sub_op) == SpanDType::U8 &&
                           inst.a == u8_span && inst.b == cell_v && v_val != INVALID_VAL && inst.c == v_val) {
                    has_u8_store = true; u8_store_blk = b; ++n_u8_stores;
                } else if (is_add_i64(inst.op) && cur_add_v == INVALID_VAL && is_comm_pair(inst, i16_ld_v, v_val)) {
                    cur_add_v = inst.dst;
                } else if ((inst.op == MidOp::CmpI64 || inst.op == MidOp::BranchCmpI64) && !has_clamp_cmp && cur_add_v != INVALID_VAL &&
                           static_cast<CondCode>(inst.sub_op) == CondCode::Lt && inst.a == cur_add_v &&
                           get_const_i64(inst.b, clamp_const) && clamp_const >= -32768 && clamp_const <= 32767) {
                    has_clamp_cmp = true; clamp_cmp_v = inst.dst; clamp_cmp_blk = b;
                } else if (inst.op == MidOp::BranchIf && ((u8_cmp_v != INVALID_VAL && inst.a == u8_cmp_v) ||
                                                          (clamp_cmp_v != INVALID_VAL && inst.a == clamp_cmp_v))) {
                    if (inst.a == u8_cmp_v) u8_cmp_blk = b; else clamp_cmp_blk = b;
                } else if (inst.op == MidOp::StoreSpanElem && static_cast<SpanDType>(inst.sub_op) == SpanDType::I16 &&
                           inst.a == i16_span && inst.b == cell_v) {
                    has_i16_store = true; i16_store_val = inst.c; i16_store_blk = b; ++n_i16_stores;
                } else { ok_fill = false; break; }
            }
        }
        // Verify control flow: u8_store_blk contains ONLY the U8 store + jump to u8_cmp_blk.succ1,
        // and i16_store_blk strictly dominates the loop latch (unconditional after the `if` merge)!
        bool u8_blk_clean = (u8_store_blk != INVALID_BLOCK && u8_cmp_blk != INVALID_BLOCK && u8_store_blk != u8_cmp_blk &&
                             g.blocks[u8_cmp_blk].succ0 == u8_store_blk && pg.count[u8_store_blk] == 1u &&
                             g.blocks[u8_store_blk].succ0 == g.blocks[u8_cmp_blk].succ1 &&
                             g.blocks[u8_store_blk].succ1 == INVALID_BLOCK &&
                             i16_store_blk != INVALID_BLOCK && i16_store_blk != u8_store_blk &&
                             mid_dominates(idom, i16_store_blk, back_blks[0]));
        if (u8_blk_clean) {
            for (const auto& ui : g.block_insts(u8_store_blk)) {
                if (is_body_skip(ui) || (ui.op == MidOp::StoreSpanElem && static_cast<SpanDType>(ui.sub_op) == SpanDType::U8)) continue;
                u8_blk_clean = false; break;
            }
        }
        if (ok_fill && has_u8_cmp && has_u8_store && n_u8_stores == 1 && has_clamp_cmp && has_i16_store && n_i16_stores == 1 &&
            u8_blk_clean && clamp_cmp_blk != INVALID_BLOCK) {
            bool clamp_val_ok = false;
            // Find the merge block param `i16_store_val` receiving `cur_add_v` on true side and `clamp_const` on false side!
            const BlockId ct = g.blocks[clamp_cmp_blk].succ0, cf = g.blocks[clamp_cmp_blk].succ1;
            auto edge_arg_for = [&](BlockId src, BlockId dst, uint32_t sidx, size_t pi) noexcept -> ValId {
                if (src == INVALID_BLOCK || dst == INVALID_BLOCK) return INVALID_VAL;
                const auto ea = g.edge_arg_span(src, sidx);
                return (pi < ea.size()) ? ea[pi] : INVALID_VAL;
            };
            for (BlockId mb : body_blks) {
                const auto mp = g.block_param_span(mb);
                for (size_t pi = 0; pi < mp.size(); ++pi) {
                    if (mp[pi] != i16_store_val) continue;
                    ValId tv = (ct == mb) ? edge_arg_for(clamp_cmp_blk, mb, 0u, pi)
                             : (ct != INVALID_BLOCK && g.blocks[ct].succ0 == mb && g.blocks[ct].succ1 == INVALID_BLOCK
                                    ? edge_arg_for(ct, mb, 0u, pi) : INVALID_VAL);
                    ValId fv = (cf == mb) ? edge_arg_for(clamp_cmp_blk, mb, 1u, pi)
                             : (cf != INVALID_BLOCK && g.blocks[cf].succ0 == mb && g.blocks[cf].succ1 == INVALID_BLOCK
                                    ? edge_arg_for(cf, mb, 0u, pi) : INVALID_VAL);
                    if (tv == cur_add_v && is_const_eq(fv, clamp_const)) clamp_val_ok = true;
                }
            }
            const bool v_in_u8 = (v_val < g.val_intervals.size() && g.val_intervals[v_val].valid &&
                                  g.val_intervals[v_val].lo >= 0 && g.val_intervals[v_val].hi <= 255);
            if (clamp_val_ok && (v_in_u8 || !header_post_se)) {
                VecKernelPlan plan{.kind = VecKernelKind::PianorollFillU8I16, .sub_op = static_cast<uint8_t>(v_in_u8 ? 2u : 0u),
                                   .ptr_a = u8_span, .ptr_b = i16_span, .start_v = start_v, .end_v = stop_v,
                                   .scalar_a = row_v, .scalar_b = v_val, .const_clamp = clamp_const};
                return commit_vec_plan(g, li, body_blks, plan, INVALID_VAL, RepKind::Void, start_v, stop_v, v_val, nullptr,
                                       "vec_pianoroll_fill", "native_vec::u8_max_i16_sat");
            }
        }
    }

    // 3. Strict exact-dataflow `PianorollReduceI16`:
    //    if (fv[t >> 3] >> (t & 7)) & 1: cell = row + t; nv = (acc[cell] + vel[cell]) >> 1; acc[cell] = nv; chk += nv * w
    {
        ValId fv_span = INVALID_VAL, vel_span = INVALID_VAL, acc_span = INVALID_VAL;
        ValId byte_idx = INVALID_VAL, fv_byte = INVALID_VAL, bit_pos = INVALID_VAL, fv_sh = INVALID_VAL, bit_v = INVALID_VAL;
        ValId bit_bool = INVALID_VAL, row_v = INVALID_VAL, cell_v = INVALID_VAL, acc_ld = INVALID_VAL, vel_ld = INVALID_VAL;
        ValId sum_av = INVALID_VAL, nv_val = INVALID_VAL, w_val = INVALID_VAL, prod_v = INVALID_VAL, chk_add_v = INVALID_VAL;
        ValId chk_in_add = INVALID_VAL;
        const MidInst* prod_inst = nullptr;
        const MidInst* chk_add_inst = nullptr;
        BlockId mask_br_blk = INVALID_BLOCK, store_blk = INVALID_BLOCK;
        bool ok_red = true, has_i16_store = false;
        int n_stores = 0;

        for (BlockId b : rpo) {
            if (!in_body[b] || b == li.header || !ok_red) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (is_body_skip(inst)) continue;
                if (is_sar_i64(inst.op) && is_iv(inst.a) && is_const_eq(inst.b, 3) && byte_idx == INVALID_VAL) byte_idx = inst.dst;
                else if (is_span_ld(inst, SpanDType::U8, byte_idx) && fv_byte == INVALID_VAL) { fv_span = inst.a; fv_byte = inst.dst; }
                else if (inst.op == MidOp::BitAndI64 && bit_pos == INVALID_VAL && ((is_iv(inst.a) && is_const_eq(inst.b, 7)) || (is_iv(inst.b) && is_const_eq(inst.a, 7)))) bit_pos = inst.dst;
                else if (is_sar_i64(inst.op) && fv_byte != INVALID_VAL && bit_pos != INVALID_VAL && inst.a == fv_byte && inst.b == bit_pos && fv_sh == INVALID_VAL) fv_sh = inst.dst;
                else if (inst.op == MidOp::BitAndI64 && bit_v == INVALID_VAL && is_comm_const(inst, fv_sh, 1)) bit_v = inst.dst;
                else if (inst.op == MidOp::ToBoolPure && bit_v != INVALID_VAL && inst.a == bit_v && bit_bool == INVALID_VAL) bit_bool = inst.dst;
                else if (mask_br_blk == INVALID_BLOCK &&
                         ((inst.op == MidOp::BranchIf && ((bit_v != INVALID_VAL && inst.a == bit_v) || (bit_bool != INVALID_VAL && inst.a == bit_bool))) ||
                          (inst.op == MidOp::BranchCmpI64 && static_cast<CondCode>(inst.sub_op) == CondCode::Ne && is_comm_const(inst, bit_v, 0)))) mask_br_blk = b;
                else if (is_add_i64(inst.op) && (is_iv(inst.a) || is_iv(inst.b)) && cell_v == INVALID_VAL) {
                    const ValId rv = is_iv(inst.a) ? inst.b : inst.a;
                    if (rv >= nv || def_in_body[rv]) { ok_red = false; break; }
                    row_v = rv; cell_v = inst.dst;
                } else if (is_span_ld(inst, SpanDType::I16, cell_v) && acc_ld == INVALID_VAL) { acc_span = inst.a; acc_ld = inst.dst; }
                else if (is_span_ld(inst, SpanDType::U8, cell_v) && vel_ld == INVALID_VAL) { vel_span = inst.a; vel_ld = inst.dst; }
                else if (is_add_i64(inst.op) && sum_av == INVALID_VAL && is_comm_pair(inst, acc_ld, vel_ld)) sum_av = inst.dst;
                else if (is_sar_i64(inst.op) && sum_av != INVALID_VAL && inst.a == sum_av && is_const_eq(inst.b, 1) && nv_val == INVALID_VAL) nv_val = inst.dst;
                else if (inst.op == MidOp::StoreSpanElem && static_cast<SpanDType>(inst.sub_op) == SpanDType::I16 &&
                         inst.a == acc_span && inst.b == cell_v && nv_val != INVALID_VAL && inst.c == nv_val) { has_i16_store = true; store_blk = b; ++n_stores; }
                else if (is_mul_i64(inst.op) && nv_val != INVALID_VAL && prod_v == INVALID_VAL &&
                         ((inst.a == nv_val && !def_in_body[inst.b]) || (inst.b == nv_val && !def_in_body[inst.a]))) {
                    w_val = (inst.a == nv_val) ? inst.b : inst.a; prod_v = inst.dst; prod_inst = &inst;
                } else if (is_add_i64(inst.op) && prod_v != INVALID_VAL && chk_add_v == INVALID_VAL && (inst.a == prod_v || inst.b == prod_v)) {
                    chk_in_add = (inst.a == prod_v) ? inst.b : inst.a; chk_add_v = inst.dst; chk_add_inst = &inst;
                } else { ok_red = false; break; }
            }
        }

        if (ok_red && has_i16_store && n_stores == 1 && mask_br_blk != INVALID_BLOCK &&
            store_blk != INVALID_BLOCK && g.blocks[mask_br_blk].succ0 == store_blk && pg.count[store_blk] == 1u &&
            fv_span != INVALID_VAL && vel_span != INVALID_VAL && acc_span != INVALID_VAL &&
            acc_ld != INVALID_VAL && vel_ld != INVALID_VAL && sum_av != INVALID_VAL &&
            nv_val != INVALID_VAL && prod_v != INVALID_VAL && chk_add_v != INVALID_VAL &&
            def_blk[acc_ld] == store_blk && def_blk[vel_ld] == store_blk &&
            def_blk[sum_av] == store_blk && def_blk[nv_val] == store_blk &&
            def_blk[prod_v] == store_blk && def_blk[chk_add_v] == store_blk &&
            prod_inst != nullptr && chk_add_inst != nullptr) {
            // Find `chk_param` in header params and verify latch receives merge(chk_param on false, chk_add_v on true)!
            ValId chk_param = INVALID_VAL, chk_init = INVALID_VAL;
            size_t chk_pi = hparams.size();
            for (size_t pi = 0; pi < hparams.size(); ++pi) {
                if (hparams[pi] == chk_in_add && g.vals[chk_in_add].rep == RepKind::Int64) {
                    chk_param = hparams[pi]; chk_init = pargs[pi]; chk_pi = pi; break;
                }
            }
            bool chk_wire_ok = false;
            if (chk_param != INVALID_VAL && chk_pi < hparams.size()) {
                if (n_be == 1u) {
                    const ValId lchk = largs[chk_pi];
                    const BlockId mf = g.blocks[mask_br_blk].succ1;
                    if (mf != INVALID_BLOCK && mf < nb) {
                        const auto mps = g.block_param_span(mf);
                        for (size_t mpi = 0; mpi < mps.size(); ++mpi) {
                            if (mps[mpi] != lchk) continue;
                            const auto e_false = g.edge_arg_span(mask_br_blk, 1u);
                            const auto e_true = (g.blocks[store_blk].succ0 == mf) ? g.edge_arg_span(store_blk, 0u) : std::span<const ValId>{};
                            if (mpi < e_false.size() && mpi < e_true.size() &&
                                e_false[mpi] == chk_param && e_true[mpi] == chk_add_v) {
                                chk_wire_ok = true;
                            }
                        }
                    }
                } else if (n_be == 2u) {
                    auto find_be = [&](BlockId cur, uint32_t& out_bi) noexcept {
                        if (cur == INVALID_BLOCK || cur >= nb || cur == li.header) return;
                        for (uint32_t bi = 0u; bi < n_be; ++bi)
                            if (back_blks[bi] == cur && g.blocks[cur].succ0 == li.header && g.blocks[cur].succ1 == INVALID_BLOCK) { out_bi = bi; return; }
                    };
                    uint32_t f_bi = 99u, t_bi = 99u;
                    const BlockId f_blk = g.blocks[mask_br_blk].succ1;
                    if (f_blk == li.header) { for (uint32_t bi = 0u; bi < n_be; ++bi) if (back_blks[bi] == mask_br_blk && back_sidx[bi] == 1u) f_bi = bi; }
                    else find_be(f_blk, f_bi);
                    find_be(store_blk, t_bi);
                    if (f_bi < n_be && t_bi < n_be && f_bi != t_bi && bargs[f_bi][chk_pi] == chk_param && bargs[t_bi][chk_pi] == chk_add_v) chk_wire_ok = true;
                }
            }
            const bool chk_ovf_free = (prod_inst->op == MidOp::MulI64 && chk_add_inst->op == MidOp::AddI64);
            if (chk_wire_ok && (chk_ovf_free || !header_post_se) && verify_loop_interface(chk_param)) {
                VecKernelPlan plan{.kind = VecKernelKind::PianorollReduceI16, .sub_op = static_cast<uint8_t>(chk_ovf_free ? 1u : 0u),
                                   .ptr_a = vel_span, .ptr_b = acc_span, .ptr_c = fv_span,
                                   .start_v = start_v, .end_v = stop_v, .scalar_a = row_v, .scalar_b = w_val, .acc_in = chk_init};
                return commit_vec_plan(g, li, body_blks, plan, chk_param, RepKind::Int64, chk_init, start_v, stop_v, nullptr,
                                       "vec_pianoroll_reduce", "native_vec::dietz_avg_widen_sum");
            }
        }
    }
    return false;
}

} // namespace

void run_mid_loop_ver(MidGraph& g) noexcept {
    if (!g.arena || g.blocks.empty() || g.oom()) return;
    CompileArena& arena = *g.arena;
    const size_t nb = g.blocks.size();

    ArenaVec<BlockId> rpo(arena), idom(arena);
    compute_rpo_order(g, rpo);
    MidPredGraph pg(arena);
    if (rpo.empty() || !pg.build(g, rpo, true)) return;
    compute_mid_dominators(g, rpo, pg, idom);
    if (arena.oom()) return;

    g.loops.clear();
    ArenaVec<ArenaVec<BlockId>*> loop_bodies(arena), hdr_latches(arena);
    if (!hdr_latches.resize(nb, nullptr)) return;
    for (BlockId latch : rpo) {
        const auto& lblk = g.blocks[latch];
        if ((lblk.flags & block_flags::BF_DEAD) != 0u) continue;
        for (BlockId hdr : {lblk.succ0, lblk.succ1}) {
            if (hdr == INVALID_BLOCK || hdr >= nb || !mid_dominates(idom, hdr, latch)) continue;
            if (!hdr_latches[hdr] && !(hdr_latches[hdr] = arena_new<ArenaVec<BlockId>>(arena, arena))) return;
            (void)hdr_latches[hdr]->push_back(latch);
        }
    }

    for (BlockId hdr : rpo) {
        if (!hdr_latches[hdr] || hdr_latches[hdr]->empty()) continue;
        auto* body = arena_new<ArenaVec<BlockId>>(arena, arena);
        ArenaVec<uint8_t> in_loop(arena);
        ArenaVec<BlockId> work(arena);
        if (!body || !in_loop.resize_zeroed(nb) || !work.reserve(nb)) return;
        in_loop[hdr] = 1u;
        (void)body->push_back(hdr);
        for (BlockId latch : *hdr_latches[hdr]) {
            if (!in_loop[latch]) { in_loop[latch] = 1u; (void)body->push_back(latch); (void)work.push_back(latch); }
        }
        while (!work.empty()) {
            const BlockId cur = work.back();
            work.pop_back();
            (void)for_each_pred(pg, cur, [&](BlockId p, uint32_t tag) noexcept {
                if (tag <= 1u && !in_loop[p]) { in_loop[p] = 1u; (void)body->push_back(p); (void)work.push_back(p); }
                return true;
            });
        }

        LoopInfo li{};
        li.header = hdr;
        li.latch = (*hdr_latches[hdr])[0];
        li.block_count = static_cast<uint16_t>(body->size());
        int ext_preds = 0;
        (void)for_each_pred(pg, hdr, [&](BlockId p, uint32_t tag) noexcept {
            if (tag <= 1u && !in_loop[p]) { li.preheader = p; ++ext_preds; }
            return true;
        });
        if (ext_preds != 1) li.preheader = INVALID_BLOCK;

        for (BlockId bb : *body) {
            ++g.blocks[bb].loop_depth;
            const auto& b_ref = g.blocks[bb];
            li.inst_count = static_cast<uint16_t>(li.inst_count + b_ref.inst_count);
            for (const auto& inst : g.block_insts(bb)) li.effect_mask |= mid_op_effects(inst.op);
            if (b_ref.succ0 != INVALID_BLOCK && b_ref.succ0 < nb && !in_loop[b_ref.succ0] && li.exit_block == INVALID_BLOCK) li.exit_block = b_ref.succ0;
            if (b_ref.succ1 != INVALID_BLOCK && b_ref.succ1 < nb && !in_loop[b_ref.succ1] && li.exit_block == INVALID_BLOCK) li.exit_block = b_ref.succ1;
        }
        g.blocks[hdr].flags |= block_flags::BF_LOOP_HEADER;
        (void)g.loops.push_back(li);
        (void)loop_bodies.push_back(body);
    }

    for (size_t i = 0; i < g.loops.size(); ++i) {
        for (size_t j = 0; j < g.loops.size(); ++j) {
            if (i == j) continue;
            for (BlockId b : *loop_bodies[i]) if (b == g.loops[j].header) { g.loops[i].is_innermost = 0u; break; }
        }
    }

    run_wall3_interval_analysis(g, rpo, pg, idom, loop_bodies);

    for (size_t i = 0; i < g.loops.size() && !g.oom(); ++i) {
        if (!g.loops[i].is_innermost) continue;
        if (!try_vectorize_loop(g, g.loops[i], *loop_bodies[i], rpo, pg, idom)) {
            try_peel_loop(g, g.loops[i], *loop_bodies[i], pg, idom);
            hoist_loop_invariants(g, g.loops[i], *loop_bodies[i]);
        }
    }
}

} // namespace v16
