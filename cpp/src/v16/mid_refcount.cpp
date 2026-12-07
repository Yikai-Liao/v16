// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <cstdint>

namespace v16 {

using namespace v16::substrate;

namespace {

[[nodiscard]] bool is_no_reenter_val(const MidGraph& g, ValId v) noexcept {
    if (v == INVALID_VAL || v >= g.vals.size()) return false;
    const auto& vm = g.vals[v];
    if ((vm.flags & val_flags::VF_NO_REENTER_DEALLOC) != 0u) return true;
    if ((vm.flags & val_flags::VF_EXACT_TYPE) != 0u && vm.type_id != 0u &&
        vm.type_id < g.type_table.size()) {
        return is_exact_primitive_type(g.type_table[vm.type_id]);
    }
    return false;
}

} // namespace

void run_mid_refcount(MidGraph& g) noexcept {
    if (!g.arena || g.blocks.empty() || g.oom()) return;
    CompileArena& arena = *g.arena;

    ArenaVec<BlockId> rpo(arena);
    compute_rpo_order(g, rpo);
    if (rpo.empty() || arena.oom()) return;

    const size_t nv = g.vals.size();
    const size_t nb = g.blocks.size();

    // Step 1: Identify every PyObj value's defining block, cross-block escapes, and uses across mutating ops!
    ArenaVec<BlockId> def_block(arena);
    ArenaVec<uint32_t> def_inst_pos(arena);
    ArenaVec<uint32_t> last_use_pos(arena); // within def_block
    ArenaVec<uint8_t> escapes_block(arena); // used in another block or in an edge_arg
    ArenaVec<uint8_t> used_in_return(arena);
    ArenaVec<uint8_t> crosses_mut_or_raise(arena);
    if (!def_block.resize(nv, INVALID_BLOCK) || !def_inst_pos.resize(nv, 0u) ||
        !last_use_pos.resize(nv, 0u) || !escapes_block.resize_zeroed(nv) ||
        !used_in_return.resize_zeroed(nv) || !crosses_mut_or_raise.resize_zeroed(nv)) {
        return;
    }

    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        for (ValId pv : g.block_param_span(b)) {
            if (pv < nv) {
                def_block[pv] = b;
                def_inst_pos[pv] = 0u;
                escapes_block[pv] = 1u; // Block params always get a persistent unwind slot when Owned!
            }
        }
        const auto ispan = g.block_insts(b);
        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            const auto& inst = ispan[ii];
            if (inst.dst != INVALID_VAL && inst.dst < nv) {
                def_block[inst.dst] = b;
                def_inst_pos[inst.dst] = ii + 1u;
                last_use_pos[inst.dst] = ii + 1u;
                // PyIterNext may return StopIteration sentinel `0x1`; keep in unwind slot (never raw DecRef(0x1)!).
                if (inst.op == MidOp::PyIterNext) escapes_block[inst.dst] = 1u;
            }
            if (inst.op == MidOp::PyUnpackSeq) {
                for (uint16_t k = 0; k < inst.c && inst.b + k < g.op_args.size(); ++k) {
                    const ValId ov = g.op_args[inst.b + k];
                    if (ov < nv) {
                        def_block[ov] = b;
                        def_inst_pos[ov] = ii + 1u;
                        last_use_pos[ov] = ii + 1u;
                        escapes_block[ov] = 1u;
                    }
                }
            }
        }
    }

    // Scan uses to compute intra-block last_use_pos and cross-block / return / raise-crossing flags!
    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const auto ispan = g.block_insts(b);
        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            const auto& inst = ispan[ii];
            for_each_inst_use(g, inst, [&](ValId v) noexcept {
                if (g.vals[v].rep != RepKind::PyObj) return;
                if (def_block[v] != b ||
                    ((mid_op_flags(inst.op) & mid_flags::MOF_TERMINATOR) != 0u && inst.op != MidOp::Return)) {
                    escapes_block[v] = 1u;
                } else if (ii + 1u > last_use_pos[v]) {
                    last_use_pos[v] = ii + 1u;
                }
                if (inst.op == MidOp::Return) used_in_return[v] = 1u;
            });
        }
        const uint32_t total_ea = static_cast<uint32_t>(blk.edge0_argc) + blk.edge1_argc;
        for (uint32_t k = 0; k < total_ea && blk.edge_arg_off + k < g.edge_args.size(); ++k) {
            const ValId ev = g.edge_args[blk.edge_arg_off + k];
            if (ev < nv && g.vals[ev].rep == RepKind::PyObj) {
                escapes_block[ev] = 1u;
            }
        }
    }

    // Check which intra-block PyObj values cross a mutating, re-entering, or raising instruction.
    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const auto ispan = g.block_insts(b);
        // Build prefix count of mutating/raising instructions in this block!
        ArenaVec<uint32_t> mut_prefix(arena);
        if (!mut_prefix.resize_zeroed(ispan.size() + 1u)) return;
        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            const uint8_t eff = mid_op_effects(ispan[ii].op);
            const bool hazard = mid_eff::has_observable_side_effect(eff) ||
                                (eff & mid_eff::EFF_MAY_RAISE) != 0u;
            mut_prefix[ii + 1u] = mut_prefix[ii] + (hazard ? 1u : 0u);
        }
        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            const ValId d = ispan[ii].dst;
            if (d == INVALID_VAL || d >= nv || g.vals[d].rep != RepKind::PyObj) continue;
            if (escapes_block[d]) {
                crosses_mut_or_raise[d] = 1u;
            } else if (last_use_pos[d] > ii + 1u) {
                if (mut_prefix[last_use_pos[d]] > mut_prefix[ii + 1u]) {
                    crosses_mut_or_raise[d] = 1u;
                }
            }
        }
    }

    // Step 2: Automated `BorrowedHeap -> Owned` promotion!
    // STRICT 3.15t SAFETY RULE:
    //   Under `Py_GIL_DISABLED`, NEVER sink or defer IncRef on `BorrowedHeap`!
    //   ONLY `Immortal` and `BorrowedRoot` (ParamArg) may skip hot-path IncRef and sink to exits.
    //   Under GIL 3.15, `BorrowedHeap` promotes to `Owned` whenever it crosses a mutating/raising op,
    //   escapes its block, or is returned!
    ArenaVec<uint8_t> promote_at_def(arena);
    if (!promote_at_def.resize_zeroed(nv)) return;

    for (ValId v = 1u; v < nv; ++v) {
        auto& vm = g.vals[v];
        if (vm.rep != RepKind::PyObj) continue;
        // Mark strict primitive `VF_NO_REENTER_DEALLOC` allowlist bit!
        if (is_no_reenter_val(g, v)) vm.flags |= val_flags::VF_NO_REENTER_DEALLOC;

        if (vm.own == OwnKind::BorrowedHeap) {
#if defined(Py_GIL_DISABLED)
            // Free-threaded 3.15t: ALWAYS promote BorrowedHeap immediately!
            const bool must_promote = true;
#else
            const bool must_promote = (escapes_block[v] != 0u || crosses_mut_or_raise[v] != 0u ||
                                       used_in_return[v] != 0u);
#endif
            if (must_promote) {
                vm.own = OwnKind::Owned;
                promote_at_def[v] = 1u;
            }
        }
    }

    // Step 3: Insert explicit `IncRef`, `DecRef`, `DecRefNoReenter`, and `Return` ownership handling!
    // Note: Values with `OwnKind::Owned` that escape their block or cross a raising op get `aux_tag = 1`
    //       so `mid_lower.cpp` backs them with a zero-initialized frame unwind slot (Py_SETREF + exception-safe!).
    //       Short-lived non-crossing `Owned` temporaries get `aux_tag = 0` (pure register, 0 stack traffic!).
    for (ValId v = 1u; v < nv; ++v) {
        auto& vm = g.vals[v];
        if (vm.rep == RepKind::PyObj && vm.own == OwnKind::Owned) {
            vm.aux_tag = (escapes_block[v] != 0u || crosses_mut_or_raise[v] != 0u) ? 1u : 0u;
        }
    }

    ArenaVec<MidInst> new_insts(arena);
    ArenaVec<ValId> dying(arena);
    if (!new_insts.reserve(g.insts.size() + nv) || !dying.reserve(16u)) return;

    for (BlockId b = 0u; b < nb; ++b) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const uint32_t nhead = static_cast<uint32_t>(new_insts.size());
        const auto ispan = g.block_insts(b);

        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            MidInst inst = ispan[ii];

            // Before `Return(v)`: HHVM cold-exit IncRef sinking!
            // - If `v` is Immortal or BorrowedRoot (or BorrowedHeap), emit `IncRef(v)` right here on return.
            // - If `v` is Owned and dies here (intra-block single-exit), ownership transfers directly (`imm = 1`)!
            // - If `v` is Owned and escapes/shared, emit `IncRef(v)` (`imm = 0`) so unwind slot still drops cleanly.
            if (inst.op == MidOp::Return && inst.a != INVALID_VAL && inst.a < nv &&
                g.vals[inst.a].rep == RepKind::PyObj) {
                const auto& rvm = g.vals[inst.a];
                if (rvm.own == OwnKind::Immortal || rvm.own == OwnKind::BorrowedRoot ||
                    rvm.own == OwnKind::BorrowedHeap) {
                    (void)new_insts.push_back(MidInst{
                        .op = MidOp::IncRef,
                        .bc_pc = inst.bc_pc,
                        .a = inst.a,
                    });
                    inst.imm = 0;
                } else if (rvm.own == OwnKind::Owned) {
                    // Transfer ownership cleanly from `inst.a` (mid_lower clears its unwind slot if aux_tag == 1!).
                    inst.imm = 1;
                }
            }

            if (!new_insts.push_back(inst)) return;

            // If this instruction defined a `BorrowedHeap` value promoted to `Owned`, emit `IncRef` right after!
            if (inst.dst != INVALID_VAL && inst.dst < nv && promote_at_def[inst.dst]) {
                (void)new_insts.push_back(MidInst{
                    .op = MidOp::IncRef,
                    .bc_pc = inst.bc_pc,
                    .a = inst.dst,
                    .imm = (g.vals[inst.dst].aux_tag != 0u) ? 1 : 0,
                });
            }

            // Emit exact last-use `DecRef` / `DecRefNoReenter` for intra-block `Owned` temporaries!
            // Never emit after a terminator (`Return`, `Raise`, `Reraise`, branches)!
            if ((mid_op_flags(inst.op) & mid_flags::MOF_TERMINATOR) == 0u) {
                dying.clear();
                for_each_inst_use(g, inst, [&](ValId v) noexcept {
                    if (g.vals[v].rep != RepKind::PyObj || g.vals[v].own != OwnKind::Owned) return;
                    if (def_block[v] != b || escapes_block[v] != 0u || used_in_return[v] != 0u) return;
                    if (last_use_pos[v] != ii + 1u) return;
                    for (ValId dv : dying) {
                        if (dv == v) return;
                    }
                    (void)dying.push_back(v);
                });
                // Also release immediately-dead unused Owned results (e.g., statement-discarded `POP_TOP`)!
                if (inst.dst != INVALID_VAL && inst.dst < nv &&
                    g.vals[inst.dst].rep == RepKind::PyObj && g.vals[inst.dst].own == OwnKind::Owned &&
                    def_block[inst.dst] == b && escapes_block[inst.dst] == 0u &&
                    used_in_return[inst.dst] == 0u && last_use_pos[inst.dst] == ii + 1u) {
                    (void)dying.push_back(inst.dst);
                }
                for (ValId dv : dying) {
                    const bool no_reenter = (g.vals[dv].flags & val_flags::VF_NO_REENTER_DEALLOC) != 0u;
                    (void)new_insts.push_back(MidInst{
                        .op = no_reenter ? MidOp::DecRefNoReenter : MidOp::DecRef,
                        .bc_pc = inst.bc_pc,
                        .a = dv,
                        .imm = (g.vals[dv].aux_tag != 0u) ? 1 : 0,
                    });
                }
            }
        }

        blk.inst_head = nhead;
        blk.inst_count = static_cast<uint32_t>(new_insts.size()) - nhead;
    }

    g.insts.clear();
    (void)g.insts.append(new_insts.span());
}

} // namespace v16
