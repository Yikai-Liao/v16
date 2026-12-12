// SPDX-License-Identifier: MIT
#include "substrate/prim/lower.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

#include "substrate/mach_ir.hpp"
#include "substrate/prim/scalar_eval.hpp"
#include "substrate/runtime/code_pool.hpp"

namespace v16::prim {

static_assert(offsetof(prim_call_out, status) == 0, "status must sit at byte 0");
static_assert(offsetof(prim_call_out, cutpoint_id) == 4, "cutpoint_id must sit at byte 4");
static_assert(offsetof(prim_call_out, fault_kind) == 6, "fault_kind must sit at byte 6");

namespace {

using substrate::CompileOptions;
using substrate::CompiledArtifact;
using substrate::CondCode;
using substrate::FrameSlot;
using substrate::InspectArtifact;
using substrate::MachInst;
using substrate::MachOp;
using substrate::MachProgram;
using substrate::RetKind;
using substrate::ShiftKind;
using substrate::TargetArch;
using substrate::VRegBank;
using substrate::kInvalidVReg;
using substrate::kMaxCallArgs;

uint64_t V16_PRESERVE_MOST shr_u64_leaf(uint64_t a, uint64_t b) noexcept {
    return (b < 64u) ? (a >> b) : 0ULL;
}

int64_t V16_PRESERVE_MOST floor_div_i64_leaf(int64_t a, int64_t b) noexcept {
    return (b != 0) ? floordiv_i64_nonzero(a, b) : 0;
}

int64_t V16_PRESERVE_MOST floor_mod_i64_leaf(int64_t a, int64_t b) noexcept {
    return (b != 0) ? mod_i64_nonzero(a, b) : 0;
}

uint64_t V16_PRESERVE_MOST div_u64_leaf(uint64_t a, uint64_t b) noexcept {
    return (b != 0ULL) ? (a / b) : 0ULL;
}

uint64_t V16_PRESERVE_MOST mod_u64_leaf(uint64_t a, uint64_t b) noexcept {
    return (b != 0ULL) ? (a % b) : 0ULL;
}

double floor_div_f64_leaf(double vx, double wx) noexcept { return floordiv_f64_nonzero(vx, wx); }

double floor_mod_f64_leaf(double vx, double wx) noexcept { return mod_f64_nonzero(vx, wx); }

double cvt_u64_to_f64_leaf(uint64_t x) noexcept { return static_cast<double>(x); }

[[nodiscard]] constexpr bool is_unsigned_int_rep(val_rep r) noexcept {
    return r == val_rep::bool_ || r == val_rep::u8 || r == val_rep::u16 ||
           r == val_rep::u32 || r == val_rep::u64;
}

[[nodiscard]] constexpr bool is_int_or_bool_rep(val_rep r) noexcept {
    return is_signed_int_rep(r) || is_unsigned_int_rep(r);
}

[[nodiscard]] constexpr uint32_t rep_bit_width(val_rep r) noexcept {
    switch (r) {
        case val_rep::bool_: return 1u;
        case val_rep::i8:
        case val_rep::u8:    return 8u;
        case val_rep::i16:
        case val_rep::u16:   return 16u;
        case val_rep::i32:
        case val_rep::u32:
        case val_rep::f32:   return 32u;
        default:             return 64u;
    }
}

[[nodiscard]] constexpr uint8_t rep_byte_width(val_rep r) noexcept {
    switch (r) {
        case val_rep::bool_:
        case val_rep::i8:
        case val_rep::u8:  return 1u;
        case val_rep::i16:
        case val_rep::u16: return 2u;
        case val_rep::i32:
        case val_rep::u32:
        case val_rep::f32: return 4u;
        default:           return 8u;
    }
}

[[nodiscard]] constexpr int64_t signed_rep_min(val_rep r) noexcept {
    switch (r) {
        case val_rep::i8:  return std::numeric_limits<int8_t>::min();
        case val_rep::i16: return std::numeric_limits<int16_t>::min();
        case val_rep::i32: return std::numeric_limits<int32_t>::min();
        default:           return std::numeric_limits<int64_t>::min();
    }
}

[[nodiscard]] constexpr uint16_t encode_sid(uint32_t node_id) noexcept {
    return (node_id < 0xFFFEu) ? static_cast<uint16_t>(node_id + 1u) : 0xFFFFu;
}

[[nodiscard]] constexpr uint32_t encode_line(prim_loc loc) noexcept {
    return (loc.py_lineno >= 0) ? static_cast<uint32_t>(loc.py_lineno) : 0u;
}

struct deopt_site {
    uint16_t lbl        = 0;
    uint16_t fault_kind = V16_FAULT_NONE;
    uint32_t bb_id      = 0;
    uint32_t step       = 0;
    uint16_t cp_id      = 0;
};

struct cold_decref_site {
    uint16_t cold_lbl = 0;
    uint16_t done_lbl = 0;
    uint16_t obj_vreg = kInvalidVReg;
};

struct hot_edge_move {
    uint16_t edge_lbl  = 0;
    uint16_t dst_lbl   = 0;
    uint32_t pred_bb   = 0;
    uint32_t target_bb = 0;
    uint8_t  arm       = 0;
    uint16_t sid       = 0;
    uint32_t line      = 0;
};

struct lower_ctx {
    const prim_graph&                      g;
    const lower_env&                       env;
    const lower_config&                    cfg;
    MachProgram&                           p;
    substrate::compile_arena&              arena;
    substrate::arena_vec<uint16_t>         vregs;
    substrate::arena_vec<uint16_t>         bb_lbls;
    substrate::arena_vec<uint8_t>          reachable;
    substrate::arena_vec<uint32_t>         rpo;
    substrate::arena_vec<uint32_t>         rpo_idx;
    substrate::arena_vec<uint32_t>         idom;
    substrate::arena_vec<uint32_t>         def_bb;
    substrate::arena_vec<uint32_t>         def_step;
    substrate::arena_vec<deopt_site>       deopt_sites;
    substrate::arena_vec<cold_decref_site> decref_sites;
    substrate::arena_vec<hot_edge_move>    edge_moves;
    uint16_t                               out_ptr_vreg    = kInvalidVReg;
    uint16_t                               detached_lbl    = 0xFFFFu;
    uint16_t                               oom_abort_lbl   = 0xFFFFu;
    uint32_t                               cur_step        = 0;
    uint32_t                               max_deopt_slots = 0;
    uint32_t                               max_helper_args = 0;
    FrameSlot                              scratch_8b{};
    FrameSlot                              err_i32_slot{};
    FrameSlot                              helper_args_slot{};
    FrameSlot                              deopt_slots_frame{};
    bool                                   use_pmost       = false;
    const char*                            err             = nullptr;

    lower_ctx(const prim_graph& graph, const lower_env& e, const lower_config& c,
              MachProgram& prog) noexcept
        : g(graph), env(e), cfg(c), p(prog), arena(prog.arena()),
          vregs(arena), bb_lbls(arena), reachable(arena), rpo(arena), rpo_idx(arena),
          idom(arena), def_bb(arena), def_step(arena), deopt_sites(arena),
          decref_sites(arena), edge_moves(arena),
          use_pmost(c.allow_pmost_abi && substrate::host_supports_pmost()) {}

    [[nodiscard]] bool fail(const char* msg) noexcept {
        if (err == nullptr) err = msg;
        return false;
    }

    void br_z(uint16_t v, uint16_t lbl, uint32_t ln = 0, uint16_t sid = 0) noexcept {
        p.emit(MachInst{.op = MachOp::BranchZero, .lhs = v, .target_label = lbl,
                        .ssa_id = sid, .py_line = ln});
    }

    void br_nz(uint16_t v, uint16_t lbl, uint32_t ln = 0, uint16_t sid = 0) noexcept {
        p.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = v, .target_label = lbl,
                        .ssa_id = sid, .py_line = ln});
    }

    void mov_v(bool flt, uint16_t dst, uint16_t src, uint32_t ln = 0, uint16_t sid = 0) noexcept {
        p.emit(MachInst{.op = flt ? MachOp::MovF64 : MachOp::MovReg, .dst = dst, .lhs = src,
                        .ssa_id = sid, .py_line = ln});
    }

    [[nodiscard]] uint16_t emit_un(MachOp op, bool flt, uint16_t lhs,
                                   uint32_t ln, uint16_t sid) noexcept {
        const uint16_t dst = p.new_vreg(flt);
        p.emit(MachInst{.op = op, .dst = dst, .lhs = lhs, .ssa_id = sid, .py_line = ln});
        return dst;
    }

    [[nodiscard]] uint16_t emit_cmp(bool flt, CondCode cc, uint16_t a, uint16_t b,
                                    uint32_t ln, uint16_t sid) noexcept {
        const uint16_t dst = p.new_vreg(false);
        p.emit(MachInst{.op = flt ? MachOp::CmpF64 : MachOp::CmpI64, .cond = cc,
                        .dst = dst, .lhs = a, .rhs = b, .ssa_id = sid, .py_line = ln});
        return dst;
    }

    [[nodiscard]] uint16_t emit_sel(bool flt, uint16_t tv, uint16_t fv, uint16_t cv,
                                    uint32_t ln, uint16_t sid) noexcept {
        const uint16_t dst = p.new_vreg(flt);
        p.emit(MachInst{.op = flt ? MachOp::SelectF64 : MachOp::SelectI64, .dst = dst,
                        .lhs = tv, .rhs = fv, .fn_vreg = cv, .ssa_id = sid, .py_line = ln});
        return dst;
    }

    [[nodiscard]] uint16_t canon_int(uint16_t v, val_rep r, uint32_t ln, uint16_t sid) noexcept {
        switch (r) {
            case val_rep::bool_: return p.and_imm(v, 1, ln, sid);
            case val_rep::u8:    return p.and_imm(v, 0xFF, ln, sid);
            case val_rep::u16:   return p.and_imm(v, 0xFFFF, ln, sid);
            case val_rep::u32:
                return p.sh_imm(
                    ShiftKind::ShrU, p.sh_imm(ShiftKind::Shl, v, 32, ln, sid), 32, ln, sid);
            case val_rep::i8:
                return p.sh_imm(
                    ShiftKind::Sar, p.sh_imm(ShiftKind::Shl, v, 56, ln, sid), 56, ln, sid);
            case val_rep::i16:
                return p.sh_imm(
                    ShiftKind::Sar, p.sh_imm(ShiftKind::Shl, v, 48, ln, sid), 48, ln, sid);
            case val_rep::i32:
                return p.sh_imm(
                    ShiftKind::Sar, p.sh_imm(ShiftKind::Shl, v, 32, ln, sid), 32, ln, sid);
            default:
                return v;
        }
    }

    [[nodiscard]] FrameSlot ensure_scratch_8b() noexcept {
        if (!scratch_8b.valid()) scratch_8b = p.alloc_slot(8u, 8u);
        return scratch_8b;
    }

    [[nodiscard]] FrameSlot ensure_err_slot() noexcept {
        if (!err_i32_slot.valid()) err_i32_slot = p.alloc_slot(8u, 8u);
        return err_i32_slot;
    }

    [[nodiscard]] uint16_t ensure_oom_abort_lbl() noexcept {
        if (oom_abort_lbl == 0xFFFFu) oom_abort_lbl = p.new_label();
        return oom_abort_lbl;
    }

    [[nodiscard]] uint16_t request_deopt(uint32_t bb_id, uint16_t cp_id,
                                         uint16_t fault = V16_FAULT_NONE) noexcept {
        const uint16_t lbl = p.new_label();
        (void)deopt_sites.push_back(deopt_site{lbl, fault, bb_id, cur_step, cp_id});
        return lbl;
    }

    void record_def(uint32_t node_id, uint32_t bb_id, uint16_t vr) noexcept {
        vregs[node_id] = vr;
        cur_step += 1u;
        def_bb[node_id] = bb_id;
        def_step[node_id] = cur_step;
    }

    [[nodiscard]] bool dominates(uint32_t a, uint32_t b) const noexcept {
        if (a == b) return true;
        if (a >= reachable.size() || b >= reachable.size()) return false;
        if (reachable[a] == 0u || reachable[b] == 0u) return false;
        uint32_t cur = b;
        while (cur != 0u) {
            const uint32_t next = idom[cur];
            if (next == a) return true;
            if (next == cur || next == UINT32_MAX) break;
            cur = next;
        }
        return a == 0u;
    }

    [[nodiscard]] bool compute_cfg_dominators() noexcept {
        const auto nb = static_cast<uint32_t>(g.blocks.size());
        if (!reachable.resize(nb, 0u) || !rpo_idx.resize(nb, UINT32_MAX) ||
            !idom.resize(nb, UINT32_MAX)) {
            return fail("COMPILE_ARENA_OOM");
        }
        struct dfs_frame { uint32_t bb = 0; uint8_t stage = 0; };
        substrate::arena_vec<dfs_frame> stk(arena);
        substrate::arena_vec<uint32_t> post(arena);
        if (!stk.push_back({0u, 0u})) return fail("COMPILE_ARENA_OOM");
        reachable[0u] = 1u;

        while (!stk.empty()) {
            dfs_frame& top = stk[stk.size() - 1u];
            const auto& bb = g.blocks[top.bb];
            if (bb.insts.empty()) return fail("EMPTY_PRIM_BLOCK");
            const auto& term = g.nodes[bb.insts.data[bb.insts.size - 1u]];
            const auto op = static_cast<prim_op>(term.op);

            uint32_t succs[2] = {UINT32_MAX, UINT32_MAX};
            uint32_t nsucc = 0u;
            if (op == prim_op::region_jump && term.aux_id != PRIM_RETURN_BB) {
                succs[nsucc] = term.aux_id;
                nsucc += 1u;
            } else if (op == prim_op::region_branch) {
                succs[0] = term.aux_id;
                succs[1] = term.extra_u16;
                nsucc = 2u;
            }
            if (top.stage < nsucc) {
                const uint32_t s = succs[top.stage];
                top.stage = static_cast<uint8_t>(top.stage + 1u);
                if (s >= nb) return fail("CFG_TARGET_OOB");
                if (reachable[s] == 0u) {
                    reachable[s] = 1u;
                    if (!stk.push_back({s, 0u})) return fail("COMPILE_ARENA_OOM");
                }
            } else {
                const uint32_t finished = top.bb;
                (void)stk.resize(stk.size() - 1u);
                if (!post.push_back(finished)) return fail("COMPILE_ARENA_OOM");
            }
        }

        if (!rpo.reserve(post.size())) return fail("COMPILE_ARENA_OOM");
        size_t rev = post.size();
        while (rev > 0u) {
            rev -= 1u;
            rpo_idx[post[rev]] = static_cast<uint32_t>(rpo.size());
            (void)rpo.push_back(post[rev]);
        }

        idom[0u] = 0u;
        auto meet_dom = [&](uint32_t b1, uint32_t b2) noexcept -> uint32_t {
            while (b1 != b2) {
                while (rpo_idx[b1] > rpo_idx[b2]) b1 = idom[b1];
                while (rpo_idx[b2] > rpo_idx[b1]) b2 = idom[b2];
            }
            return b1;
        };
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 1u; i < rpo.size(); i += 1u) {
                const uint32_t b = rpo[i];
                uint32_t nd = UINT32_MAX;
                for (const cfg_edge& e : g.blocks[b].in_edges.span()) {
                    if (e.pred_bb >= nb || reachable[e.pred_bb] == 0u) continue;
                    if (idom[e.pred_bb] == UINT32_MAX) continue;
                    nd = (nd == UINT32_MAX) ? e.pred_bb : meet_dom(e.pred_bb, nd);
                }
                if (nd != UINT32_MAX && idom[b] != nd) {
                    idom[b] = nd;
                    changed = true;
                }
            }
        }
        return true;
    }

    void emit_store_val_slot(uint16_t base_ptr, int32_t off, uint16_t vr, val_rep rep) noexcept {
        if (rep == val_rep::f64) {
            p.st_f64(base_ptr, off, vr);
        } else if (rep == val_rep::f32) {
            p.st_i64(base_ptr, off, p.imm_i64(0));
            p.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = base_ptr, .rhs = vr, .imm32 = off});
        } else {
            p.st_i64(base_ptr, off, vr);
        }
    }

    [[nodiscard]] uint16_t emit_c_call_i64(uint64_t fn_addr, std::span<const uint16_t> args,
                                           bool pmost, bool cold, bool has_dst,
                                           uint32_t ln, uint16_t sid) noexcept {
        const uint16_t ci = p.add_const_u64(fn_addr, "fn_i64");
        const uint16_t off = args.empty() ? 0u : p.push_call_args(args);
        const uint16_t dst = has_dst ? p.new_vreg(false) : kInvalidVReg;
        p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                        .is_cold_call = static_cast<uint8_t>(cold ? 1u : 0u),
                        .is_pmost_call = static_cast<uint8_t>(pmost ? 1u : 0u),
                        .num_call_args = static_cast<uint8_t>(args.size()),
                        .dst = dst, .const_idx = ci, .call_arg_off = off,
                        .ssa_id = sid, .py_line = ln});
        return dst;
    }

    [[nodiscard]] uint16_t emit_c_call_f64(uint64_t fn_addr, std::span<const uint16_t> args,
                                           bool cold, uint32_t ln, uint16_t sid) noexcept {
        const uint16_t ci = p.add_const_u64(fn_addr, "fn_f64");
        const uint16_t off = args.empty() ? 0u : p.push_call_args(args);
        const uint16_t dst = p.new_vreg(true);
        p.emit(MachInst{.op = MachOp::CallConstPtrF64,
                        .is_cold_call = static_cast<uint8_t>(cold ? 1u : 0u),
                        .num_call_args = static_cast<uint8_t>(args.size()),
                        .dst = dst, .const_idx = ci, .call_arg_off = off,
                        .ssa_id = sid, .py_line = ln});
        return dst;
    }

    [[nodiscard]] uint16_t emit_typed_load(uint16_t addr, int32_t off, val_rep rep,
                                           uint8_t byte_width, uint32_t ln, uint16_t sid) noexcept {
        if (rep == val_rep::f64) return p.ld_f64(addr, off, ln, sid);
        if (rep == val_rep::f32) {
            const uint16_t dst = p.new_vreg(true);
            p.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = dst, .lhs = addr,
                            .ssa_id = sid, .imm32 = off, .py_line = ln});
            return dst;
        }
        const uint8_t w = (byte_width != 0u) ? byte_width : rep_byte_width(rep);
        const bool sgn = is_signed_int_rep(rep);
        MachOp op = MachOp::LoadI64;
        if (w == 1u) op = sgn ? MachOp::LoadS8 : MachOp::LoadU8;
        else if (w == 2u) op = sgn ? MachOp::LoadS16 : MachOp::LoadU16;
        else if (w == 4u) op = sgn ? MachOp::LoadS32 : MachOp::LoadU32;
        else if (w != 8u) {
            (void)fail("INVALID_FIELD_BYTE_WIDTH");
            return kInvalidVReg;
        }
        const uint16_t dst = p.new_vreg(false);
        p.emit(MachInst{.op = op, .dst = dst, .lhs = addr,
                        .ssa_id = sid, .imm32 = off, .py_line = ln});
        return (rep == val_rep::bool_) ? p.and_imm(dst, 1, ln, sid) : dst;
    }

    [[nodiscard]] bool emit_typed_store(uint16_t addr, int32_t off, uint16_t val_vr, val_rep rep,
                                        uint8_t byte_width, uint32_t ln, uint16_t sid) noexcept {
        if (rep == val_rep::f64) {
            p.st_f64(addr, off, val_vr, ln, sid);
            return true;
        }
        if (rep == val_rep::f32) {
            p.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = addr, .rhs = val_vr,
                            .ssa_id = sid, .imm32 = off, .py_line = ln});
            return true;
        }
        const uint8_t w = (byte_width != 0u) ? byte_width : rep_byte_width(rep);
        MachOp op = MachOp::StoreI64;
        if (w == 1u) op = MachOp::StoreU8;
        else if (w == 2u) op = MachOp::StoreI16;
        else if (w == 4u) op = MachOp::StoreI32;
        else if (w != 8u) return fail("INVALID_FIELD_BYTE_WIDTH");
        p.emit(MachInst{.op = op, .lhs = addr, .rhs = val_vr,
                        .ssa_id = sid, .imm32 = off, .py_line = ln});
        return true;
    }

    [[nodiscard]] uint16_t scale_index_addr(uint16_t base, uint16_t idx, uint8_t elem_bytes,
                                            uint32_t ln, uint16_t sid) noexcept {
        int32_t shift = 0;
        if (elem_bytes == 2u) shift = 1;
        else if (elem_bytes == 4u) shift = 2;
        else if (elem_bytes == 8u) shift = 3;
        else if (elem_bytes != 1u) {
            (void)fail("INVALID_INDEX_ELEM_WIDTH");
            return kInvalidVReg;
        }
        const uint16_t off_v = (shift > 0) ? p.sh_imm(ShiftKind::Shl, idx, shift, ln, sid) : idx;
        return p.bin_i64(MachOp::AddI64, base, off_v, ln, sid);
    }

    [[nodiscard]] uint16_t spill_arg_ids(std::span<const uint32_t> ids,
                                         uint32_t ln, uint16_t sid) noexcept {
        if (ids.empty()) return p.imm_i64(0, ln, sid);
        const uint16_t args_ptr = p.slot_addr(helper_args_slot, 0u, ln, sid);
        for (size_t i = 0; i < ids.size(); i += 1u) {
            const uint32_t aid = ids[i];
            const auto off = static_cast<int32_t>(i * 8u);
            if (is_fp_rep(g.nodes[aid].rep)) p.st_f64(args_ptr, off, vregs[aid], ln, sid);
            else p.st_i64(args_ptr, off, vregs[aid], ln, sid);
        }
        return args_ptr;
    }

    void emit_parallel_edge_copies(uint32_t pred_bb, uint32_t target_bb, uint8_t arm,
                                   uint32_t ln, uint16_t sid) noexcept {
        const auto params = g.blocks[target_bb].params.span();
        const auto args = g.edge_args(pred_bb, arm);
        const size_t n = std::min(params.size(), args.size());
        if (n == 0u) return;

        uint16_t stack_tmps[32];
        uint16_t* tmps = stack_tmps;
        if (n > 32u) {
            auto buf = arena.alloc_array<uint16_t>(n);
            if (buf.empty()) return;
            tmps = buf.data();
        }
        for (size_t i = 0; i < n; i += 1u) {
            const uint16_t src = vregs[args[i]];
            const uint16_t dst = vregs[params[i]];
            if (src == dst || src == kInvalidVReg || dst == kInvalidVReg) {
                tmps[i] = kInvalidVReg;
                continue;
            }
            const bool flt = (p.vreg_bank(dst) == VRegBank::Fpr64);
            tmps[i] = p.new_vreg(flt);
            mov_v(flt, tmps[i], src, ln, sid);
        }
        for (size_t i = 0; i < n; i += 1u) {
            if (tmps[i] == kInvalidVReg) continue;
            const uint16_t dst = vregs[params[i]];
            mov_v(p.vreg_bank(dst) == VRegBank::Fpr64, dst, tmps[i], ln, sid);
        }
    }

    [[nodiscard]] bool lower_unbox_node(uint32_t bb_id, uint32_t node_id, const prim_node& n,
                                        uint32_t ln, uint16_t sid) noexcept {
        const uint16_t obj_v = vregs[n.lhs];
        const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
        br_z(obj_v, cold_lbl, ln, sid);

        if (is_fp_rep(n.rep)) {
            if (env.unbox_f64_fn == nullptr) return fail("MISSING_UNBOX_F64_FN");
            const uint16_t ok_ptr = p.slot_addr(ensure_err_slot(), 0u, ln, sid);
            (void)emit_typed_store(ok_ptr, 0, p.imm_i64(0, ln, sid), val_rep::i32, 4u, ln, sid);
            const uint16_t cargs[2] = {obj_v, ok_ptr};
            const uint16_t fv = emit_c_call_f64(
                reinterpret_cast<uint64_t>(env.unbox_f64_fn), cargs, false, ln, sid);
            br_z(emit_typed_load(ok_ptr, 0, val_rep::i32, 4u, ln, sid), cold_lbl, ln, sid);
            record_def(node_id, bb_id, fv);
            return true;
        }
        if (!is_int_or_bool_rep(n.rep)) return fail("UNSUPPORTED_UNBOX_REP");
        if (env.int_layout.enabled == 0u && env.unbox_int_fn == nullptr) {
            return fail("MISSING_UNBOX_INT_FN");
        }

        uint16_t res_v = p.new_vreg(false);
        const uint16_t done_lbl = p.new_label();
        const uint16_t slow_lbl = (env.unbox_int_fn != nullptr) ? p.new_label() : cold_lbl;

        if (env.int_layout.enabled != 0u) {
            const auto& il = env.int_layout;
            const uint16_t zero_lbl = p.new_label();
            const uint16_t sign_lbl = p.new_label();
            const uint16_t tag = p.ld_i64(obj_v, il.lv_tag_offset, ln, sid);
            const uint16_t cnt = p.sh_imm(ShiftKind::ShrU, tag, il.non_size_bits, ln, sid);
            br_z(cnt, zero_lbl, ln, sid);
            p.br_cmp_imm(CondCode::Ugt, cnt, 2, slow_lbl, ln, sid);

            const uint16_t mag = p.new_vreg(false);
            const uint16_t d0 = emit_typed_load(
                obj_v, il.ob_digit0_offset, val_rep::u32, 4u, ln, sid);
            mov_v(false, mag, d0, ln, sid);
            p.br_cmp_imm(CondCode::Eq, cnt, 1, sign_lbl, ln, sid);

            const uint16_t d1 = emit_typed_load(
                obj_v, static_cast<int32_t>(il.ob_digit0_offset) + 4, val_rep::u32, 4u, ln, sid);
            const uint16_t d1_sh = p.sh_imm(ShiftKind::Shl, d1, il.digit_shift, ln, sid);
            mov_v(false, mag, p.bin_i64(MachOp::OrI64, d0, d1_sh, ln, sid), ln, sid);

            p.mark(sign_lbl, ln);
            const uint16_t sign = p.and_imm(tag, il.sign_mask, ln, sid);
            if (is_unsigned_int_rep(n.rep)) {
                p.br_cmp_imm(CondCode::Eq, sign, 2, cold_lbl, ln, sid);
                mov_v(false, res_v, mag, ln, sid);
            } else {
                const uint16_t neg_m = emit_un(MachOp::NegI64, false, mag, ln, sid);
                const uint16_t is_neg = emit_cmp(
                    false, CondCode::Eq, sign, p.imm_i64(2, ln, sid), ln, sid);
                mov_v(false, res_v, emit_sel(false, neg_m, mag, is_neg, ln, sid), ln, sid);
            }
            p.jmp(done_lbl, ln, sid);

            p.mark(zero_lbl, ln);
            mov_v(false, res_v, p.imm_i64(0, ln, sid), ln, sid);
            p.jmp(done_lbl, ln, sid);
        }

        if (env.unbox_int_fn != nullptr) {
            p.mark(slow_lbl, ln);
            const uint16_t ok_ptr = p.slot_addr(ensure_err_slot(), 0u, ln, sid);
            (void)emit_typed_store(ok_ptr, 0, p.imm_i64(0, ln, sid), val_rep::i32, 4u, ln, sid);
            const uint16_t cargs[2] = {obj_v, ok_ptr};
            const uint16_t hv = emit_c_call_i64(
                reinterpret_cast<uint64_t>(env.unbox_int_fn), cargs, false, false, true, ln, sid);
            br_z(emit_typed_load(ok_ptr, 0, val_rep::i32, 4u, ln, sid), cold_lbl, ln, sid);
            if (n.rep == val_rep::u64) p.br_cmp_imm(CondCode::Lt, hv, 0, cold_lbl, ln, sid);
            mov_v(false, res_v, hv, ln, sid);
            p.jmp(done_lbl, ln, sid);
        }

        p.mark(done_lbl, ln);
        if (rep_bit_width(n.rep) < 64u) {
            if (is_unsigned_int_rep(n.rep)) p.br_cmp_imm(CondCode::Lt, res_v, 0, cold_lbl, ln, sid);
            const uint16_t narrow = canon_int(res_v, n.rep, ln, sid);
            p.br_cmp(CondCode::Ne, res_v, narrow, cold_lbl, ln, sid);
            res_v = narrow;
        }
        record_def(node_id, bb_id, res_v);
        return true;
    }

    [[nodiscard]] bool lower_node(uint32_t bb_id, uint32_t id) noexcept {
        const prim_node& n = g.nodes[id];
        const auto op = static_cast<prim_op>(n.op);
        const uint16_t sid = encode_sid(id);
        const uint32_t ln = (id < g.locs.size()) ? encode_line(g.locs[id]) : 0u;
        if (n.rep == val_rep::exact_acc) return fail("UNSUPPORTED_EXACT_ACC_IN_MACH");

        switch (op) {
            case prim_op::constant: {
                if (static_cast<const_kind>(n.subop) == const_kind::block_param) return true;
                if (n.lhs >= g.consts.size()) return fail("CONST_INDEX_OOB");
                const val_slot& s = g.consts[n.lhs];
                uint16_t vr = kInvalidVReg;
                if (n.rep == val_rep::f64) {
                    vr = p.imm_f64(s.f64, ln, sid);
                } else if (n.rep == val_rep::f32) {
                    const float fv = std::bit_cast<float>(static_cast<uint32_t>(s.u64));
                    vr = p.imm_f64(static_cast<double>(fv), ln, sid);
                } else if (n.rep == val_rep::bool_) {
                    vr = p.imm_i64((s.u64 & 1ULL) != 0ULL ? 1 : 0, ln, sid);
                } else if (is_signed_int_rep(n.rep)) {
                    vr = canon_int(p.imm_i64(s.i64, ln, sid), n.rep, ln, sid);
                } else {
                    vr = canon_int(
                        p.imm_i64(static_cast<int64_t>(s.u64), ln, sid), n.rep, ln, sid);
                }
                record_def(id, bb_id, vr);
                return true;
            }

            case prim_op::unary: {
                const auto k = static_cast<unary_kind>(n.subop);
                const auto pol = static_cast<ovf_policy>(n.policy);
                const uint16_t xv = vregs[n.lhs];
                if (is_fp_rep(n.rep)) {
                    MachOp mop = MachOp::NegF64;
                    if (k == unary_kind::neg) mop = MachOp::NegF64;
                    else if (k == unary_kind::abs) mop = MachOp::AbsF64;
                    else if (k == unary_kind::sqrt) {
                        if (pol != ovf_policy::wrap) {
                            p.br_fcmp(CondCode::Lt, xv, p.imm_f64(0.0, ln, sid),
                                      request_deopt(bb_id, n.aux_id), ln, sid);
                        }
                        mop = MachOp::SqrtF64;
                    } else return fail("INVALID_FP_UNARY");
                    record_def(id, bb_id, emit_un(mop, true, xv, ln, sid));
                    return true;
                }
                if (k == unary_kind::neg) {
                    if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep)) {
                        const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                        if (n.rep == val_rep::i64) {
                            const uint16_t dst = p.new_vreg(false);
                            p.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = dst,
                                            .lhs = p.imm_i64(0, ln, sid), .rhs = xv,
                                            .target_label = cold_lbl,
                                            .ssa_id = sid, .py_line = ln});
                            record_def(id, bb_id, dst);
                            return true;
                        }
                        p.br_cmp(CondCode::Eq, xv, p.imm_i64(signed_rep_min(n.rep), ln, sid),
                                 cold_lbl, ln, sid);
                    }
                    const uint16_t neg_v = emit_un(MachOp::NegI64, false, xv, ln, sid);
                    record_def(id, bb_id, canon_int(neg_v, n.rep, ln, sid));
                    return true;
                }
                if (k == unary_kind::bit_not) {
                    const uint16_t mask = p.imm_i64(n.rep == val_rep::bool_ ? 1 : -1, ln, sid);
                    const uint16_t xr = p.bin_i64(MachOp::XorI64, xv, mask, ln, sid);
                    record_def(id, bb_id, canon_int(xr, n.rep, ln, sid));
                    return true;
                }
                if (k == unary_kind::abs) {
                    if (is_unsigned_int_rep(n.rep)) {
                        record_def(id, bb_id, xv);
                        return true;
                    }
                    if (pol == ovf_policy::deopt_on_ovf) {
                        p.br_cmp(CondCode::Eq, xv, p.imm_i64(signed_rep_min(n.rep), ln, sid),
                                 request_deopt(bb_id, n.aux_id), ln, sid);
                    }
                    const uint16_t neg_v = emit_un(MachOp::NegI64, false, xv, ln, sid);
                    const uint16_t is_neg = emit_cmp(
                        false, CondCode::Lt, xv, p.imm_i64(0, ln, sid), ln, sid);
                    const uint16_t sel = emit_sel(false, neg_v, xv, is_neg, ln, sid);
                    record_def(id, bb_id, canon_int(sel, n.rep, ln, sid));
                    return true;
                }
                return fail("INVALID_INT_UNARY");
            }

            case prim_op::binary: {
                const auto k = static_cast<binary_kind>(n.subop);
                const auto pol = static_cast<ovf_policy>(n.policy);
                const uint16_t lv = vregs[n.lhs];
                const uint16_t rv = vregs[n.rhs];
                if (is_fp_rep(n.rep)) {
                    MachOp mop = MachOp::AddF64;
                    if (k == binary_kind::add) mop = MachOp::AddF64;
                    else if (k == binary_kind::sub) mop = MachOp::SubF64;
                    else if (k == binary_kind::mul) mop = MachOp::MulF64;
                    else if (k == binary_kind::div_ieee) {
                        if (pol != ovf_policy::wrap) {
                            p.br_fcmp(CondCode::Eq, rv, p.imm_f64(0.0, ln, sid),
                                      request_deopt(bb_id, n.aux_id), ln, sid);
                        }
                        mop = MachOp::DivF64;
                    } else return fail("INVALID_FP_BINARY");
                    record_def(id, bb_id, p.bin_f64(mop, lv, rv, ln, sid));
                    return true;
                }
                if (k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul) {
                    const bool trap = (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep));
                    if (trap && n.rep == val_rep::i64) {
                        const MachOp mop = (k == binary_kind::add) ? MachOp::AddI64Ovf
                                         : (k == binary_kind::sub) ? MachOp::SubI64Ovf
                                                                   : MachOp::MulI64Ovf;
                        const uint16_t dst = p.new_vreg(false);
                        p.emit(MachInst{.op = mop, .dst = dst, .lhs = lv, .rhs = rv,
                                        .target_label = request_deopt(bb_id, n.aux_id),
                                        .ssa_id = sid, .py_line = ln});
                        record_def(id, bb_id, dst);
                        return true;
                    }
                    const MachOp mop = (k == binary_kind::add) ? MachOp::AddI64
                                     : (k == binary_kind::sub) ? MachOp::SubI64 : MachOp::MulI64;
                    const uint16_t wide = p.bin_i64(mop, lv, rv, ln, sid);
                    const uint16_t narrow = canon_int(wide, n.rep, ln, sid);
                    if (trap) {
                        p.br_cmp(CondCode::Ne, wide, narrow,
                                 request_deopt(bb_id, n.aux_id), ln, sid);
                    }
                    record_def(id, bb_id, narrow);
                    return true;
                }
                if (k == binary_kind::bit_and || k == binary_kind::bit_or ||
                    k == binary_kind::bit_xor) {
                    const MachOp mop = (k == binary_kind::bit_and) ? MachOp::AndI64
                                     : (k == binary_kind::bit_or)  ? MachOp::OrI64 : MachOp::XorI64;
                    const uint16_t r = p.bin_i64(mop, lv, rv, ln, sid);
                    record_def(id, bb_id, canon_int(r, n.rep, ln, sid));
                    return true;
                }
                if (k == binary_kind::shl) {
                    if (pol != ovf_policy::wrap) {
                        const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                        p.br_cmp_imm(CondCode::Uge, rv, static_cast<int32_t>(rep_bit_width(n.rep)),
                                     cold_lbl, ln, sid);
                        const uint16_t narrow = canon_int(
                            p.bin_i64(MachOp::ShlI64, lv, rv, ln, sid), n.rep, ln, sid);
                        if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep)) {
                            const uint16_t back = p.bin_i64(MachOp::SarI64, narrow, rv, ln, sid);
                            p.br_cmp(CondCode::Ne, back, lv, cold_lbl, ln, sid);
                        }
                        record_def(id, bb_id, narrow);
                        return true;
                    }
                    const uint16_t sh = p.bin_i64(MachOp::ShlI64, lv, rv, ln, sid);
                    record_def(id, bb_id, canon_int(sh, n.rep, ln, sid));
                    return true;
                }
                if (k == binary_kind::shr) {
                    if (pol != ovf_policy::wrap) {
                        p.br_cmp_imm(CondCode::Uge, rv, static_cast<int32_t>(rep_bit_width(n.rep)),
                                     request_deopt(bb_id, n.aux_id), ln, sid);
                    }
                    if (n.rep == val_rep::u64) {
                        const uint16_t args[2] = {lv, rv};
                        const uint16_t dst = emit_c_call_i64(
                            reinterpret_cast<uint64_t>(&shr_u64_leaf),
                            args, use_pmost, false, true, ln, sid);
                        record_def(id, bb_id, dst);
                        return true;
                    }
                    const uint16_t sh = p.bin_i64(MachOp::SarI64, lv, rv, ln, sid);
                    record_def(id, bb_id, canon_int(sh, n.rep, ln, sid));
                    return true;
                }
                return fail("INVALID_INT_BINARY");
            }

            case prim_op::divmod_floor: {
                const auto k = static_cast<divmod_kind>(n.subop);
                const uint16_t lv = vregs[n.lhs];
                const uint16_t rv = vregs[n.rhs];
                const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                const uint16_t args[2] = {lv, rv};
                if (is_fp_rep(n.rep)) {
                    p.br_fcmp(CondCode::Eq, rv, p.imm_f64(0.0, ln, sid), cold_lbl, ln, sid);
                    const uint64_t fn = (k == divmod_kind::floor_div)
                        ? reinterpret_cast<uint64_t>(&floor_div_f64_leaf)
                        : reinterpret_cast<uint64_t>(&floor_mod_f64_leaf);
                    record_def(id, bb_id, emit_c_call_f64(fn, args, false, ln, sid));
                    return true;
                }
                br_z(rv, cold_lbl, ln, sid);
                if (is_signed_int_rep(n.rep)) {
                    const uint16_t ok_lbl = p.new_label();
                    p.br_cmp_imm(CondCode::Ne, rv, -1, ok_lbl, ln, sid);
                    p.br_cmp(CondCode::Eq, lv, p.imm_i64(signed_rep_min(n.rep), ln, sid),
                             cold_lbl, ln, sid);
                    p.mark(ok_lbl, ln);
                    const uint64_t fn = (k == divmod_kind::floor_div)
                        ? reinterpret_cast<uint64_t>(&floor_div_i64_leaf)
                        : reinterpret_cast<uint64_t>(&floor_mod_i64_leaf);
                    const uint16_t dst = emit_c_call_i64(fn, args, use_pmost, false, true, ln, sid);
                    record_def(id, bb_id, canon_int(dst, n.rep, ln, sid));
                    return true;
                }
                const uint64_t fn = (k == divmod_kind::floor_div)
                    ? reinterpret_cast<uint64_t>(&div_u64_leaf)
                    : reinterpret_cast<uint64_t>(&mod_u64_leaf);
                const uint16_t dst = emit_c_call_i64(fn, args, use_pmost, false, true, ln, sid);
                record_def(id, bb_id, canon_int(dst, n.rep, ln, sid));
                return true;
            }

            case prim_op::compare: {
                const auto pred = static_cast<CondCode>(n.subop);
                const bool flt = is_fp_rep(static_cast<val_rep>(n.policy));
                if (flt && static_cast<uint8_t>(pred) > static_cast<uint8_t>(CondCode::Ge)) {
                    return fail("INVALID_FP_CMP_PRED");
                }
                record_def(id, bb_id, emit_cmp(flt, pred, vregs[n.lhs], vregs[n.rhs], ln, sid));
                return true;
            }

            case prim_op::select: {
                const uint32_t cond_id = unpack_node_aux_u32(n);
                if (cond_id >= vregs.size()) return fail("SELECT_COND_OOB");
                record_def(id, bb_id,
                           emit_sel(is_fp_rep(n.rep), vregs[n.lhs], vregs[n.rhs],
                                    vregs[cond_id], ln, sid));
                return true;
            }

            case prim_op::cast: {
                const auto k = static_cast<cast_kind>(n.subop);
                const auto src_rep = static_cast<val_rep>(n.policy);
                const uint16_t sv = vregs[n.lhs];
                if (k == cast_kind::widen_exact) {
                    if (is_fp_rep(n.rep) && is_fp_rep(src_rep)) {
                        record_def(id, bb_id, sv);
                        return true;
                    }
                    if (is_fp_rep(n.rep) && is_int_or_bool_rep(src_rep)) {
                        record_def(id, bb_id, emit_un(MachOp::CvtI64ToF64, true, sv, ln, sid));
                        return true;
                    }
                    record_def(id, bb_id, canon_int(sv, n.rep, ln, sid));
                    return true;
                }
                if (k == cast_kind::int_to_float_ieee) {
                    if (!is_fp_rep(n.rep)) return fail("INVALID_INT_TO_FLOAT_DST");
                    if (src_rep == val_rep::u64) {
                        const uint16_t args[1] = {sv};
                        const uint16_t dst = emit_c_call_f64(
                            reinterpret_cast<uint64_t>(&cvt_u64_to_f64_leaf),
                            args, false, ln, sid);
                        record_def(id, bb_id, dst);
                        return true;
                    }
                    record_def(id, bb_id, emit_un(MachOp::CvtI64ToF64, true, sv, ln, sid));
                    return true;
                }
                if (k == cast_kind::narrow_checked) {
                    if (is_fp_rep(n.rep) && is_fp_rep(src_rep)) {
                        const uint16_t sp = p.slot_addr(ensure_scratch_8b(), 0u, ln, sid);
                        (void)emit_typed_store(sp, 0, sv, val_rep::f32, 4u, ln, sid);
                        record_def(id, bb_id, emit_typed_load(sp, 0, val_rep::f32, 4u, ln, sid));
                        return true;
                    }
                    const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                    if ((is_signed_int_rep(src_rep) && is_unsigned_int_rep(n.rep)) ||
                        (src_rep == val_rep::u64 && is_signed_int_rep(n.rep))) {
                        p.br_cmp_imm(CondCode::Lt, sv, 0, cold_lbl, ln, sid);
                    }
                    const uint16_t narrow = canon_int(sv, n.rep, ln, sid);
                    p.br_cmp(CondCode::Ne, sv, narrow, cold_lbl, ln, sid);
                    record_def(id, bb_id, narrow);
                    return true;
                }
                if (k == cast_kind::bitcast) {
                    if (is_fp_rep(src_rep) && !is_fp_rep(n.rep)) {
                        if (src_rep == val_rep::f64) {
                            const uint16_t bits = emit_un(
                                MachOp::BitcastF64ToI64, false, sv, ln, sid);
                            record_def(id, bb_id, canon_int(bits, n.rep, ln, sid));
                            return true;
                        }
                        const uint16_t sp = p.slot_addr(ensure_scratch_8b(), 0u, ln, sid);
                        (void)emit_typed_store(sp, 0, sv, val_rep::f32, 4u, ln, sid);
                        record_def(id, bb_id, emit_typed_load(sp, 0, n.rep, 4u, ln, sid));
                        return true;
                    }
                    if (!is_fp_rep(src_rep) && is_fp_rep(n.rep)) {
                        const uint16_t sp = p.slot_addr(ensure_scratch_8b(), 0u, ln, sid);
                        const uint8_t bw = (n.rep == val_rep::f32) ? 4u : 8u;
                        (void)emit_typed_store(sp, 0, sv, src_rep, bw, ln, sid);
                        record_def(id, bb_id, emit_typed_load(sp, 0, n.rep, bw, ln, sid));
                        return true;
                    }
                    record_def(id, bb_id, is_fp_rep(n.rep) ? sv : canon_int(sv, n.rep, ln, sid));
                    return true;
                }
                return fail("INVALID_CAST_KIND");
            }

            case prim_op::unbox:
                return lower_unbox_node(bb_id, id, n, ln, sid);

            case prim_op::box: {
                const auto src_rep = static_cast<val_rep>(n.policy);
                const uint16_t args[1] = {vregs[n.lhs]};
                uint16_t dst = kInvalidVReg;
                if (is_fp_rep(src_rep)) {
                    if (env.box_f64_fn == nullptr) return fail("MISSING_BOX_F64_FN");
                    const uint16_t ci = p.add_const_u64(
                        reinterpret_cast<uint64_t>(env.box_f64_fn), "box_f64");
                    dst = p.new_vreg(false);
                    p.emit(MachInst{.op = MachOp::CallConstPtrBoxF64, .num_call_args = 1u,
                                    .dst = dst, .const_idx = ci,
                                    .call_arg_off = p.push_call_args(args),
                                    .ssa_id = sid, .py_line = ln});
                } else {
                    if (env.box_int_fn == nullptr) return fail("MISSING_BOX_INT_FN");
                    dst = emit_c_call_i64(reinterpret_cast<uint64_t>(env.box_int_fn),
                                          args, false, false, true, ln, sid);
                }
                br_z(dst, ensure_oom_abort_lbl(), ln, sid);
                record_def(id, bb_id, dst);
                return true;
            }

            case prim_op::depend_watch:
                return true;

            case prim_op::guard_pred:
                br_z(vregs[n.lhs], request_deopt(bb_id, n.aux_id), ln, sid);
                return true;

            case prim_op::guard_epoch: {
                if (n.extra_u16 >= env.fields.size()) return fail("FIELD_DESC_OOB");
                const field_desc& fd = env.fields[n.extra_u16];
                const uint16_t cur_ep = emit_typed_load(
                    vregs[n.lhs], fd.byte_offset, val_rep::u64, fd.byte_width, ln, sid);
                if (err != nullptr) return false;
                uint16_t exp_v = kInvalidVReg;
                if (guard_epoch_has_ssa_rhs(n)) {
                    if (n.rhs >= vregs.size() || vregs[n.rhs] == kInvalidVReg) {
                        return fail("GUARD_EPOCH_RHS_UNDEF");
                    }
                    exp_v = vregs[n.rhs];
                } else {
                    exp_v = p.imm_i64(
                        static_cast<int64_t>(static_cast<uint64_t>(n.rhs)), ln, sid);
                }
                p.br_cmp(CondCode::Ne, cur_ep, exp_v, request_deopt(bb_id, n.aux_id), ln, sid);
                return true;
            }

            case prim_op::load_field: {
                if (n.aux_id >= env.fields.size()) return fail("FIELD_DESC_OOB");
                const field_desc& fd = env.fields[n.aux_id];
                const uint16_t vr = emit_typed_load(
                    vregs[n.lhs], fd.byte_offset, n.rep, fd.byte_width, ln, sid);
                if (err != nullptr) return false;
                record_def(id, bb_id, vr);
                return true;
            }

            case prim_op::store_field: {
                if (n.aux_id >= env.fields.size()) return fail("FIELD_DESC_OOB");
                const field_desc& fd = env.fields[n.aux_id];
                uint32_t val_id = n.rhs;
                if (n.extra_u16 > 0u) {
                    const auto extra = g.node_args(n.rhs, n.extra_u16);
                    if (extra.empty()) return fail("STORE_FIELD_ARGS_OOB");
                    val_id = extra[0];
                }
                return emit_typed_store(vregs[n.lhs], fd.byte_offset, vregs[val_id],
                                        g.nodes[val_id].rep, fd.byte_width, ln, sid);
            }

            case prim_op::load_indexed: {
                if (n.aux_id >= env.fields.size()) return fail("FIELD_DESC_OOB");
                const field_desc& fd = env.fields[n.aux_id];
                uint32_t idx_id = n.rhs;
                if (n.extra_u16 > 0u) {
                    const auto extra = g.node_args(n.rhs, n.extra_u16);
                    if (extra.empty()) return fail("LOAD_INDEXED_ARGS_OOB");
                    idx_id = extra[0];
                }
                const uint8_t ew = (fd.byte_width != 0u) ? fd.byte_width : rep_byte_width(n.rep);
                const uint16_t addr = scale_index_addr(vregs[n.lhs], vregs[idx_id], ew, ln, sid);
                if (err != nullptr) return false;
                const uint16_t vr = emit_typed_load(addr, fd.byte_offset, n.rep, ew, ln, sid);
                if (err != nullptr) return false;
                record_def(id, bb_id, vr);
                return true;
            }

            case prim_op::store_indexed: {
                if (n.aux_id >= env.fields.size()) return fail("FIELD_DESC_OOB");
                const field_desc& fd = env.fields[n.aux_id];
                const auto extra = g.node_args(n.rhs, n.extra_u16);
                if (extra.size() < 2u) return fail("STORE_INDEXED_ARGS_OOB");
                const val_rep vrep = g.nodes[extra[1]].rep;
                const uint8_t ew = (fd.byte_width != 0u) ? fd.byte_width : rep_byte_width(vrep);
                const uint16_t addr = scale_index_addr(vregs[n.lhs], vregs[extra[0]], ew, ln, sid);
                if (err != nullptr) return false;
                return emit_typed_store(addr, fd.byte_offset, vregs[extra[1]], vrep, ew, ln, sid);
            }

            case prim_op::alloc_virt:
                record_def(id, bb_id, p.imm_i64(0, ln, sid));
                return true;

            case prim_op::commit_virt: {
                if (env.direct_call_i64_fn == nullptr) return fail("UNLOWERED_VIRTUAL_OBJECT");
                const auto fields = g.node_args(n.rhs, n.extra_u16);
                const uint16_t args_ptr = spill_arg_ids(fields, ln, sid);
                const uint16_t err_ptr = p.slot_addr(ensure_err_slot(), 0u, ln, sid);
                (void)emit_typed_store(
                    err_ptr, 0, p.imm_i64(0, ln, sid), val_rep::i32, 4u, ln, sid);
                const uint16_t cargs[4] = {
                    p.imm_i64(static_cast<int64_t>(0x80000000ULL | n.aux_id), ln, sid),
                    args_ptr,
                    p.imm_i64(static_cast<int64_t>(fields.size()), ln, sid),
                    err_ptr,
                };
                const uint16_t dst = emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.direct_call_i64_fn),
                    cargs, false, false, true, ln, sid);
                br_nz(emit_typed_load(err_ptr, 0, val_rep::i32, 4u, ln, sid),
                      ensure_oom_abort_lbl(), ln, sid);
                br_z(dst, ensure_oom_abort_lbl(), ln, sid);
                record_def(id, bb_id, dst);
                return true;
            }

            case prim_op::retain_ref: {
                const uint16_t obj_v = vregs[n.lhs];
                const uint16_t skip_lbl = p.new_label();
                br_z(obj_v, skip_lbl, ln, sid);
                const bool inline_gil = (env.rc.is_free_threaded == 0u &&
                                         env.rc.inline_binding == V16_BIND_INLINE_OFFSET &&
                                         env.rc.refcnt_width == 8u &&
                                         env.rc.immortal_bit_check != 0u);
                if (inline_gil) {
                    const uint16_t rc_lo = emit_typed_load(
                        obj_v, env.rc.refcnt_offset, val_rep::u32, 4u, ln, sid);
                    const uint16_t mask = p.imm_i64(
                        static_cast<int64_t>(static_cast<uint64_t>(env.rc.immortal_bit_check)),
                        ln, sid);
                    br_nz(p.bin_i64(MachOp::AndI64, rc_lo, mask, ln, sid), skip_lbl, ln, sid);
                    const uint16_t rc64 = p.ld_i64(obj_v, env.rc.refcnt_offset, ln, sid);
                    p.st_i64(obj_v, env.rc.refcnt_offset, p.add_imm(rc64, 1, ln, sid), ln, sid);
                } else if (use_pmost && env.rc.incref_pmost != nullptr) {
                    const uint16_t args[1] = {obj_v};
                    (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.rc.incref_pmost),
                                          args, true, false, false, ln, sid);
                } else if (env.rc.incref_cabi != nullptr) {
                    const uint16_t args[1] = {obj_v};
                    (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.rc.incref_cabi),
                                          args, false, false, false, ln, sid);
                } else return fail("MISSING_RC_INCREF_FN");
                p.mark(skip_lbl, ln);
                record_def(id, bb_id, obj_v);
                return true;
            }

            case prim_op::release_ref: {
                const uint16_t obj_v = vregs[n.lhs];
                const uint16_t done_lbl = p.new_label();
                br_z(obj_v, done_lbl, ln, sid);
                const bool inline_gil = (env.rc.is_free_threaded == 0u &&
                                         env.rc.inline_binding == V16_BIND_INLINE_OFFSET &&
                                         env.rc.refcnt_width == 8u &&
                                         env.rc.immortal_bit_check != 0u &&
                                         env.rc.decref_cabi != nullptr);
                if (inline_gil) {
                    const uint16_t rc_lo = emit_typed_load(
                        obj_v, env.rc.refcnt_offset, val_rep::u32, 4u, ln, sid);
                    const uint16_t mask = p.imm_i64(
                        static_cast<int64_t>(static_cast<uint64_t>(env.rc.immortal_bit_check)),
                        ln, sid);
                    br_nz(p.bin_i64(MachOp::AndI64, rc_lo, mask, ln, sid), done_lbl, ln, sid);
                    const uint16_t cold_lbl = p.new_label();
                    (void)decref_sites.push_back({cold_lbl, done_lbl, obj_v});
                    const uint16_t rc64 = p.ld_i64(obj_v, env.rc.refcnt_offset, ln, sid);
                    p.br_cmp_imm(CondCode::Le, rc64, 1, cold_lbl, ln, sid);
                    p.st_i64(obj_v, env.rc.refcnt_offset, p.add_imm(rc64, -1, ln, sid), ln, sid);
                } else if (use_pmost && env.rc.decref_pmost != nullptr &&
                           env.rc.decref_cabi != nullptr) {
                    const uint16_t cold_lbl = p.new_label();
                    (void)decref_sites.push_back({cold_lbl, done_lbl, obj_v});
                    const uint16_t args[1] = {obj_v};
                    const uint16_t slow = emit_c_call_i64(
                        reinterpret_cast<uint64_t>(env.rc.decref_pmost),
                        args, true, false, true, ln, sid);
                    br_nz(slow, cold_lbl, ln, sid);
                } else if (env.rc.decref_cabi != nullptr) {
                    const uint16_t args[1] = {obj_v};
                    (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.rc.decref_cabi),
                                          args, false, false, false, ln, sid);
                } else return fail("MISSING_RC_DECREF_FN");
                p.mark(done_lbl, ln);
                return true;
            }

            case prim_op::borrow_pin:
                record_def(id, bb_id, vregs[n.lhs]);
                return true;

            case prim_op::critical_enter: {
                if (env.cs_enter_fn != nullptr) {
                    const uint16_t bv = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg)
                        ? vregs[n.rhs] : p.imm_i64(0, ln, sid);
                    const uint16_t args[3] = {
                        vregs[n.lhs], bv, p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid)};
                    (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.cs_enter_fn),
                                          args, false, false, false, ln, sid);
                }
                record_def(id, bb_id, p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid));
                return true;
            }

            case prim_op::critical_exit: {
                if (env.cs_exit_fn != nullptr) {
                    const uint16_t args[1] = {vregs[n.lhs]};
                    (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.cs_exit_fn),
                                          args, false, false, false, ln, sid);
                }
                return true;
            }

            case prim_op::region_branch: {
                const uint32_t t_bb = n.aux_id;
                const uint32_t f_bb = n.extra_u16;
                uint16_t t_lbl = bb_lbls[t_bb];
                if (!g.blocks[t_bb].params.empty()) {
                    t_lbl = p.new_label();
                    (void)edge_moves.push_back(
                        hot_edge_move{t_lbl, bb_lbls[t_bb], bb_id, t_bb, 0u, sid, ln});
                }
                br_nz(vregs[n.lhs], t_lbl, ln, sid);
                emit_parallel_edge_copies(bb_id, f_bb, 1u, ln, sid);
                p.jmp(bb_lbls[f_bb], ln, sid);
                return true;
            }

            case prim_op::region_jump: {
                if (n.aux_id == PRIM_RETURN_BB) {
                    const auto rets = g.edge_args(bb_id, 0u);
                    if (cfg.abi == entry_abi::c_scalar) {
                        if (rets.size() > 1u) return fail("MULTI_RETURN_REQUIRES_STATUS_OUT");
                        if (rets.empty()) {
                            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(0, ln, sid)});
                            return true;
                        }
                        p.emit(MachInst{
                            .op = (p.ret_kind == RetKind::F64) ? MachOp::RetF64 : MachOp::RetI64,
                            .lhs = vregs[rets[0]]});
                        return true;
                    }
                    if (rets.size() > 4u) return fail("TUPLE_RETURN_ARITY_EXCEEDED");
                    const uint16_t z = p.imm_i64(0, ln, sid);
                    p.st_i64(out_ptr_vreg, 0, z, ln, sid);
                    for (size_t j = 0; j < rets.size(); j += 1u) {
                        const uint32_t rid = rets[j];
                        const auto off = static_cast<int32_t>(
                            offsetof(prim_call_out, rets) + j * sizeof(val_slot));
                        emit_store_val_slot(out_ptr_vreg, off, vregs[rid], g.nodes[rid].rep);
                    }
                    p.emit(MachInst{.op = MachOp::RetI64, .lhs = z});
                    return true;
                }
                emit_parallel_edge_copies(bb_id, n.aux_id, 0u, ln, sid);
                p.jmp(bb_lbls[n.aux_id], ln, sid);
                return true;
            }

            case prim_op::call_direct: {
                if (env.direct_call_i64_fn == nullptr) return fail("MISSING_DIRECT_CALL_FN");
                const auto args = g.node_args(n.rhs, n.extra_u16);
                const uint16_t args_ptr = spill_arg_ids(args, ln, sid);
                const uint16_t err_ptr = p.slot_addr(ensure_err_slot(), 0u, ln, sid);
                (void)emit_typed_store(
                    err_ptr, 0, p.imm_i64(0, ln, sid), val_rep::i32, 4u, ln, sid);
                const uint16_t cargs[4] = {
                    p.imm_i64(static_cast<int64_t>(static_cast<uint64_t>(n.lhs)), ln, sid),
                    args_ptr,
                    p.imm_i64(static_cast<int64_t>(args.size()), ln, sid),
                    err_ptr,
                };
                const uint16_t raw_ret = emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.direct_call_i64_fn),
                    cargs, false, false, true, ln, sid);
                br_nz(emit_typed_load(err_ptr, 0, val_rep::i32, 4u, ln, sid),
                      request_deopt(bb_id, n.aux_id, V16_FAULT_CALLEE_EXC), ln, sid);
                if (n.rep == val_rep::void_) return true;
                if (is_fp_rep(n.rep)) {
                    const uint16_t sp = p.slot_addr(ensure_scratch_8b(), 0u, ln, sid);
                    p.st_i64(sp, 0, raw_ret, ln, sid);
                    record_def(id, bb_id, p.ld_f64(sp, 0, ln, sid));
                    return true;
                }
                record_def(id, bb_id, canon_int(raw_ret, n.rep, ln, sid));
                return true;
            }

            case prim_op::call_frame_pure: {
                if (n.lhs >= g.consts.size()) return fail("PURE_CALL_CONST_OOB");
                const uint64_t fn_addr = g.consts[n.lhs].u64;
                if (fn_addr == 0ULL) return fail("PURE_CALL_NULL_FN");
                const auto args = g.node_args(n.rhs, n.extra_u16);
                if (args.size() > kMaxCallArgs) return fail("PURE_CALL_ARITY_OOB");
                uint16_t cargs[kMaxCallArgs]{};
                for (size_t i = 0; i < args.size(); i += 1u) cargs[i] = vregs[args[i]];
                const std::span<const uint16_t> arg_span{cargs, args.size()};
                uint16_t dst = kInvalidVReg;
                if (is_fp_rep(n.rep)) {
                    dst = emit_c_call_f64(fn_addr, arg_span, false, ln, sid);
                } else {
                    dst = emit_c_call_i64(
                        fn_addr, arg_span, false, false, n.rep != val_rep::void_, ln, sid);
                    if (n.rep != val_rep::void_) dst = canon_int(dst, n.rep, ln, sid);
                }
                if (static_cast<pure_call_eff>(n.subop) != pure_call_eff::pure_total &&
                    n.rep == val_rep::obj_ref) {
                    br_z(dst, request_deopt(bb_id, n.aux_id, V16_FAULT_CALLEE_EXC), ln, sid);
                }
                if (n.rep != val_rep::void_) record_def(id, bb_id, dst);
                return true;
            }

            case prim_op::safepoint_poll: {
                if (env.eval_breaker_addr == nullptr) return true;
                const uint16_t ptr_ci = p.add_const_u64(
                    reinterpret_cast<uint64_t>(env.eval_breaker_addr), "eval_breaker");
                const uint16_t cur_eb = p.ld_i64(p.ld_cp(ptr_ci, ln, sid), 0, ln, sid);
                const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                if (env.clean_eval_breaker == 0u) {
                    br_nz(cur_eb, cold_lbl, ln, sid);
                } else {
                    const uint16_t clean_v = p.imm_i64(
                        static_cast<int64_t>(env.clean_eval_breaker), ln, sid);
                    p.br_cmp(CondCode::Ne, cur_eb, clean_v, cold_lbl, ln, sid);
                }
                return true;
            }

            case prim_op::deopt_continue:
                p.jmp(request_deopt(bb_id, n.aux_id, n.subop), ln, sid);
                return true;

            case prim_op::span_acquire:
                br_z(vregs[n.lhs], request_deopt(bb_id, n.aux_id), ln, sid);
                record_def(id, bb_id, vregs[n.lhs]);
                return true;

            case prim_op::span_release:
                return true;

            case prim_op::stream_kernel: {
                if (env.stream_exec_fn == nullptr) return fail("MISSING_STREAM_EXEC_FN");
                const auto ins = g.node_args(n.lhs, n.extra_u16);
                const uint16_t args_ptr = spill_arg_ids(ins, ln, sid);
                const uint16_t out_v = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg)
                    ? vregs[n.rhs] : p.imm_i64(0, ln, sid);
                const uint16_t cargs[4] = {
                    p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid),
                    args_ptr,
                    p.imm_i64(static_cast<int64_t>(ins.size()), ln, sid),
                    out_v,
                };
                const uint16_t raw_ret = emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.stream_exec_fn),
                    cargs, false, false, n.rep != val_rep::void_, ln, sid);
                if (n.rep == val_rep::void_) return true;
                if (is_fp_rep(n.rep)) {
                    const uint16_t sp = p.slot_addr(ensure_scratch_8b(), 0u, ln, sid);
                    p.st_i64(sp, 0, raw_ret, ln, sid);
                    record_def(id, bb_id, p.ld_f64(sp, 0, ln, sid));
                    return true;
                }
                record_def(id, bb_id, canon_int(raw_ret, n.rep, ln, sid));
                return true;
            }
        }
        return fail("UNKNOWN_PRIM_OP");
    }

    void emit_deopt_return_tail(uint16_t cp_id, uint16_t fault_kind) noexcept {
        if (cfg.abi == entry_abi::prim_status_out) {
            const uint64_t packed = static_cast<uint64_t>(V16_STATUS_EXC) |
                (static_cast<uint64_t>(cp_id) << 32u) |
                (static_cast<uint64_t>(fault_kind) << 48u);
            p.st_i64(out_ptr_vreg, 0, p.imm_i64(static_cast<int64_t>(packed)));
            p.emit(MachInst{.op = MachOp::RetI64,
                            .lhs = p.imm_i64(static_cast<int64_t>(V16_STATUS_EXC))});
            return;
        }
        const uint16_t sv = p.imm_i64(env.deopt_sentinel_i64);
        if (p.ret_kind == RetKind::F64) {
            const uint16_t fv = emit_un(MachOp::CvtI64ToF64, true, sv, 0, 0);
            p.emit(MachInst{.op = MachOp::RetF64, .lhs = fv});
        } else {
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = sv});
        }
    }

    [[nodiscard]] uint16_t resolve_live_deopt_vreg(const deopt_site& site,
                                                   uint32_t ssa_id) const noexcept {
        if (ssa_id >= vregs.size()) return kInvalidVReg;
        const uint16_t vr = vregs[ssa_id];
        if (vr != kInvalidVReg) {
            const uint32_t dbb = def_bb[ssa_id];
            if ((dbb == site.bb_id && def_step[ssa_id] <= site.step) ||
                (dbb != site.bb_id && dbb != UINT32_MAX && dominates(dbb, site.bb_id))) {
                return vr;
            }
        }
        const prim_node& sn = g.nodes[ssa_id];
        if (static_cast<prim_op>(sn.op) == prim_op::constant &&
            static_cast<const_kind>(sn.subop) == const_kind::block_param) {
            const auto& cur_blk = g.blocks[site.bb_id];
            if (!cur_blk.insts.empty()) {
                const auto& term = g.nodes[cur_blk.insts.data[cur_blk.insts.size - 1u]];
                if (static_cast<prim_op>(term.op) == prim_op::region_jump &&
                    term.aux_id == sn.aux_id && sn.extra_u16 < cur_blk.edge_args[0].size) {
                    const uint32_t arg_id = cur_blk.edge_args[0].data[sn.extra_u16];
                    if (arg_id < vregs.size() && vregs[arg_id] != kInvalidVReg) {
                        const uint32_t abb = def_bb[arg_id];
                        if ((abb == site.bb_id && def_step[arg_id] <= site.step) ||
                            (abb != site.bb_id && abb != UINT32_MAX &&
                             dominates(abb, site.bb_id))) {
                            return vregs[arg_id];
                        }
                    }
                }
            }
        }
        return kInvalidVReg;
    }

    void emit_cold_sections() noexcept {
        if (detached_lbl != 0xFFFFu) {
            p.mark_cold(detached_lbl);
            if (cfg.abi == entry_abi::prim_status_out) {
                const uint16_t st = p.imm_i64(static_cast<int64_t>(V16_STATUS_DETACHED));
                p.st_i64(out_ptr_vreg, 0, st);
                p.emit(MachInst{.op = MachOp::RetI64, .lhs = st});
            } else {
                emit_deopt_return_tail(0xFFFFu, V16_FAULT_NONE);
            }
        }
        if (oom_abort_lbl != 0xFFFFu) {
            p.mark_cold(oom_abort_lbl);
            emit_deopt_return_tail(0xFFFFu, V16_FAULT_CALLEE_EXC);
        }
        for (const auto& ds : decref_sites) {
            p.mark_cold(ds.cold_lbl);
            const uint16_t args[1] = {ds.obj_vreg};
            (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.rc.decref_cabi),
                                  args, false, true, false, 0u, 0u);
            p.jmp(ds.done_lbl);
        }
        for (const auto& site : deopt_sites) {
            p.mark_cold(site.lbl);
            if (env.on_deopt_spill != nullptr) {
                uint32_t spill_len = 0u;
                uint16_t base_ptr = kInvalidVReg;
                if (site.cp_id < g.cutpoints.size()) {
                    const cutpoint_desc& cp = g.cutpoints[site.cp_id];
                    if (cp.slot_count > 0u) {
                        auto bindings = arena.alloc_array<slot_binding>(cp.slot_count);
                        if (!bindings.empty() &&
                            decode_slot_map(
                                {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                                cp.slot_map_offset, cp.slot_count, bindings)) {
                            for (const auto& b : bindings) {
                                spill_len = std::max<uint32_t>(
                                    spill_len, static_cast<uint32_t>(b.slot_idx) + 1u);
                            }
                            if (spill_len > 0u && deopt_slots_frame.valid()) {
                                base_ptr = p.slot_addr(deopt_slots_frame);
                                const uint16_t z = p.imm_i64(0);
                                for (const auto& b : bindings) {
                                    const auto off = static_cast<int32_t>(
                                        static_cast<uint32_t>(b.slot_idx) * sizeof(val_slot));
                                    const uint16_t vr = resolve_live_deopt_vreg(site, b.ssa_val_id);
                                    if (vr != kInvalidVReg) {
                                        emit_store_val_slot(base_ptr, off, vr, b.rep);
                                    } else {
                                        p.st_i64(base_ptr, off, z);
                                    }
                                }
                            }
                        }
                    }
                }
                if (base_ptr == kInvalidVReg) base_ptr = p.imm_i64(0);
                const uint16_t cargs[5] = {
                    p.imm_i64(static_cast<int64_t>(site.cp_id)),
                    p.imm_i64(static_cast<int64_t>(site.fault_kind)),
                    base_ptr,
                    p.imm_i64(static_cast<int64_t>(spill_len)),
                    p.imm_i64(static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx))),
                };
                (void)emit_c_call_i64(reinterpret_cast<uint64_t>(env.on_deopt_spill),
                                      cargs, false, true, false, 0u, 0u);
            }
            emit_deopt_return_tail(site.cp_id, site.fault_kind);
        }
    }
};

} // namespace

lower_result lower_prim_to_mach(const prim_graph& opt_g, const lower_env& env,
                                const lower_config& cfg, MachProgram& out_prog) noexcept {
    lower_result res{};
    if (opt_g.oom() || opt_g.blocks.empty() || opt_g.arena == nullptr || out_prog.oom()) {
        res.verify.err = verify_err::oom_or_corrupt_id;
        res.error = "INVALID_PRIM_GRAPH";
        return res;
    }
    if (cfg.run_verifier) {
        res.verify = verify_graph(opt_g, cfg.resume_g, env.rc.is_free_threaded != 0u);
        if (!res.verify.ok()) {
            res.error = "PRIM_VERIFY_FAILED";
            return res;
        }
    }

    lower_ctx ctx(opt_g, env, cfg, out_prog);
    if (!ctx.compute_cfg_dominators()) {
        res.error = ctx.err ? ctx.err : "CFG_DOM_FAILED";
        return res;
    }

    const size_t ncount = opt_g.nodes.size();
    const size_t bcount = opt_g.blocks.size();
    if (!ctx.vregs.resize(ncount, kInvalidVReg) || !ctx.bb_lbls.resize(bcount, 0xFFFFu) ||
        !ctx.def_bb.resize(ncount, UINT32_MAX) || !ctx.def_step.resize(ncount, 0u)) {
        res.error = "COMPILE_ARENA_OOM";
        return res;
    }

    const auto entry_params = opt_g.blocks[0].params.span();
    const size_t total_abi_params = entry_params.size() +
        (cfg.abi == entry_abi::prim_status_out ? 1u : 0u);
    if (total_abi_params > kMaxCallArgs) {
        res.error = "ENTRY_PARAM_ARITY_EXCEEDED";
        return res;
    }
    out_prog.num_params = static_cast<uint8_t>(total_abi_params);
    for (uint32_t pid : entry_params) {
        if (pid >= ncount || opt_g.nodes[pid].rep == val_rep::exact_acc) {
            res.error = "INVALID_ENTRY_PARAM";
            return res;
        }
        ctx.record_def(pid, 0u, out_prog.new_vreg(is_fp_rep(opt_g.nodes[pid].rep)));
    }
    if (cfg.abi == entry_abi::prim_status_out) ctx.out_ptr_vreg = out_prog.new_vreg(false);

    out_prog.ret_kind = RetKind::I64;
    for (uint32_t b : ctx.rpo) {
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            const prim_node& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::call_direct || op == prim_op::commit_virt ||
                op == prim_op::stream_kernel) {
                if (n.extra_u16 > ctx.max_helper_args) ctx.max_helper_args = n.extra_u16;
            }
            if (op == prim_op::region_jump && n.aux_id == PRIM_RETURN_BB &&
                cfg.abi == entry_abi::c_scalar) {
                const auto rets = opt_g.edge_args(b, 0u);
                if (rets.size() == 1u && is_fp_rep(opt_g.nodes[rets[0]].rep)) {
                    out_prog.ret_kind = RetKind::F64;
                }
            }
        }
    }
    if (ctx.max_helper_args > 0u) {
        ctx.helper_args_slot = out_prog.alloc_slot(ctx.max_helper_args * 8u, 8u);
    }
    if (env.on_deopt_spill != nullptr) {
        for (size_t c = 0; c < opt_g.cutpoints.size(); c += 1u) {
            const auto& cp = opt_g.cutpoints[c];
            if (cp.slot_count == 0u) continue;
            auto tmp = ctx.arena.alloc_array<slot_binding>(cp.slot_count);
            if (!tmp.empty() &&
                decode_slot_map({opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                                cp.slot_map_offset, cp.slot_count, tmp)) {
                for (const auto& sb : tmp) {
                    ctx.max_deopt_slots = std::max<uint32_t>(
                        ctx.max_deopt_slots, static_cast<uint32_t>(sb.slot_idx) + 1u);
                }
            }
        }
        if (ctx.max_deopt_slots > 0u) {
            ctx.deopt_slots_frame = out_prog.alloc_slot(
                ctx.max_deopt_slots * static_cast<uint32_t>(sizeof(val_slot)), 8u);
        }
    }

    for (uint32_t b : ctx.rpo) {
        ctx.bb_lbls[b] = out_prog.new_label();
        if (b == 0u) continue;
        for (uint32_t pid : opt_g.blocks[b].params.span()) {
            if (opt_g.nodes[pid].rep == val_rep::exact_acc) {
                res.error = "UNSUPPORTED_EXACT_ACC_IN_MACH";
                return res;
            }
            ctx.vregs[pid] = out_prog.new_vreg(is_fp_rep(opt_g.nodes[pid].rep));
        }
    }

    for (uint32_t b : ctx.rpo) {
        out_prog.mark(ctx.bb_lbls[b]);
        if (b == 0u && env.detached_flag_addr != nullptr) {
            ctx.detached_lbl = out_prog.new_label();
            const uint16_t ci = out_prog.add_const_u64(
                reinterpret_cast<uint64_t>(env.detached_flag_addr), "detached_flag");
            const uint16_t fv = ctx.emit_typed_load(
                out_prog.ld_cp(ci), 0, val_rep::u8, 1u, 0u, 0u);
            ctx.br_nz(fv, ctx.detached_lbl);
        }
        if (b != 0u) {
            for (uint32_t pid : opt_g.blocks[b].params.span()) {
                ctx.cur_step += 1u;
                ctx.def_bb[pid] = b;
                ctx.def_step[pid] = ctx.cur_step;
            }
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (!ctx.lower_node(b, id)) {
                res.error = ctx.err ? ctx.err : "PRIM_LOWER_NODE_FAILED";
                return res;
            }
        }
    }

    for (const auto& em : ctx.edge_moves) {
        out_prog.mark(em.edge_lbl, em.line);
        ctx.emit_parallel_edge_copies(em.pred_bb, em.target_bb, em.arm, em.line, em.sid);
        out_prog.jmp(em.dst_lbl, em.line, em.sid);
    }
    ctx.emit_cold_sections();
    if (out_prog.oom()) res.error = "COMPILE_ARENA_OOM";
    return res;
}

substrate::compiled_unit* compile_prim_unit(const prim_graph& opt_g, const lower_env& env,
                                            const lower_config& cfg, TargetArch arch,
                                            lower_result* out_res, compile_metrics* out_metrics,
                                            InspectArtifact* out_inspect) noexcept {
    const uint64_t t0 = substrate::clock_monotonic_ns();
    lower_result local_res{};
    if (opt_g.arena == nullptr || opt_g.oom()) {
        local_res.verify.err = verify_err::oom_or_corrupt_id;
        local_res.error = "INVALID_PRIM_GRAPH";
        if (out_res != nullptr) *out_res = local_res;
        return nullptr;
    }

    MachProgram prog(*opt_g.arena);
    local_res = lower_prim_to_mach(opt_g, env, cfg, prog);
    if (!local_res.ok()) {
        if (out_res != nullptr) *out_res = local_res;
        return nullptr;
    }

    CompileOptions copts{};
    copts.simd_mode = substrate::default_simd_mode(arch);
    copts.allow_pmost_abi = cfg.allow_pmost_abi && substrate::host_supports_pmost();

    InspectArtifact local_inspect{};
    InspectArtifact* insp = (out_inspect != nullptr) ? out_inspect : &local_inspect;
    insp->reg_alloc.clear();
    insp->disasm.clear();

    const CompiledArtifact art = substrate::compile_mach_program(prog, arch, copts, insp);
    if (!art.ok()) {
        local_res.error = art.error ? art.error : "MACH_COMPILE_FAILED";
        if (out_res != nullptr) *out_res = local_res;
        return nullptr;
    }
    if (out_res != nullptr) *out_res = local_res;

    const auto csz = static_cast<uint32_t>(art.code_size());
    substrate::arena_vec<pc_loc> pc_locs(*opt_g.arena);
    uint32_t first_body_off = csz;
    size_t last_body_idx = SIZE_MAX;
    uint32_t prev_off = UINT32_MAX;
    uint32_t prev_prim = UINT32_MAX;

    for (size_t i = 0; i < insp->disasm.size(); i += 1u) {
        const auto& rec = insp->disasm[i];
        if (rec.ssa_id == 0u || rec.code_offset >= csz) continue;
        const uint32_t prim_idx = rec.ssa_id - 1u;
        if (prim_idx >= opt_g.locs.size()) continue;
        if (first_body_off == csz) first_body_off = rec.code_offset;
        last_body_idx = i;
        if ((prev_off == UINT32_MAX || rec.code_offset > prev_off) && prim_idx != prev_prim) {
            (void)pc_locs.push_back(pc_loc{rec.code_offset, prim_idx});
            prev_off = rec.code_offset;
            prev_prim = prim_idx;
        }
    }

    uint16_t prologue_bytes = 0u;
    uint32_t epilogue_offset = csz;
    uint16_t epilogue_bytes = 0u;
    if (last_body_idx != SIZE_MAX) {
        prologue_bytes = static_cast<uint16_t>(std::min<uint32_t>(first_body_off, UINT16_MAX));
        if (last_body_idx + 1u < insp->disasm.size()) {
            const uint32_t next_off = insp->disasm[last_body_idx + 1u].code_offset;
            if (next_off >= prologue_bytes && next_off <= csz) epilogue_offset = next_off;
        }
        if (art.hot_code_bytes > epilogue_offset && epilogue_offset <= csz) {
            const uint32_t hot_tail = std::min<uint32_t>(art.hot_code_bytes, csz) - epilogue_offset;
            epilogue_bytes = static_cast<uint16_t>(std::min<uint32_t>(hot_tail, UINT16_MAX));
        }
    }

    uint32_t spilled_cnt = 0u;
    for (const auto& vi : insp->reg_alloc) {
        if (vi.spilled) spilled_cnt += 1u;
    }

    compile_metrics m{};
    if (out_metrics != nullptr) m = *out_metrics;
    const uint64_t dt = substrate::clock_monotonic_ns() - t0;
    m.compile_ns = static_cast<uint32_t>(std::min<uint64_t>(dt, UINT32_MAX));
    if (m.prim_nodes_final == 0u) {
        size_t inst_sum = 0u;
        for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
            inst_sum += opt_g.blocks[b].insts.size;
        }
        m.prim_nodes_final = static_cast<uint16_t>(std::min<size_t>(inst_sum, UINT16_MAX));
    }
    const uint32_t hot_b = std::min<uint32_t>(art.hot_code_bytes, csz);
    m.hot_code_bytes = static_cast<uint16_t>(std::min<uint32_t>(hot_b, UINT16_MAX));
    m.cold_code_bytes = static_cast<uint16_t>(std::min<uint32_t>(csz - hot_b, UINT16_MAX));
    m.frame_bytes = static_cast<uint16_t>(
        std::min<uint32_t>(prog.scratch_bytes() + spilled_cnt * 8u, UINT16_MAX));
    m.pc_loc_count = static_cast<uint16_t>(std::min<size_t>(pc_locs.size(), UINT16_MAX));
    m.spilled_vregs = static_cast<uint8_t>(std::min<uint32_t>(spilled_cnt, UINT8_MAX));
    m.cutpoint_count = static_cast<uint8_t>(std::min<size_t>(opt_g.cutpoints.size(), UINT8_MAX));
    if (out_metrics != nullptr) *out_metrics = m;
    if (arch != substrate::host_arch()) return nullptr;

    substrate::code_entry_spec spec{};
    spec.artifact = &art;
    spec.symbol_name = cfg.qualname;
    spec.inspect = insp;
    spec.filename = cfg.filename;
    spec.pc_locs = pc_locs.span();
    spec.prim_locs = opt_g.locs.span();
    spec.epilogue_offset = epilogue_offset;
    spec.prologue_bytes = prologue_bytes;
    spec.epilogue_bytes = epilogue_bytes;

    substrate::compiled_unit* unit = substrate::acquire_compiled_unit(
        std::span<const substrate::code_entry_spec>(&spec, 1u));
    if (unit != nullptr) unit->metrics = m;
    return unit;
}

} // namespace v16::prim
