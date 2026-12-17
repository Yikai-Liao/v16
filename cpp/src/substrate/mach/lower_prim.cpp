// SPDX-License-Identifier: MIT
#include "substrate/prim/lower.hpp"

#include "substrate/prim/edge_ownership.hpp"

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

using namespace substrate;

uint64_t V16_PRESERVE_MOST shr_u64_leaf(uint64_t a, uint64_t b) noexcept {
    return (b < 64u) ? (a >> b) : 0ULL;
}
int64_t V16_PRESERVE_MOST floor_div_i64_leaf(int64_t a, int64_t b) noexcept {
    return (b != 0) ? floordiv_i64_nonzero(a, b) : 0;
}
int64_t V16_PRESERVE_MOST floor_mod_i64_leaf(int64_t a, int64_t b) noexcept {
    return (b != 0) ? mod_i64_nonzero(a, b) : 0;
}
uint64_t V16_PRESERVE_MOST div_u64_leaf(uint64_t a, uint64_t b) noexcept { return b ? a / b : 0; }
uint64_t V16_PRESERVE_MOST mod_u64_leaf(uint64_t a, uint64_t b) noexcept { return b ? a % b : 0; }
double floor_div_f64_leaf(double vx, double wx) noexcept { return floordiv_f64_nonzero(vx, wx); }
double floor_mod_f64_leaf(double vx, double wx) noexcept { return mod_f64_nonzero(vx, wx); }
double cvt_u64_to_f64_leaf(uint64_t x) noexcept { return static_cast<double>(x); }

[[nodiscard]] constexpr bool is_unsigned_int_rep(val_rep r) noexcept {
    return r == val_rep::bool_ || r == val_rep::u8 || r == val_rep::u16 || r == val_rep::u32
           || r == val_rep::u64;
}
[[nodiscard]] constexpr bool is_int_or_bool_rep(val_rep r) noexcept {
    return is_signed_int_rep(r) || is_unsigned_int_rep(r);
}
[[nodiscard]] constexpr uint8_t rep_byte_width(val_rep r) noexcept {
    if (r == val_rep::bool_ || r == val_rep::i8 || r == val_rep::u8) return 1u;
    if (r == val_rep::i16 || r == val_rep::u16) return 2u;
    return (r == val_rep::i32 || r == val_rep::u32 || r == val_rep::f32) ? 4u : 8u;
}
[[nodiscard]] constexpr uint32_t rep_bit_width(val_rep r) noexcept {
    return (r == val_rep::bool_) ? 1u : static_cast<uint32_t>(rep_byte_width(r)) * 8u;
}
[[nodiscard]] constexpr int64_t signed_rep_min(val_rep r) noexcept {
    return (r == val_rep::i8)  ? INT8_MIN :
           (r == val_rep::i16) ? INT16_MIN :
           (r == val_rep::i32) ? INT32_MIN :
                                 INT64_MIN;
}
[[nodiscard]] constexpr uint16_t encode_sid(uint32_t id) noexcept {
    return (id < 0xFFFEu) ? static_cast<uint16_t>(id + 1u) : 0xFFFFu;
}
[[nodiscard]] constexpr uint32_t encode_line(prim_loc loc) noexcept {
    return (loc.py_lineno >= 0) ? static_cast<uint32_t>(loc.py_lineno) : 0u;
}

struct deopt_site {
    uint16_t lbl = 0, fault_kind = 0;
    uint32_t bb_id = 0, step = 0;
    uint16_t cp_id = 0;
};
struct cold_decref_site {
    uint16_t cold_lbl = 0, done_lbl = 0, obj_vreg = kInvalidVReg;
};
struct cold_call_site {
    uint16_t cold_lbl  = 0;
    uint16_t ok_lbl    = 0;
    uint16_t boxed_lbl = 0;
    uint16_t exc_lbl   = 0;
    uint16_t st_vreg   = kInvalidVReg;
    uint16_t out_ptr   = kInvalidVReg;
    uint32_t call_id   = 0;
    uint32_t arg_off   = 0;
    uint16_t arg_cnt   = 0;
    bool     relay_fn  = false;
};
struct hot_edge_move {
    uint16_t edge_lbl = 0, dst_lbl = 0;
    uint32_t pred_bb = 0, target_bb = 0;
    uint8_t  arm  = 0;
    uint16_t sid  = 0;
    uint32_t line = 0;
};

struct lower_ctx {
    const prim_graph&                      g;
    const lower_env&                       env;
    const lower_config&                    cfg;
    MachProgram&                           p;
    substrate::compile_arena&              arena;
    substrate::arena_vec<uint16_t>         vregs, bb_lbls;
    cfg_dom_tree                           dom;
    substrate::arena_vec<uint32_t>         def_bb, def_step;
    substrate::arena_vec<deopt_site>       deopt_sites;
    substrate::arena_vec<cold_decref_site> decref_sites;
    substrate::arena_vec<cold_call_site>   call_sites;
    substrate::arena_vec<hot_edge_move>    edge_moves;
    uint16_t  out_ptr_vreg = kInvalidVReg, detached_lbl = 0xFFFFu, oom_abort_lbl = 0xFFFFu;
    uint32_t  cur_step = 0, max_helper_args = 0, cur_line = 0;
    uint16_t  cur_sid   = 0;
    uint32_t  cur_bb_id = 0;
    FrameSlot scratch_8b{}, err_i32_slot{}, helper_args_slot{}, call_out_slot{}, host_res_slot{};
    FrameSlot out_ptr_home_slot{};
    host_res_layout res_layout{};
    bool            use_pmost = false;
    const char*     err       = nullptr;

    lower_ctx(
        const prim_graph& graph, const lower_env& e, const lower_config& c, MachProgram& prog
    ) noexcept :
        g(graph), env(e), cfg(c), p(prog), arena(prog.arena()), vregs(arena), bb_lbls(arena),
        dom(arena), def_bb(arena), def_step(arena), deopt_sites(arena), decref_sites(arena),
        call_sites(arena), edge_moves(arena),
        use_pmost(c.allow_pmost_abi && substrate::host_supports_pmost()) {}

    [[nodiscard]] bool fail(const char* msg) noexcept { return err ? false : (err = msg, false); }

    uint16_t imm_i(int64_t value) noexcept { return p.imm_i64(value, cur_line, cur_sid); }
    uint16_t imm_f(double value) noexcept { return p.imm_f64(value, cur_line, cur_sid); }
    uint16_t ld_i(uint16_t base, int32_t offset) noexcept {
        return p.ld_i64(base, offset, cur_line, cur_sid);
    }
    void st_i(uint16_t base, int32_t offset, uint16_t value) noexcept {
        p.st_i64(base, offset, value, cur_line, cur_sid);
    }
    uint16_t bin_i(MachOp op, uint16_t lhs, uint16_t rhs) noexcept {
        return p.bin_i64(op, lhs, rhs, cur_line, cur_sid);
    }
    uint16_t bin_f(MachOp op, uint16_t lhs, uint16_t rhs) noexcept {
        return p.bin_f64(op, lhs, rhs, cur_line, cur_sid);
    }
    void br(CondCode cc, uint16_t lhs, uint16_t rhs, uint16_t label) noexcept {
        p.br_cmp(cc, lhs, rhs, label, cur_line, cur_sid);
    }
    void br_imm(CondCode cc, uint16_t lhs, int32_t imm, uint16_t label) noexcept {
        p.br_cmp_imm(cc, lhs, imm, label, cur_line, cur_sid);
    }
    uint16_t call_c_i64(
        uint64_t fn, std::initializer_list<uint16_t> args, bool pmost = false, bool cold = false
    ) noexcept {
        return emit_c_call_i64(fn, args, pmost, cold, true, cur_line, cur_sid);
    }
    uint16_t call_c_f64(uint64_t fn, std::initializer_list<uint16_t> args) noexcept {
        return emit_c_call_f64(fn, args, false, cur_line, cur_sid);
    }
    void br_z(uint16_t value, uint16_t label) noexcept { br_z(value, label, cur_line, cur_sid); }
    void br_nz(uint16_t value, uint16_t label) noexcept { br_nz(value, label, cur_line, cur_sid); }

    void br_z(uint16_t v, uint16_t lbl, uint32_t ln, uint16_t sid) noexcept {
        p.emit(
            {.op = MachOp::BranchZero, .lhs = v, .target_label = lbl, .ssa_id = sid, .py_line = ln}
        );
    }
    void br_nz(uint16_t v, uint16_t lbl, uint32_t ln, uint16_t sid) noexcept {
        p.emit(
            {.op           = MachOp::BranchNonZero,
             .lhs          = v,
             .target_label = lbl,
             .ssa_id       = sid,
             .py_line      = ln}
        );
    }
    void mov_v(bool flt, uint16_t dst, uint16_t src, uint32_t ln = 0, uint16_t sid = 0) noexcept {
        p.emit(
            {.op      = flt ? MachOp::MovF64 : MachOp::MovReg,
             .dst     = dst,
             .lhs     = src,
             .ssa_id  = sid,
             .py_line = ln}
        );
    }
    [[nodiscard]] uint16_t emit_un(
        MachOp op, bool flt, uint16_t lhs, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t dst = p.new_vreg(flt);
        p.emit({.op = op, .dst = dst, .lhs = lhs, .ssa_id = sid, .py_line = ln});
        return dst;
    }
    [[nodiscard]] uint16_t emit_cmp(
        bool flt, CondCode cc, uint16_t a, uint16_t b, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t dst = p.new_vreg(false);
        p.emit(
            {.op      = flt ? MachOp::CmpF64 : MachOp::CmpI64,
             .cond    = cc,
             .dst     = dst,
             .lhs     = a,
             .rhs     = b,
             .ssa_id  = sid,
             .py_line = ln}
        );
        return dst;
    }
    [[nodiscard]] uint16_t emit_sel(
        bool flt, uint16_t tv, uint16_t fv, uint16_t cv, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t dst = p.new_vreg(flt);
        p.emit(
            {.op      = flt ? MachOp::SelectF64 : MachOp::SelectI64,
             .dst     = dst,
             .lhs     = tv,
             .rhs     = fv,
             .fn_vreg = cv,
             .ssa_id  = sid,
             .py_line = ln}
        );
        return dst;
    }

    [[nodiscard]] uint16_t canon_int(uint16_t v, val_rep r, uint32_t ln, uint16_t sid) noexcept {
        switch (r) {
        case val_rep::bool_: return p.and_imm(v, 1, ln, sid);
        case val_rep::u8: return p.and_imm(v, 0xFF, ln, sid);
        case val_rep::u16: return p.and_imm(v, 0xFFFF, ln, sid);
        case val_rep::u32:
            return p.sh_imm(ShiftKind::ShrU, p.sh_imm(ShiftKind::Shl, v, 32, ln, sid), 32, ln, sid);
        case val_rep::i8:
        case val_rep::i16:
        case val_rep::i32: {
            const auto sh = static_cast<int32_t>(64u - rep_bit_width(r));
            return p.sh_imm(ShiftKind::Sar, p.sh_imm(ShiftKind::Shl, v, sh, ln, sid), sh, ln, sid);
        }
        default: return v;
        }
    }

    [[nodiscard]] FrameSlot ensure_slot(FrameSlot& s) noexcept {
        if (!s.valid()) s = p.alloc_slot(8u, 8u);
        return s;
    }
    /// Allocate or return the shared stack slot for 4-status prim_call_out tuple returns.
    [[nodiscard]] FrameSlot ensure_call_out_slot() noexcept {
        if (!call_out_slot.valid()) {
            call_out_slot = p.alloc_slot(static_cast<uint32_t>(sizeof(prim_call_out)), 8u);
        }
        return call_out_slot;
    }
    /// Emit pre-store release fence on ARM64 (zero-byte TSO on x86_64) when required.
    void emit_store_pre_barrier(const prim_node& n, uint32_t ln, uint16_t sid) noexcept {
        const mem_order mo = node_mem_order(n);
        if (mo == mem_order::release || mo == mem_order::volatile_locked) {
            p.emit(
                {.op      = MachOp::MemBarrier,
                 .aux     = static_cast<uint8_t>(mem_order::release),
                 .ssa_id  = sid,
                 .py_line = ln}
            );
        }
    }
    /// Emit post-load acquire/seq_cst fence or post-store seq_cst fence when required.
    void emit_post_mem_barrier(
        const prim_node& n, bool is_load, uint32_t ln, uint16_t sid
    ) noexcept {
        const mem_order mo = node_mem_order(n);
        if (mo == mem_order::volatile_locked || (is_load && mo == mem_order::acquire)) {
            p.emit(
                {.op      = MachOp::MemBarrier,
                 .aux     = static_cast<uint8_t>(mo),
                 .ssa_id  = sid,
                 .py_line = ln}
            );
        }
    }
    [[nodiscard]] uint16_t ensure_oom_abort_lbl() noexcept {
        if (oom_abort_lbl == 0xFFFFu) oom_abort_lbl = p.new_label();
        return oom_abort_lbl;
    }
    [[nodiscard]] uint16_t request_deopt(
        uint32_t bb_id, uint16_t cp_id, uint16_t fault = V16_FAULT_NONE
    ) noexcept {
        const uint16_t lbl = p.new_label();
        (void)deopt_sites.push_back(deopt_site{lbl, fault, bb_id, cur_step, cp_id});
        return lbl;
    }

    void record_def(uint32_t node_id, uint32_t bb_id, uint16_t vr) noexcept {
        vregs[node_id]    = vr;
        def_bb[node_id]   = bb_id;
        def_step[node_id] = ++cur_step;
    }

    [[nodiscard]] bool dominates(uint32_t a, uint32_t b) const noexcept {
        return dom.dominates(a, b);
    }

    [[nodiscard]] bool compute_cfg_dominators() noexcept { return dom.build(g, &err); }

    void emit_store_val_slot(uint16_t base_ptr, int32_t off, uint16_t vr, val_rep rep) noexcept {
        if (rep == val_rep::f32) p.st_i64(base_ptr, off, p.imm_i64(0));
        (void)emit_typed_store(base_ptr, off, vr, rep, 8u, 0u, 0u);
    }

    [[nodiscard]] uint16_t emit_const_call(
        MachOp                    op,
        uint64_t                  fn_addr,
        const char*               sym,
        std::span<const uint16_t> args,
        bool                      has_dst,
        bool                      pmost,
        bool                      cold,
        uint32_t                  ln,
        uint16_t                  sid
    ) noexcept {
        const uint16_t dst = has_dst ? p.new_vreg(op == MachOp::CallConstPtrF64) : kInvalidVReg;
        p.emit(
            {.op            = op,
             .is_cold_call  = uint8_t{cold},
             .is_pmost_call = uint8_t{pmost},
             .num_call_args = static_cast<uint8_t>(args.size()),
             .dst           = dst,
             .const_idx     = p.add_const_u64(fn_addr, sym),
             .call_arg_off  = args.empty() ? uint16_t{0u} : p.push_call_args(args),
             .ssa_id        = sid,
             .py_line       = ln}
        );
        return dst;
    }

    uint16_t emit_c_call_i64(
        uint64_t                        fn_addr,
        std::initializer_list<uint16_t> args,
        bool                            pmost,
        bool                            cold,
        bool                            has_dst,
        uint32_t                        ln  = 0u,
        uint16_t                        sid = 0u
    ) noexcept {
        return emit_const_call(
            MachOp::CallConstPtrI64,
            fn_addr,
            "fn_i64",
            {args.begin(), args.size()},
            has_dst,
            pmost,
            cold,
            ln,
            sid
        );
    }

    [[nodiscard]] uint16_t emit_c_call_f64(
        uint64_t fn_addr, std::initializer_list<uint16_t> args, bool cold, uint32_t ln, uint16_t sid
    ) noexcept {
        return emit_const_call(
            MachOp::CallConstPtrF64,
            fn_addr,
            "fn_f64",
            {args.begin(), args.size()},
            true,
            false,
            cold,
            ln,
            sid
        );
    }

    [[nodiscard]] uint16_t emit_cond_neg_i64(
        uint16_t v, uint16_t cond, uint32_t ln, uint16_t sid
    ) noexcept {
        return emit_sel(false, emit_un(MachOp::NegI64, false, v, ln, sid), v, cond, ln, sid);
    }

    [[nodiscard]] const field_desc* lookup_field(uint16_t idx) noexcept {
        return (idx < env.fields.size()) ? &env.fields[idx] :
                                           (void(fail("FIELD_DESC_OOB")), nullptr);
    }

    [[nodiscard]] uint16_t emit_typed_load(
        uint16_t addr, int32_t off, val_rep rep, uint8_t byte_width, uint32_t ln, uint16_t sid
    ) noexcept {
        if (rep == val_rep::f64) return p.ld_f64(addr, off, ln, sid);
        if (rep == val_rep::f32) {
            const uint16_t dst = p.new_vreg(true);
            p.emit(
                {.op      = MachOp::LoadF32AsF64,
                 .dst     = dst,
                 .lhs     = addr,
                 .ssa_id  = sid,
                 .imm32   = off,
                 .py_line = ln}
            );
            return dst;
        }
        const uint8_t width = byte_width ? byte_width : rep_byte_width(rep);
        MachOp        op    = MachOp::LoadI64;
        switch (width) {
        case 1: op = is_signed_int_rep(rep) ? MachOp::LoadS8 : MachOp::LoadU8; break;
        case 2: op = is_signed_int_rep(rep) ? MachOp::LoadS16 : MachOp::LoadU16; break;
        case 4: op = is_signed_int_rep(rep) ? MachOp::LoadS32 : MachOp::LoadU32; break;
        case 8: break;
        default: return void(fail("INVALID_FIELD_BYTE_WIDTH")), kInvalidVReg;
        }
        const uint16_t dst = p.new_vreg(false);
        p.emit({.op = op, .dst = dst, .lhs = addr, .ssa_id = sid, .imm32 = off, .py_line = ln});
        return rep == val_rep::bool_ ? p.and_imm(dst, 1, ln, sid) : dst;
    }

    [[nodiscard]] bool emit_typed_store(
        uint16_t addr,
        int32_t  off,
        uint16_t val_vr,
        val_rep  rep,
        uint8_t  byte_width,
        uint32_t ln,
        uint16_t sid
    ) noexcept {
        if (rep == val_rep::f64) return p.st_f64(addr, off, val_vr, ln, sid), true;
        if (rep == val_rep::f32) {
            p.emit(
                {.op      = MachOp::StoreF64AsF32,
                 .lhs     = addr,
                 .rhs     = val_vr,
                 .ssa_id  = sid,
                 .imm32   = off,
                 .py_line = ln}
            );
            return true;
        }
        const uint8_t width = byte_width ? byte_width : rep_byte_width(rep);
        MachOp        op    = MachOp::StoreI64;
        switch (width) {
        case 1: op = MachOp::StoreU8; break;
        case 2: op = MachOp::StoreI16; break;
        case 4: op = MachOp::StoreI32; break;
        case 8: break;
        default: return fail("INVALID_FIELD_BYTE_WIDTH");
        }
        p.emit({.op = op, .lhs = addr, .rhs = val_vr, .ssa_id = sid, .imm32 = off, .py_line = ln});
        return true;
    }

    [[nodiscard]] uint16_t roundtrip_scratch_cast(
        uint16_t sv, val_rep st_rep, val_rep ld_rep, uint8_t bw, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t sp = p.slot_addr(ensure_slot(scratch_8b), 0u, ln, sid);
        (void)emit_typed_store(sp, 0, sv, st_rep, bw, ln, sid);
        return emit_typed_load(sp, 0, ld_rep, bw, ln, sid);
    }

    [[nodiscard]] uint16_t emit_status_helper_call(
        uint32_t id, std::span<const uint32_t> args, uint16_t cp_id, val_rep ret_rep
    ) noexcept {
        const uint16_t args_ptr = spill_arg_ids(args, cur_line, cur_sid);
        const uint16_t out_ptr  = p.slot_addr(ensure_call_out_slot(), 0u, cur_line, cur_sid);
        const uint16_t status   = call_c_i64(
            reinterpret_cast<uint64_t>(env.direct_call_fn),
            {imm_i(static_cast<int64_t>(id)),
             args_ptr,
             imm_i(static_cast<int64_t>(args.size())),
             out_ptr,
             imm_i(static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx)))}
        );
        const uint16_t cold = cp_id == 0xFFFFu ?
                                  ensure_oom_abort_lbl() :
                                  request_deopt(cur_bb_id, cp_id, V16_FAULT_CALLEE_EXC);
        br_imm(CondCode::Ne, status, V16_STATUS_OK, cold);
        if (ret_rep == val_rep::void_) return kInvalidVReg;
        const uint16_t raw = ld_i(out_ptr, static_cast<int32_t>(offsetof(prim_call_out, rets)));
        if (!is_fp_rep(ret_rep)) return canon_int(raw, ret_rep, cur_line, cur_sid);
        const uint16_t scratch = p.slot_addr(ensure_slot(scratch_8b), 0u, cur_line, cur_sid);
        st_i(scratch, 0, raw);
        return p.ld_f64(scratch, 0, cur_line, cur_sid);
    }

    [[nodiscard]] uint16_t alloc_zeroed_err_ptr(uint32_t ln, uint16_t sid) noexcept {
        const uint16_t ptr = p.slot_addr(ensure_slot(err_i32_slot), 0u, ln, sid);
        (void)emit_typed_store(ptr, 0, p.imm_i64(0, ln, sid), val_rep::i32, 4u, ln, sid);
        return ptr;
    }

    [[nodiscard]] uint16_t emit_checked_narrow(
        uint16_t sv,
        bool     check_non_neg,
        val_rep  dst_rep,
        uint16_t cold_lbl,
        uint32_t ln,
        uint16_t sid
    ) noexcept {
        if (check_non_neg) p.br_cmp_imm(CondCode::Lt, sv, 0, cold_lbl, ln, sid);
        const uint16_t narrow = canon_int(sv, dst_rep, ln, sid);
        p.br_cmp(CondCode::Ne, sv, narrow, cold_lbl, ln, sid);
        return narrow;
    }

    void record_raw_i64_ret(
        uint32_t id, uint32_t bb_id, val_rep rep, uint16_t raw_ret, uint32_t ln, uint16_t sid
    ) noexcept {
        if (rep == val_rep::void_) return;
        if (is_fp_rep(rep)) {
            const uint16_t sp = p.slot_addr(ensure_slot(scratch_8b), 0u, ln, sid);
            p.st_i64(sp, 0, raw_ret, ln, sid);
            record_def(id, bb_id, p.ld_f64(sp, 0, ln, sid));
        } else {
            record_def(id, bb_id, canon_int(raw_ret, rep, ln, sid));
        }
    }

    [[nodiscard]] bool can_inline_gil_rc() const noexcept {
        return env.rc.is_free_threaded == 0u && env.rc.inline_binding == V16_BIND_INLINE_OFFSET
               && env.rc.refcnt_width == 8u && env.rc.immortal_bit_check != 0u;
    }

    void emit_gil_immortal_skip(
        uint16_t obj_v, uint16_t skip_lbl, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t rc_lo
            = emit_typed_load(obj_v, env.rc.refcnt_offset, val_rep::u32, 4u, ln, sid);
        const uint16_t mask = p.imm_i64(
            static_cast<int64_t>(static_cast<uint64_t>(env.rc.immortal_bit_check)), ln, sid
        );
        br_nz(p.bin_i64(MachOp::AndI64, rc_lo, mask, ln, sid), skip_lbl, ln, sid);
    }

    [[nodiscard]] uint16_t make_cold_decref_lbl(uint16_t done_lbl, uint16_t obj_v) noexcept {
        const uint16_t cold_lbl = p.new_label();
        (void)decref_sites.push_back({cold_lbl, done_lbl, obj_v});
        return cold_lbl;
    }

    void trap_signed_min(
        uint16_t v, val_rep r, uint16_t cold_lbl, uint32_t ln, uint16_t sid
    ) noexcept {
        p.br_cmp(CondCode::Eq, v, p.imm_i64(signed_rep_min(r), ln, sid), cold_lbl, ln, sid);
    }

    struct idx_addr {
        uint16_t addr = kInvalidVReg;
        int32_t  off  = 0;
        uint8_t  ew   = 0;
        bool     ok   = false;
    };
    [[nodiscard]] idx_addr resolve_indexed_field(
        const prim_node& n, uint32_t idx_id, val_rep rep, uint32_t ln, uint16_t sid
    ) noexcept {
        const field_desc* fd = lookup_field(n.aux_id);
        if (fd == nullptr) return {};
        const uint8_t ew = (fd->byte_width != 0u) ? fd->byte_width : rep_byte_width(rep);
        return {
            scale_index_addr(vregs[n.lhs], vregs[idx_id], ew, ln, sid),
            fd->byte_offset,
            ew,
            err == nullptr
        };
    }

    [[nodiscard]] bool emit_rc_op(
        bool is_retain, uint16_t obj_v, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t done_lbl = p.new_label();
        br_z(obj_v, done_lbl, ln, sid);
        if (can_inline_gil_rc() && (is_retain || env.rc.decref_cabi != nullptr)) {
            emit_gil_immortal_skip(obj_v, done_lbl, ln, sid);
            const uint16_t rc64 = p.ld_i64(obj_v, env.rc.refcnt_offset, ln, sid);
            if (!is_retain)
                p.br_cmp_imm(CondCode::Le, rc64, 1, make_cold_decref_lbl(done_lbl, obj_v), ln, sid);
            p.st_i64(
                obj_v, env.rc.refcnt_offset, p.add_imm(rc64, is_retain ? 1 : -1, ln, sid), ln, sid
            );
        } else if (is_retain) {
            const auto fn = (use_pmost && env.rc.incref_pmost != nullptr) ?
                                reinterpret_cast<uint64_t>(env.rc.incref_pmost) :
                                reinterpret_cast<uint64_t>(env.rc.incref_cabi);
            if (fn == 0ULL) return fail("MISSING_RC_INCREF_FN");
            emit_c_call_i64(
                fn, {obj_v}, use_pmost && env.rc.incref_pmost != nullptr, false, false, ln, sid
            );
        } else if (use_pmost && env.rc.decref_pmost != nullptr && env.rc.decref_cabi != nullptr) {
            br_nz(
                emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.rc.decref_pmost),
                    {obj_v},
                    true,
                    false,
                    true,
                    ln,
                    sid
                ),
                make_cold_decref_lbl(done_lbl, obj_v),
                ln,
                sid
            );
        } else if (env.rc.decref_cabi != nullptr) {
            emit_c_call_i64(
                reinterpret_cast<uint64_t>(env.rc.decref_cabi),
                {obj_v},
                false,
                false,
                false,
                ln,
                sid
            );
        } else
            return fail("MISSING_RC_DECREF_FN");
        p.mark(done_lbl, ln);
        return true;
    }

    [[nodiscard]] bool unpack_single_extra(
        const prim_node& n, const char* err_msg, uint32_t& out_id
    ) noexcept {
        out_id = n.rhs;
        if (n.extra_u16 == 0u) return true;
        const auto extra = g.extra_args_of(n);
        if (extra.empty()) return fail(err_msg);
        out_id = extra[0];
        return true;
    }

    [[nodiscard]] bool decode_cp_bindings(
        uint16_t cp_id, uint32_t& max_slot, std::span<slot_binding>& out_bindings
    ) noexcept {
        max_slot     = 0u;
        out_bindings = {};
        if (cp_id >= g.cutpoints.size()) return true;
        const cutpoint_desc& cp = g.cutpoints[cp_id];
        if (cp.slot_count == 0u) return true;
        auto bindings = arena.alloc_array<slot_binding>(cp.slot_count);
        if (bindings.empty()
            || !decode_slot_map(
                {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                cp.slot_map_offset,
                cp.slot_count,
                bindings
            ))
            return fail("INVALID_CUTPOINT_SLOT_MAP");
        for (const auto& b : bindings)
            max_slot = std::max<uint32_t>(max_slot, static_cast<uint32_t>(b.slot_idx) + 1u);
        out_bindings = bindings;
        return true;
    }

    [[nodiscard]] uint16_t scale_index_addr(
        uint16_t base, uint16_t idx, uint8_t elem_bytes, uint32_t ln, uint16_t sid
    ) noexcept {
        if (elem_bytes != 1u && elem_bytes != 2u && elem_bytes != 4u && elem_bytes != 8u)
            return void(fail("INVALID_INDEX_ELEM_WIDTH")), kInvalidVReg;
        const auto     shift = static_cast<int32_t>(std::countr_zero(elem_bytes));
        const uint16_t off_v = (shift > 0) ? p.sh_imm(ShiftKind::Shl, idx, shift, ln, sid) : idx;
        return p.bin_i64(MachOp::AddI64, base, off_v, ln, sid);
    }

    [[nodiscard]] uint16_t spill_arg_ids(
        std::span<const uint32_t> ids, uint32_t ln, uint16_t sid
    ) noexcept {
        if (ids.empty()) return p.imm_i64(0, ln, sid);
        const uint16_t args_ptr = p.slot_addr(helper_args_slot, 0u, ln, sid);
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint32_t aid = ids[i];
            const auto     off = static_cast<int32_t>(i * 8u);
            if (is_fp_rep(g.nodes[aid].rep))
                p.st_f64(args_ptr, off, vregs[aid], ln, sid);
            else
                p.st_i64(args_ptr, off, vregs[aid], ln, sid);
        }
        return args_ptr;
    }

    void emit_parallel_edge_copies(
        uint32_t pred_bb, uint32_t target_bb, uint8_t arm, uint32_t ln, uint16_t sid
    ) noexcept {
        const auto   params = g.blocks[target_bb].params.span();
        const auto   args   = g.edge_args(pred_bb, arm);
        const size_t n      = std::min(params.size(), args.size());
        if (n == 0u) return;

        uint16_t  stack_tmps[32];
        uint16_t* tmps = stack_tmps;
        if (n > 32u) {
            auto buf = arena.alloc_array<uint16_t>(n);
            if (buf.empty()) return;
            tmps = buf.data();
        }
        for (size_t i = 0; i < n; ++i) {
            const uint16_t src = vregs[args[i]], dst = vregs[params[i]];
            if (src == dst || src == kInvalidVReg || dst == kInvalidVReg) {
                tmps[i] = kInvalidVReg;
                continue;
            }
            const bool flt = (p.vreg_bank(dst) == VRegBank::Fpr64);
            tmps[i]        = p.new_vreg(flt);
            mov_v(flt, tmps[i], src, ln, sid);
        }
        for (size_t i = 0; i < n; ++i) {
            if (tmps[i] == kInvalidVReg) continue;
            const uint16_t dst = vregs[params[i]];
            mov_v(p.vreg_bank(dst) == VRegBank::Fpr64, dst, tmps[i], ln, sid);
        }
    }

    [[nodiscard]] uint16_t call_checked_unbox(
        bool flt, uint64_t fn, uint16_t obj_v, uint16_t cold_lbl, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t ok_ptr = alloc_zeroed_err_ptr(ln, sid);
        const uint16_t v = flt ? emit_c_call_f64(fn, {obj_v, ok_ptr}, false, ln, sid) :
                                 emit_c_call_i64(fn, {obj_v, ok_ptr}, false, false, true, ln, sid);
        br_z(emit_typed_load(ok_ptr, 0, val_rep::i32, 4u, ln, sid), cold_lbl, ln, sid);
        return v;
    }

    [[nodiscard]] bool lower_unbox_node(
        uint32_t bb_id, uint32_t node_id, const prim_node& n, uint32_t ln, uint16_t sid
    ) noexcept {
        const uint16_t obj_v    = vregs[n.lhs];
        const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
        br_z(obj_v, cold_lbl, ln, sid);

        if (is_fp_rep(n.rep)) {
            if (env.unbox_f64_fn == nullptr) return fail("MISSING_UNBOX_F64_FN");
            record_def(
                node_id,
                bb_id,
                call_checked_unbox(
                    true, reinterpret_cast<uint64_t>(env.unbox_f64_fn), obj_v, cold_lbl, ln, sid
                )
            );
            return true;
        }
        if (!is_int_or_bool_rep(n.rep)) return fail("UNSUPPORTED_UNBOX_REP");
        if (env.int_layout.enabled == 0u && env.unbox_int_fn == nullptr)
            return fail("MISSING_UNBOX_INT_FN");

        uint16_t       res_v    = p.new_vreg(false);
        const uint16_t done_lbl = p.new_label();
        const uint16_t slow_lbl = (env.unbox_int_fn != nullptr) ? p.new_label() : cold_lbl;

        if (env.int_layout.enabled != 0u) {
            const auto&    il       = env.int_layout;
            const uint16_t zero_lbl = p.new_label(), sign_lbl = p.new_label();
            const uint16_t tag = p.ld_i64(obj_v, il.lv_tag_offset, ln, sid);
            const uint16_t cnt = p.sh_imm(ShiftKind::ShrU, tag, il.non_size_bits, ln, sid);
            br_z(cnt, zero_lbl, ln, sid);
            p.br_cmp_imm(CondCode::Ugt, cnt, 2, slow_lbl, ln, sid);

            const uint16_t mag = p.new_vreg(false);
            const uint16_t d0
                = emit_typed_load(obj_v, il.ob_digit0_offset, val_rep::u32, 4u, ln, sid);
            mov_v(false, mag, d0, ln, sid);
            p.br_cmp_imm(CondCode::Eq, cnt, 1, sign_lbl, ln, sid);

            const auto     d1_off = static_cast<int32_t>(il.ob_digit0_offset) + 4;
            const uint16_t d1     = emit_typed_load(obj_v, d1_off, val_rep::u32, 4u, ln, sid);
            const uint16_t d1_sh  = p.sh_imm(ShiftKind::Shl, d1, il.digit_shift, ln, sid);
            mov_v(false, mag, p.bin_i64(MachOp::OrI64, d0, d1_sh, ln, sid), ln, sid);

            p.mark(sign_lbl, ln);
            const uint16_t sign = p.and_imm(tag, il.sign_mask, ln, sid);
            if (is_unsigned_int_rep(n.rep)) {
                p.br_cmp_imm(CondCode::Eq, sign, 2, cold_lbl, ln, sid);
                mov_v(false, res_v, mag, ln, sid);
            } else {
                const uint16_t is_neg
                    = emit_cmp(false, CondCode::Eq, sign, p.imm_i64(2, ln, sid), ln, sid);
                mov_v(false, res_v, emit_cond_neg_i64(mag, is_neg, ln, sid), ln, sid);
            }
            p.jmp(done_lbl, ln, sid);

            p.mark(zero_lbl, ln);
            mov_v(false, res_v, p.imm_i64(0, ln, sid), ln, sid);
            p.jmp(done_lbl, ln, sid);
        }

        if (env.unbox_int_fn != nullptr) {
            p.mark(slow_lbl, ln);
            const uint16_t hv = call_checked_unbox(
                false, reinterpret_cast<uint64_t>(env.unbox_int_fn), obj_v, cold_lbl, ln, sid
            );
            if (n.rep == val_rep::u64) p.br_cmp_imm(CondCode::Lt, hv, 0, cold_lbl, ln, sid);
            mov_v(false, res_v, hv, ln, sid);
            p.jmp(done_lbl, ln, sid);
        }

        p.mark(done_lbl, ln);
        if (rep_bit_width(n.rep) < 64u)
            res_v
                = emit_checked_narrow(res_v, is_unsigned_int_rep(n.rep), n.rep, cold_lbl, ln, sid);
        record_def(node_id, bb_id, res_v);
        return true;
    }

    [[nodiscard]] bool lower_node(uint32_t bb_id, uint32_t id) noexcept {
        const prim_node& n = g.nodes[id];
        cur_bb_id          = bb_id;
        const auto     op  = static_cast<prim_op>(n.op);
        const uint16_t sid = cur_sid = encode_sid(id);
        const uint32_t ln = cur_line = (id < g.locs.size()) ? encode_line(g.locs[id]) : 0u;
        if (n.rep == val_rep::exact_acc) return fail("UNSUPPORTED_EXACT_ACC_IN_MACH");

        switch (op) {
        case prim_op::constant: {
            if (static_cast<const_kind>(n.subop) == const_kind::block_param) return true;
            if (n.lhs >= g.consts.size()) return fail("CONST_INDEX_OOB");
            const val_slot& s  = g.consts[n.lhs];
            uint16_t        vr = kInvalidVReg;
            if (n.rep == val_rep::f64)
                vr = p.imm_f64(s.f64, ln, sid);
            else if (n.rep == val_rep::f32)
                vr = p.imm_f64(std::bit_cast<float>(static_cast<uint32_t>(s.u64)), ln, sid);
            else if (n.rep == val_rep::bool_)
                vr = p.imm_i64((s.u64 & 1ULL) != 0ULL ? 1 : 0, ln, sid);
            else
                vr = canon_int(
                    p.imm_i64(
                        is_signed_int_rep(n.rep) ? s.i64 : static_cast<int64_t>(s.u64), ln, sid
                    ),
                    n.rep,
                    ln,
                    sid
                );
            record_def(id, bb_id, vr);
            return true;
        }

        case prim_op::unary: {
            const auto     k   = static_cast<unary_kind>(n.subop);
            const auto     pol = static_cast<ovf_policy>(n.policy);
            const uint16_t xv  = vregs[n.lhs];
            if (is_fp_rep(n.rep)) {
                MachOp mop = MachOp::NegF64;
                if (k == unary_kind::abs)
                    mop = MachOp::AbsF64;
                else if (k == unary_kind::sqrt) {
                    if (pol != ovf_policy::wrap)
                        p.br_fcmp(
                            CondCode::Lt,
                            xv,
                            p.imm_f64(0.0, ln, sid),
                            request_deopt(bb_id, n.aux_id),
                            ln,
                            sid
                        );
                    mop = MachOp::SqrtF64;
                } else if (k != unary_kind::neg)
                    return fail("INVALID_FP_UNARY");
                record_def(id, bb_id, emit_un(mop, true, xv, ln, sid));
                return true;
            }
            if (k == unary_kind::neg) {
                if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep)) {
                    const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
                    if (n.rep == val_rep::i64) {
                        const uint16_t dst = p.new_vreg(false);
                        p.emit(
                            MachInst{
                                .op           = MachOp::SubI64Ovf,
                                .dst          = dst,
                                .lhs          = p.imm_i64(0, ln, sid),
                                .rhs          = xv,
                                .target_label = cold_lbl,
                                .ssa_id       = sid,
                                .py_line      = ln
                            }
                        );
                        record_def(id, bb_id, dst);
                        return true;
                    }
                    trap_signed_min(xv, n.rep, cold_lbl, ln, sid);
                }
                record_def(
                    id,
                    bb_id,
                    canon_int(emit_un(MachOp::NegI64, false, xv, ln, sid), n.rep, ln, sid)
                );
                return true;
            }
            if (k == unary_kind::bit_not) {
                const uint16_t mask = p.imm_i64(n.rep == val_rep::bool_ ? 1 : -1, ln, sid);
                record_def(
                    id,
                    bb_id,
                    canon_int(p.bin_i64(MachOp::XorI64, xv, mask, ln, sid), n.rep, ln, sid)
                );
                return true;
            }
            if (k == unary_kind::abs) {
                if (is_unsigned_int_rep(n.rep)) {
                    record_def(id, bb_id, xv);
                    return true;
                }
                if (pol == ovf_policy::deopt_on_ovf)
                    trap_signed_min(xv, n.rep, request_deopt(bb_id, n.aux_id), ln, sid);
                const uint16_t is_neg
                    = emit_cmp(false, CondCode::Lt, xv, p.imm_i64(0, ln, sid), ln, sid);
                record_def(
                    id, bb_id, canon_int(emit_cond_neg_i64(xv, is_neg, ln, sid), n.rep, ln, sid)
                );
                return true;
            }
            return fail("INVALID_INT_UNARY");
        }

        case prim_op::binary: {
            const auto     k   = static_cast<binary_kind>(n.subop);
            const auto     pol = static_cast<ovf_policy>(n.policy);
            const uint16_t lv = vregs[n.lhs], rv = vregs[n.rhs];
            if (is_fp_rep(n.rep)) {
                MachOp mop = MachOp::AddF64;
                if (k == binary_kind::sub)
                    mop = MachOp::SubF64;
                else if (k == binary_kind::mul)
                    mop = MachOp::MulF64;
                else if (k == binary_kind::div_ieee) {
                    if (pol != ovf_policy::wrap)
                        p.br_fcmp(
                            CondCode::Eq,
                            rv,
                            p.imm_f64(0.0, ln, sid),
                            request_deopt(bb_id, n.aux_id),
                            ln,
                            sid
                        );
                    mop = MachOp::DivF64;
                } else if (k != binary_kind::add)
                    return fail("INVALID_FP_BINARY");
                record_def(id, bb_id, p.bin_f64(mop, lv, rv, ln, sid));
                return true;
            }
            if (k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul
                || k == binary_kind::bit_and || k == binary_kind::bit_or
                || k == binary_kind::bit_xor) {
                const bool arith
                    = (k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul);
                const bool trap
                    = arith && pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep);
                if (trap && n.rep == val_rep::i64) {
                    const MachOp   mop = (k == binary_kind::add) ? MachOp::AddI64Ovf :
                                         (k == binary_kind::sub) ? MachOp::SubI64Ovf :
                                                                   MachOp::MulI64Ovf;
                    const uint16_t dst = p.new_vreg(false);
                    p.emit(
                        MachInst{
                            .op           = mop,
                            .dst          = dst,
                            .lhs          = lv,
                            .rhs          = rv,
                            .target_label = request_deopt(bb_id, n.aux_id),
                            .ssa_id       = sid,
                            .py_line      = ln
                        }
                    );
                    record_def(id, bb_id, dst);
                    return true;
                }
                const MachOp   mop    = (k == binary_kind::add)     ? MachOp::AddI64 :
                                        (k == binary_kind::sub)     ? MachOp::SubI64 :
                                        (k == binary_kind::mul)     ? MachOp::MulI64 :
                                        (k == binary_kind::bit_and) ? MachOp::AndI64 :
                                        (k == binary_kind::bit_or)  ? MachOp::OrI64 :
                                                                      MachOp::XorI64;
                const uint16_t wide   = p.bin_i64(mop, lv, rv, ln, sid);
                const uint16_t narrow = canon_int(wide, n.rep, ln, sid);
                if (trap)
                    p.br_cmp(CondCode::Ne, wide, narrow, request_deopt(bb_id, n.aux_id), ln, sid);
                record_def(id, bb_id, narrow);
                return true;
            }
            if (k == binary_kind::shl) {
                const uint16_t cold_lbl
                    = (pol != ovf_policy::wrap) ? request_deopt(bb_id, n.aux_id) : 0xFFFFu;
                if (pol != ovf_policy::wrap)
                    p.br_cmp_imm(
                        CondCode::Uge,
                        rv,
                        static_cast<int32_t>(rep_bit_width(n.rep)),
                        cold_lbl,
                        ln,
                        sid
                    );
                const uint16_t narrow
                    = canon_int(p.bin_i64(MachOp::ShlI64, lv, rv, ln, sid), n.rep, ln, sid);
                if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep))
                    p.br_cmp(
                        CondCode::Ne,
                        p.bin_i64(MachOp::SarI64, narrow, rv, ln, sid),
                        lv,
                        cold_lbl,
                        ln,
                        sid
                    );
                record_def(id, bb_id, narrow);
                return true;
            }
            if (k == binary_kind::shr) {
                if (pol != ovf_policy::wrap)
                    p.br_cmp_imm(
                        CondCode::Uge,
                        rv,
                        static_cast<int32_t>(rep_bit_width(n.rep)),
                        request_deopt(bb_id, n.aux_id),
                        ln,
                        sid
                    );
                if (n.rep == val_rep::u64) {
                    record_def(
                        id,
                        bb_id,
                        emit_c_call_i64(
                            reinterpret_cast<uint64_t>(&shr_u64_leaf),
                            {lv, rv},
                            use_pmost,
                            false,
                            true,
                            ln,
                            sid
                        )
                    );
                    return true;
                }
                record_def(
                    id, bb_id, canon_int(p.bin_i64(MachOp::SarI64, lv, rv, ln, sid), n.rep, ln, sid)
                );
                return true;
            }
            return fail("INVALID_INT_BINARY");
        }

        case prim_op::divmod_floor: {
            const bool     is_div = (static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div);
            const uint16_t lv = vregs[n.lhs], rv = vregs[n.rhs];
            const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
            if (is_fp_rep(n.rep)) {
                p.br_fcmp(CondCode::Eq, rv, p.imm_f64(0.0, ln, sid), cold_lbl, ln, sid);
                const uint64_t fn = is_div ? reinterpret_cast<uint64_t>(&floor_div_f64_leaf) :
                                             reinterpret_cast<uint64_t>(&floor_mod_f64_leaf);
                record_def(id, bb_id, emit_c_call_f64(fn, {lv, rv}, false, ln, sid));
                return true;
            }
            br_z(rv, cold_lbl, ln, sid);
            uint64_t fn = is_div ? reinterpret_cast<uint64_t>(&div_u64_leaf) :
                                   reinterpret_cast<uint64_t>(&mod_u64_leaf);
            if (is_signed_int_rep(n.rep)) {
                const uint16_t ok_lbl = p.new_label();
                p.br_cmp_imm(CondCode::Ne, rv, -1, ok_lbl, ln, sid);
                trap_signed_min(lv, n.rep, cold_lbl, ln, sid);
                p.mark(ok_lbl, ln);
                fn = is_div ? reinterpret_cast<uint64_t>(&floor_div_i64_leaf) :
                              reinterpret_cast<uint64_t>(&floor_mod_i64_leaf);
            }
            const uint16_t dst = emit_c_call_i64(fn, {lv, rv}, use_pmost, false, true, ln, sid);
            record_def(id, bb_id, canon_int(dst, n.rep, ln, sid));
            return true;
        }

        case prim_op::compare: {
            const auto pred = static_cast<CondCode>(n.subop);
            const bool flt  = is_fp_rep(static_cast<val_rep>(n.policy));
            if (flt && static_cast<uint8_t>(pred) > static_cast<uint8_t>(CondCode::Ge))
                return fail("INVALID_FP_CMP_PRED");
            record_def(id, bb_id, emit_cmp(flt, pred, vregs[n.lhs], vregs[n.rhs], ln, sid));
            return true;
        }

        case prim_op::select: {
            const uint32_t cond_id = unpack_node_aux_u32(n);
            if (cond_id >= vregs.size()) return fail("SELECT_COND_OOB");
            record_def(
                id,
                bb_id,
                emit_sel(is_fp_rep(n.rep), vregs[n.lhs], vregs[n.rhs], vregs[cond_id], ln, sid)
            );
            return true;
        }

        case prim_op::cast: {
            const auto     k       = static_cast<cast_kind>(n.subop);
            const auto     src_rep = static_cast<val_rep>(n.policy);
            const uint16_t sv      = vregs[n.lhs];
            uint16_t       vr      = kInvalidVReg;
            if (k == cast_kind::widen_exact) {
                if (is_fp_rep(n.rep))
                    vr = is_fp_rep(src_rep) ? sv : emit_un(MachOp::CvtI64ToF64, true, sv, ln, sid);
                else
                    vr = canon_int(sv, n.rep, ln, sid);
            } else if (k == cast_kind::int_to_float_ieee) {
                if (!is_fp_rep(n.rep)) return fail("INVALID_INT_TO_FLOAT_DST");
                vr = (src_rep == val_rep::u64) ?
                         emit_c_call_f64(
                             reinterpret_cast<uint64_t>(&cvt_u64_to_f64_leaf), {sv}, false, ln, sid
                         ) :
                         emit_un(MachOp::CvtI64ToF64, true, sv, ln, sid);
            } else if (k == cast_kind::narrow_checked) {
                if (is_fp_rep(n.rep) && is_fp_rep(src_rep)) {
                    vr = roundtrip_scratch_cast(sv, val_rep::f32, val_rep::f32, 4u, ln, sid);
                } else {
                    const bool chk_neg = (is_signed_int_rep(src_rep) && is_unsigned_int_rep(n.rep))
                                         || (src_rep == val_rep::u64 && is_signed_int_rep(n.rep));
                    vr                 = emit_checked_narrow(
                        sv, chk_neg, n.rep, request_deopt(bb_id, n.aux_id), ln, sid
                    );
                }
            } else if (k == cast_kind::bitcast) {
                if (is_fp_rep(src_rep) && !is_fp_rep(n.rep)) {
                    vr = (src_rep == val_rep::f64) ?
                             canon_int(
                                 emit_un(MachOp::BitcastF64ToI64, false, sv, ln, sid),
                                 n.rep,
                                 ln,
                                 sid
                             ) :
                             roundtrip_scratch_cast(sv, val_rep::f32, n.rep, 4u, ln, sid);
                } else if (!is_fp_rep(src_rep) && is_fp_rep(n.rep)) {
                    vr = roundtrip_scratch_cast(
                        sv, src_rep, n.rep, (n.rep == val_rep::f32) ? 4u : 8u, ln, sid
                    );
                } else {
                    vr = is_fp_rep(n.rep) ? sv : canon_int(sv, n.rep, ln, sid);
                }
            } else
                return fail("INVALID_CAST_KIND");
            record_def(id, bb_id, vr);
            return true;
        }

        case prim_op::unbox: return lower_unbox_node(bb_id, id, n, ln, sid);

        case prim_op::box: {
            const auto     src_rep = static_cast<val_rep>(n.policy);
            const bool     fp_src  = is_fp_rep(src_rep);
            const uint64_t fn      = fp_src ? reinterpret_cast<uint64_t>(env.box_f64_fn) :
                                              reinterpret_cast<uint64_t>(env.box_int_fn);
            if (fn == 0ULL) return fail(fp_src ? "MISSING_BOX_F64_FN" : "MISSING_BOX_INT_FN");
            const uint16_t args[1] = {vregs[n.lhs]};
            const uint16_t dst     = emit_const_call(
                fp_src ? MachOp::CallConstPtrBoxF64 : MachOp::CallConstPtrI64,
                fn,
                "box",
                args,
                true,
                false,
                false,
                ln,
                sid
            );
            br_z(dst, ensure_oom_abort_lbl(), ln, sid);
            record_def(id, bb_id, dst);
            return true;
        }

        case prim_op::depend_watch: return true;

        case prim_op::guard_pred:
            br_z(vregs[n.lhs], request_deopt(bb_id, n.aux_id), ln, sid);
            return true;

        case prim_op::guard_epoch: {
            const field_desc* fd = lookup_field(n.extra_u16);
            if (fd == nullptr) return false;
            const uint16_t cur_ep = emit_typed_load(
                vregs[n.lhs], fd->byte_offset, val_rep::u64, fd->byte_width, ln, sid
            );
            if (err != nullptr) return false;
            uint16_t exp_v = kInvalidVReg;
            if (guard_epoch_has_ssa_rhs(n)) {
                if (n.rhs >= vregs.size() || vregs[n.rhs] == kInvalidVReg)
                    return fail("GUARD_EPOCH_RHS_UNDEF");
                exp_v = vregs[n.rhs];
            } else {
                exp_v = p.imm_i64(static_cast<int64_t>(static_cast<uint64_t>(n.rhs)), ln, sid);
            }
            p.br_cmp(CondCode::Ne, cur_ep, exp_v, request_deopt(bb_id, n.aux_id), ln, sid);
            return true;
        }

        case prim_op::load_field: {
            const field_desc* fd = lookup_field(n.aux_id);
            if (fd == nullptr) return false;
            const uint16_t vr
                = emit_typed_load(vregs[n.lhs], fd->byte_offset, n.rep, fd->byte_width, ln, sid);
            if (err != nullptr) return false;
            emit_post_mem_barrier(n, true, ln, sid);
            record_def(id, bb_id, vr);
            return true;
        }

        case prim_op::store_field: {
            const field_desc* fd     = lookup_field(n.aux_id);
            uint32_t          val_id = 0u;
            if (fd == nullptr || !unpack_single_extra(n, "STORE_FIELD_ARGS_OOB", val_id))
                return false;
            emit_store_pre_barrier(n, ln, sid);
            if (!emit_typed_store(
                    vregs[n.lhs],
                    fd->byte_offset,
                    vregs[val_id],
                    g.nodes[val_id].rep,
                    fd->byte_width,
                    ln,
                    sid
                ))
                return false;
            emit_post_mem_barrier(n, false, ln, sid);
            return true;
        }

        case prim_op::load_indexed: {
            uint32_t idx_id = 0u;
            if (!unpack_single_extra(n, "LOAD_INDEXED_ARGS_OOB", idx_id)) return false;
            const auto ia = resolve_indexed_field(n, idx_id, n.rep, ln, sid);
            if (!ia.ok) return false;
            const uint16_t vr = emit_typed_load(ia.addr, ia.off, n.rep, ia.ew, ln, sid);
            if (err != nullptr) return false;
            emit_post_mem_barrier(n, true, ln, sid);
            record_def(id, bb_id, vr);
            return true;
        }

        case prim_op::store_indexed: {
            const auto extra = g.extra_args_of(n);
            if (extra.size() < 2u) return fail("STORE_INDEXED_ARGS_OOB");
            const val_rep vrep = g.nodes[extra[1]].rep;
            const auto    ia   = resolve_indexed_field(n, extra[0], vrep, ln, sid);
            if (!ia.ok) return false;
            emit_store_pre_barrier(n, ln, sid);
            if (!emit_typed_store(ia.addr, ia.off, vregs[extra[1]], vrep, ia.ew, ln, sid))
                return false;
            emit_post_mem_barrier(n, false, ln, sid);
            return true;
        }

        case prim_op::alloc_virt: record_def(id, bb_id, p.imm_i64(0, ln, sid)); return true;

        case prim_op::commit_virt: {
            if (env.direct_call_fn == nullptr) return fail("UNLOWERED_VIRTUAL_OBJECT");
            const uint16_t value = emit_status_helper_call(
                0x80000000u | n.aux_id, g.extra_args_of(n), 0xFFFFu, val_rep::u64
            );
            record_def(id, bb_id, value);
            return true;
        }

        case prim_op::retain_ref:
            if (!emit_rc_op(true, vregs[n.lhs], ln, sid)) return false;
            record_def(id, bb_id, vregs[n.lhs]);
            return true;

        case prim_op::release_ref: return emit_rc_op(false, vregs[n.lhs], ln, sid);

        case prim_op::borrow_pin: record_def(id, bb_id, vregs[n.lhs]); return true;

        case prim_op::critical_enter: {
            if (env.cs_enter_slot_fn != nullptr && env.cs_slot_bytes > 0u) {
                const uint32_t qword_idx
                    = (static_cast<uint32_t>(n.aux_id) * env.cs_slot_bytes) / 8u;
                const uint16_t slot_mem = p.slot_addr(host_res_slot, qword_idx, ln, sid);
                const uint16_t bv       = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg) ?
                                              vregs[n.rhs] :
                                              p.imm_i64(0, ln, sid);
                emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.cs_enter_slot_fn),
                    {slot_mem,
                     vregs[n.lhs],
                     bv,
                     p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid)},
                    false,
                    false,
                    false,
                    ln,
                    sid
                );
                record_def(id, bb_id, slot_mem);
                return true;
            }
            record_def(id, bb_id, p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid));
            return true;
            return true;
        }

        case prim_op::critical_exit:
            if (env.cs_exit_slot_fn != nullptr && env.cs_slot_bytes > 0u)
                emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.cs_exit_slot_fn),
                    {vregs[n.lhs]},
                    false,
                    false,
                    false,
                    ln,
                    sid
                );
            return true;

        case prim_op::region_branch: {
            const uint32_t t_bb = n.aux_id, f_bb = n.extra_u16;
            uint16_t       t_lbl = bb_lbls[t_bb];
            if (!g.blocks[t_bb].params.empty()) {
                t_lbl = p.new_label();
                (void)edge_moves.push_back(
                    hot_edge_move{t_lbl, bb_lbls[t_bb], bb_id, t_bb, 0u, sid, ln}
                );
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
                    const uint16_t rv  = rets.empty() ? p.imm_i64(0, ln, sid) : vregs[rets[0]];
                    const MachOp   rop = (!rets.empty() && p.ret_kind == RetKind::F64) ?
                                             MachOp::RetF64 :
                                             MachOp::RetI64;
                    p.emit(MachInst{.op = rop, .lhs = rv});
                    return true;
                }
                if (rets.size() > 4u) return fail("TUPLE_RETURN_ARITY_EXCEEDED");
                const uint16_t z = p.imm_i64(0, ln, sid);
                p.st_i64(out_ptr_vreg, 0, z, ln, sid);
                for (size_t j = 0; j < rets.size(); ++j) {
                    const uint32_t rid = rets[j];
                    const auto     off = static_cast<int32_t>(
                        offsetof(prim_call_out, rets) + j * sizeof(val_slot)
                    );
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
            const auto args = g.extra_args_of(n);
            const bool has_direct
                = n.lhs < env.direct_callees.size()
                  && (env.direct_callees[n.lhs].kind == direct_callee_kind::self_recurse
                      || env.direct_callees[n.lhs].entry_pc != 0ULL);
            if (has_direct || env.direct_call_fn != nullptr) {
                const uint16_t out_ptr   = p.slot_addr(ensure_call_out_slot(), 0u, ln, sid);
                const uint16_t boxed_lbl = request_deopt(bb_id, n.aux_id, V16_FAULT_NONE);
                const uint16_t exc_lbl   = request_deopt(bb_id, n.aux_id, V16_FAULT_CALLEE_EXC);
                const uint16_t cold_lbl  = p.new_label();
                const uint16_t ok_lbl    = p.new_label();
                uint16_t       st_vr     = kInvalidVReg;
                uint8_t        ret_n     = 1u;
                bool           relay     = false;
                if (has_direct) {
                    const auto& dc = env.direct_callees[n.lhs];
                    if (dc.check_sig) {
                        bool mismatch = dc.arity > K_MAX_DIRECT_ARITY
                                        || dc.ret_count > K_MAX_DIRECT_RETS
                                        || args.size() != dc.arity;
                        if (!mismatch) {
                            for (size_t i = 0; i < args.size(); ++i) {
                                const val_rep rep = g.nodes[args[i]].rep;
                                mismatch |= rep != dc.param_reps[i] || rep == val_rep::void_
                                            || rep == val_rep::exact_acc;
                            }
                            const auto sig
                                = compute_sig_key({dc.param_reps, dc.arity}, dc.call_flags);
                            mismatch |= sig.arity != dc.expected_sig.arity
                                        || sig.call_flags != dc.expected_sig.call_flags
                                        || sig.overflow_hash != dc.expected_sig.overflow_hash
                                        || sig.first8_reps != dc.expected_sig.first8_reps;
                            const val_rep result_rep = dc.ret_count > 1u || dc.ret_count == 0u ?
                                                           val_rep::obj_ref :
                                                           dc.ret_reps[0];
                            mismatch |= n.rep != result_rep;
                        }
                        if (mismatch) return fail("DIRECT_CALLEE_SIG_MISMATCH");
                    }
                    if (args.size() != dc.arity || args.size() + 1u > kMaxCallArgs)
                        return fail("DIRECT_CALLEE_ARITY_MISMATCH");
                    uint16_t cargs[kMaxCallArgs]{};
                    for (size_t i = 0; i < args.size(); ++i) cargs[i] = vregs[args[i]];
                    cargs[args.size()] = out_ptr;
                    if (dc.kind == direct_callee_kind::direct_entry) {
                        st_vr = emit_const_call(
                            MachOp::CallConstPtrI64,
                            dc.entry_pc,
                            "direct_callee",
                            {cargs, args.size() + 1u},
                            true,
                            false,
                            false,
                            ln,
                            sid
                        );
                    } else if (dc.kind == direct_callee_kind::self_recurse) {
                        st_vr = p.new_vreg(false);
                        p.emit(
                            MachInst{
                                .op            = MachOp::CallSelfI64,
                                .num_call_args = static_cast<uint8_t>(args.size() + 1u),
                                .dst           = st_vr,
                                .call_arg_off  = p.push_call_args({cargs, args.size() + 1u}),
                                .ssa_id        = sid,
                                .py_line       = ln
                            }
                        );
                    } else {
                        const uint16_t slot_addr
                            = p.ld_cp(p.add_const_u64(dc.entry_pc, "direct_sig_slot"), ln, sid);
                        const uint16_t fn_pc = p.ld_i64(slot_addr, 0, ln, sid);
                        p.emit(
                            MachInst{
                                .op = MachOp::MemBarrier, .aux = 1u, .ssa_id = sid, .py_line = ln
                            }
                        );
                        st_vr = p.new_vreg(false);
                        mov_v(false, st_vr, p.imm_i64(V16_STATUS_DETACHED, ln, sid), ln, sid);
                        br_z(fn_pc, cold_lbl, ln, sid);
                        const uint16_t call_st = p.new_vreg(false);
                        p.emit(
                            MachInst{
                                .op            = MachOp::CallIndirectI64,
                                .num_call_args = static_cast<uint8_t>(args.size() + 1u),
                                .dst           = call_st,
                                .lhs           = fn_pc,
                                .call_arg_off  = p.push_call_args({cargs, args.size() + 1u}),
                                .ssa_id        = sid,
                                .py_line       = ln
                            }
                        );
                        mov_v(false, st_vr, call_st, ln, sid);
                        br_nz(st_vr, cold_lbl, ln, sid);
                    }
                    ret_n = dc.ret_count;
                    relay = (env.direct_call_fn != nullptr);
                } else {
                    const uint16_t args_ptr = spill_arg_ids(args, ln, sid);
                    const uint16_t ctx_v    = p.imm_i64(
                        static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx)), ln, sid
                    );
                    st_vr = emit_c_call_i64(
                        reinterpret_cast<uint64_t>(env.direct_call_fn),
                        {p.imm_i64(static_cast<int64_t>(n.lhs), ln, sid),
                         args_ptr,
                         p.imm_i64(static_cast<int64_t>(args.size()), ln, sid),
                         out_ptr,
                         ctx_v},
                        false,
                        false,
                        true,
                        ln,
                        sid
                    );
                }
                if (!call_sites.push_back(
                        cold_call_site{
                            cold_lbl,
                            ok_lbl,
                            boxed_lbl,
                            exc_lbl,
                            st_vr,
                            out_ptr,
                            n.lhs,
                            n.rhs,
                            n.extra_u16,
                            relay
                        }
                    )) {
                    return fail("COMPILE_ARENA_OOM");
                }
                br_nz(st_vr, cold_lbl, ln, sid);
                p.mark(ok_lbl, ln);
                constexpr auto rets_off = static_cast<int32_t>(offsetof(prim_call_out, rets));
                if (n.rep != val_rep::void_) {
                    if (ret_n > 1u && n.rep == val_rep::obj_ref) {
                        record_def(id, bb_id, p.add_imm(out_ptr, rets_off, ln, sid));
                    } else {
                        const uint16_t rv = emit_typed_load(
                            out_ptr, rets_off, n.rep, rep_byte_width(n.rep), ln, sid
                        );
                        if (err != nullptr) return false;
                        record_def(id, bb_id, rv);
                    }
                }
                return true;
            }
            if (env.direct_call_fn == nullptr) return fail("MISSING_DIRECT_CALL_FN");
            const uint16_t value = emit_status_helper_call(n.lhs, args, n.aux_id, n.rep);
            if (n.rep != val_rep::void_) record_def(id, bb_id, value);
            return true;
        }

        case prim_op::call_frame_pure: {
            if (n.lhs >= g.consts.size()) return fail("PURE_CALL_CONST_OOB");
            const uint64_t fn_addr = g.consts[n.lhs].u64;
            if (fn_addr == 0ULL) return fail("PURE_CALL_NULL_FN");
            const auto args = g.extra_args_of(n);
            if (args.size() > kMaxCallArgs) return fail("PURE_CALL_ARITY_OOB");
            uint16_t cargs[kMaxCallArgs]{};
            for (size_t i = 0; i < args.size(); ++i) cargs[i] = vregs[args[i]];
            uint16_t dst = emit_const_call(
                is_fp_rep(n.rep) ? MachOp::CallConstPtrF64 : MachOp::CallConstPtrI64,
                fn_addr,
                "fn_pure",
                {cargs, args.size()},
                n.rep != val_rep::void_,
                false,
                false,
                ln,
                sid
            );
            if (!is_fp_rep(n.rep) && n.rep != val_rep::void_) dst = canon_int(dst, n.rep, ln, sid);
            if (static_cast<pure_call_eff>(n.subop) != pure_call_eff::pure_total
                && n.rep == val_rep::obj_ref)
                br_z(dst, request_deopt(bb_id, n.aux_id, V16_FAULT_CALLEE_EXC), ln, sid);
            if (n.rep != val_rep::void_) record_def(id, bb_id, dst);
            return true;
        }

        case prim_op::safepoint_poll: {
            if (env.eval_breaker_addr == nullptr) return true;
            const uint16_t ptr_ci = p.add_const_u64(
                reinterpret_cast<uint64_t>(env.eval_breaker_addr), "eval_breaker"
            );
            const uint16_t cur_eb   = p.ld_i64(p.ld_cp(ptr_ci, ln, sid), 0, ln, sid);
            const uint16_t cold_lbl = request_deopt(bb_id, n.aux_id);
            if (env.clean_eval_breaker == 0u)
                br_nz(cur_eb, cold_lbl, ln, sid);
            else
                p.br_cmp(
                    CondCode::Ne,
                    cur_eb,
                    p.imm_i64(int64_t(env.clean_eval_breaker), ln, sid),
                    cold_lbl,
                    ln,
                    sid
                );
            return true;
        }

        case prim_op::deopt_continue:
            p.jmp(request_deopt(bb_id, n.aux_id, n.subop), ln, sid);
            return true;

        case prim_op::span_acquire: {
            if (env.span_acquire_slot_fn != nullptr && env.span_slot_bytes > 0u) {
                const uint16_t deopt_lbl = request_deopt(bb_id, n.aux_id, V16_FAULT_CALLEE_EXC);
                br_z(vregs[n.lhs], deopt_lbl, ln, sid);
                const uint32_t byte_off
                    = static_cast<uint32_t>(env.cs_slot_bytes) * res_layout.cs_slot_count
                      + static_cast<uint32_t>(n.subop) * env.span_slot_bytes;
                const uint16_t slot_mem = p.slot_addr(host_res_slot, byte_off / 8u, ln, sid);
                const uint16_t ctx_v    = p.imm_i64(
                    static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx)), ln, sid
                );
                const uint16_t rc_v = emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.span_acquire_slot_fn),
                    {slot_mem,
                     vregs[n.lhs],
                     p.imm_i64(static_cast<int64_t>(n.subop), ln, sid),
                     p.imm_i64(static_cast<int64_t>(n.policy), ln, sid),
                     ctx_v},
                    false,
                    false,
                    true,
                    ln,
                    sid
                );
                p.br_cmp_imm(
                    CondCode::Lt, canon_int(rc_v, val_rep::i32, ln, sid), 0, deopt_lbl, ln, sid
                );
                record_def(id, bb_id, slot_mem);
                return true;
            }
            br_z(vregs[n.lhs], request_deopt(bb_id, n.aux_id), ln, sid);
            record_def(id, bb_id, vregs[n.lhs]);
            return true;
        }

        case prim_op::span_release: {
            if (env.span_release_slot_fn != nullptr && env.span_slot_bytes > 0u) {
                const uint16_t ctx_v = p.imm_i64(
                    static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx)), ln, sid
                );
                emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.span_release_slot_fn),
                    {vregs[n.lhs], ctx_v},
                    false,
                    false,
                    false,
                    ln,
                    sid
                );
                return true;
            }
            return true;
        }

        case prim_op::stream_kernel: {
            if (env.stream_exec_fn == nullptr) return fail("MISSING_STREAM_EXEC_FN");
            const auto     ins      = g.node_args(n.lhs, n.extra_u16);
            const uint16_t args_ptr = spill_arg_ids(ins, ln, sid);
            const uint16_t out_v    = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg) ?
                                          vregs[n.rhs] :
                                          p.imm_i64(0, ln, sid);
            const uint16_t raw_ret  = emit_c_call_i64(
                reinterpret_cast<uint64_t>(env.stream_exec_fn),
                {p.imm_i64(static_cast<int64_t>(n.aux_id), ln, sid),
                 args_ptr,
                 p.imm_i64(static_cast<int64_t>(ins.size()), ln, sid),
                 out_v},
                false,
                false,
                n.rep != val_rep::void_,
                ln,
                sid
            );
            record_raw_i64_ret(id, bb_id, n.rep, raw_ret, ln, sid);
            return true;
        }
        }
        return fail("UNKNOWN_PRIM_OP");
    }

    void emit_deopt_return_tail(uint16_t cp_id, uint16_t fault_kind) noexcept {
        if (cfg.abi == entry_abi::prim_status_out && env.on_deopt_spill_frame != nullptr
            && cp_id != 0xFFFFu) {
            const uint16_t status
                = p.bin_i64(MachOp::AndI64, p.ld_i64(out_ptr_vreg, 0), p.imm_i64(0xFFFFFFFFLL));
            p.emit({.op = MachOp::RetI64, .lhs = status});
        } else if (cfg.abi == entry_abi::prim_status_out) {
            const uint64_t packed = uint64_t{V16_STATUS_EXC} | (uint64_t{cp_id} << 32u)
                                    | (uint64_t{fault_kind} << 48u);
            p.st_i64(out_ptr_vreg, 0, p.imm_i64(static_cast<int64_t>(packed)));
            p.emit({.op = MachOp::RetI64, .lhs = p.imm_i64(V16_STATUS_EXC)});
        } else {
            const uint16_t sentinel = p.imm_i64(env.deopt_sentinel_i64);
            if (p.ret_kind == RetKind::F64)
                p.emit(
                    {.op  = MachOp::RetF64,
                     .lhs = emit_un(MachOp::CvtI64ToF64, true, sentinel, 0u, 0u)}
                );
            else
                p.emit({.op = MachOp::RetI64, .lhs = sentinel});
        }
    }

    [[nodiscard]] uint16_t vreg_dominates_site(
        const deopt_site& site, uint32_t ssa_id
    ) const noexcept {
        if (ssa_id >= vregs.size() || vregs[ssa_id] == kInvalidVReg) return kInvalidVReg;
        const uint32_t dbb = def_bb[ssa_id];
        if ((dbb == site.bb_id && def_step[ssa_id] <= site.step)
            || (dbb != site.bb_id && dbb != UINT32_MAX && dominates(dbb, site.bb_id)))
            return vregs[ssa_id];
        return kInvalidVReg;
    }

    [[nodiscard]] uint16_t resolve_live_deopt_vreg(
        const deopt_site& site, uint32_t ssa_id
    ) const noexcept {
        if (ssa_id >= vregs.size()) return kInvalidVReg;
        if (const uint16_t vr = vreg_dominates_site(site, ssa_id); vr != kInvalidVReg) return vr;
        const prim_node& sn = g.nodes[ssa_id];
        if (static_cast<prim_op>(sn.op) != prim_op::constant
            || static_cast<const_kind>(sn.subop) != const_kind::block_param)
            return kInvalidVReg;
        const auto& cur_blk = g.blocks[site.bb_id];
        if (cur_blk.insts.empty()) return kInvalidVReg;
        const auto& term = g.nodes[cur_blk.insts.data[cur_blk.insts.size - 1u]];
        const auto  top  = static_cast<prim_op>(term.op);
        if (top == prim_op::region_jump && term.aux_id == sn.aux_id
            && sn.extra_u16 < cur_blk.edge_args[0].size)
            return vreg_dominates_site(site, cur_blk.edge_args[0].data[sn.extra_u16]);
        if (top == prim_op::region_branch) {
            const bool m0 = (term.aux_id == sn.aux_id && sn.extra_u16 < cur_blk.edge_args[0].size);
            const bool m1
                = (term.extra_u16 == sn.aux_id && sn.extra_u16 < cur_blk.edge_args[1].size);
            if (m0 && !m1) {
                return vreg_dominates_site(site, cur_blk.edge_args[0].data[sn.extra_u16]);
            }
            if (m1 && !m0) {
                return vreg_dominates_site(site, cur_blk.edge_args[1].data[sn.extra_u16]);
            }
            if (m0 && m1
                && cur_blk.edge_args[0].data[sn.extra_u16]
                       == cur_blk.edge_args[1].data[sn.extra_u16]) {
                return vreg_dominates_site(site, cur_blk.edge_args[0].data[sn.extra_u16]);
            }
        }
        return kInvalidVReg;
    }

    [[nodiscard]] bool emit_cold_sections() noexcept {
        if (detached_lbl != 0xFFFFu) {
            p.mark_cold(detached_lbl);
            if (cfg.abi == entry_abi::prim_status_out) {
                const uint16_t st = p.imm_i64(V16_STATUS_DETACHED);
                p.st_i64(out_ptr_vreg, 0, st);
                p.emit({.op = MachOp::RetI64, .lhs = st});
            } else
                emit_deopt_return_tail(0xFFFFu, V16_FAULT_NONE);
        }
        if (oom_abort_lbl != 0xFFFFu) {
            p.mark_cold(oom_abort_lbl);
            emit_deopt_return_tail(0xFFFFu, V16_FAULT_CALLEE_EXC);
        }
        for (const auto& ds : decref_sites) {
            p.mark_cold(ds.cold_lbl);
            emit_c_call_i64(
                reinterpret_cast<uint64_t>(env.rc.decref_cabi), {ds.obj_vreg}, false, true, false
            );
            p.jmp(ds.done_lbl);
        }
        for (const auto& cs : call_sites) {
            p.mark_cold(cs.cold_lbl);
            uint16_t st_check = cs.st_vreg;
            if (cs.relay_fn && env.direct_call_fn != nullptr) {
                p.st_i64(cs.out_ptr, 0, cs.st_vreg);
                const auto     cargs    = g.node_args(cs.arg_off, cs.arg_cnt);
                const uint16_t args_ptr = spill_arg_ids(cargs, 0u, 0u);
                const uint16_t ctx_v
                    = p.imm_i64(static_cast<int64_t>(reinterpret_cast<uintptr_t>(env.deopt_ctx)));
                st_check = emit_c_call_i64(
                    reinterpret_cast<uint64_t>(env.direct_call_fn),
                    {p.imm_i64(static_cast<int64_t>(0x80000000ULL | cs.call_id)),
                     args_ptr,
                     p.imm_i64(static_cast<int64_t>(cargs.size())),
                     cs.out_ptr,
                     ctx_v},
                    false,
                    true,
                    true
                );
                br_z(st_check, cs.ok_lbl, 0u, 0u);
            }
            p.br_cmp_imm(CondCode::Eq, st_check, V16_STATUS_EXC, cs.exc_lbl);
            p.jmp(cs.boxed_lbl);
        }

        for (const auto& site : deopt_sites) {
            uint32_t                spill_len = 0u;
            std::span<slot_binding> bindings{};
            if (!decode_cp_bindings(site.cp_id, spill_len, bindings)) return false;
            substrate::arena_vec<deopt_slot_spec> specs(arena);
            if (!bindings.empty() && !specs.reserve(bindings.size())) {
                return fail("COMPILE_ARENA_OOM");
            }
            for (const auto& b : bindings) {
                const uint16_t vr = resolve_live_deopt_vreg(site, b.ssa_val_id);
                if (vr == kInvalidVReg) return fail("UNRESOLVED_DEOPT_LIVE_VALUE");
                if (!specs.push_back(
                        deopt_slot_spec{
                            .vreg     = vr,
                            .slot_idx = b.slot_idx,
                            .rep_tag  = static_cast<uint8_t>(b.rep),
                        }
                    )) {
                    return fail("COMPILE_ARENA_OOM");
                }
            }
            p.mark_cold(site.lbl);
            if (env.on_deopt_spill_frame != nullptr) {
                const uint32_t pidx
                    = p.add_deopt_plan(site.cp_id, site.fault_kind, spill_len, specs.span());
                if (pidx == UINT32_MAX) return fail("COMPILE_ARENA_OOM");
                p.emit_deopt_spill(pidx);
                emit_deopt_return_tail(site.cp_id, site.fault_kind);
            } else {
                emit_deopt_return_tail(site.cp_id, site.fault_kind);
            }
        }
        if (!p.finalize_deopt_meta()) return fail("COMPILE_ARENA_OOM");
        return true;
    }
};

}   // namespace

lower_result lower_prim_to_mach(
    const prim_graph& opt_g, const lower_env& env, const lower_config& cfg, MachProgram& out_prog
) noexcept {
    lower_result res{};
    auto         fail_res = [&](const char* msg) noexcept {
        res.error = msg;
        return res;
    };
    if (opt_g.oom() || opt_g.blocks.empty() || opt_g.arena == nullptr || out_prog.oom()) {
        res.verify.err = verify_err::oom_or_corrupt_id;
        return fail_res("INVALID_PRIM_GRAPH");
    }
    if (cfg.run_verifier) {
        res.verify = verify_graph(opt_g, cfg.resume_g, env.rc.is_free_threaded != 0u);
        if (!res.verify.ok()) return fail_res("PRIM_VERIFY_FAILED");
    }

    lower_ctx  ctx(opt_g, env, cfg, out_prog);
    const bool use_cs_slots   = (env.cs_slot_bytes > 0u && env.cs_enter_slot_fn != nullptr);
    const bool use_span_slots = (env.span_slot_bytes > 0u && env.span_acquire_slot_fn != nullptr);
    if ((use_cs_slots && (env.cs_slot_bytes & 7u) != 0u)
        || (use_span_slots && (env.span_slot_bytes & 7u) != 0u)) {
        return fail_res("UNALIGNED_HOST_RES_SLOT");
    }
    if (use_cs_slots || use_span_slots) {
        ctx.res_layout.cs_slot_bytes   = use_cs_slots ? env.cs_slot_bytes : 0u;
        ctx.res_layout.span_slot_bytes = use_span_slots ? env.span_slot_bytes : 0u;
        for (const auto& n : opt_g.nodes) {
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::critical_enter && use_cs_slots) {
                if (n.aux_id >= 255u) return fail_res("HOST_RES_SLOT_OVERFLOW");
                ctx.res_layout.cs_slot_count = std::max<uint8_t>(
                    ctx.res_layout.cs_slot_count, static_cast<uint8_t>(n.aux_id + 1u)
                );
            } else if (op == prim_op::span_acquire && use_span_slots) {
                if (n.subop >= 255u) return fail_res("HOST_RES_SLOT_OVERFLOW");
                ctx.res_layout.span_slot_count = std::max<uint8_t>(
                    ctx.res_layout.span_slot_count, static_cast<uint8_t>(n.subop + 1u)
                );
            }
        }
        res.res_layout = ctx.res_layout;
        if (ctx.res_layout.total_bytes() > 0u) {
            ctx.host_res_slot
                = out_prog.alloc_slot((ctx.res_layout.total_bytes() + 15u) & ~15u, 16u);
            out_prog.deopt_host_res_slot_off = ctx.host_res_slot.offset;
            out_prog.deopt_frame_flags |= substrate::DEOPT_FRAME_HAS_HOST_RES;
        }
    }
    if (!ctx.compute_cfg_dominators()) return fail_res(ctx.err ? ctx.err : "CFG_DOM_FAILED");

    const size_t ncount = opt_g.nodes.size(), bcount = opt_g.blocks.size();
    if (!ctx.vregs.resize(ncount, kInvalidVReg) || !ctx.bb_lbls.resize(bcount, 0xFFFFu)
        || !ctx.def_bb.resize(ncount, UINT32_MAX) || !ctx.def_step.resize(ncount, 0u))
        return fail_res("COMPILE_ARENA_OOM");

    const auto   entry_params = opt_g.blocks[0].params.span();
    const size_t total_abi_params
        = entry_params.size() + (cfg.abi == entry_abi::prim_status_out ? 1u : 0u);
    if (total_abi_params > kMaxCallArgs) return fail_res("ENTRY_PARAM_ARITY_EXCEEDED");
    out_prog.num_params = static_cast<uint8_t>(total_abi_params);
    for (uint32_t pid : entry_params) {
        if (pid >= ncount || opt_g.nodes[pid].rep == val_rep::exact_acc)
            return fail_res("INVALID_ENTRY_PARAM");
        ctx.record_def(pid, 0u, out_prog.new_vreg(is_fp_rep(opt_g.nodes[pid].rep)));
    }
    if (cfg.abi == entry_abi::prim_status_out) ctx.out_ptr_vreg = out_prog.new_vreg(false);
    if (env.on_deopt_spill_frame != nullptr) {
        out_prog.deopt_spill_fn_addr  = reinterpret_cast<uint64_t>(env.on_deopt_spill_frame);
        out_prog.deopt_spill_ctx_addr = reinterpret_cast<uint64_t>(env.deopt_ctx);
        if (cfg.abi == entry_abi::prim_status_out) {
            ctx.out_ptr_home_slot           = out_prog.alloc_slot(8u, 8u);
            out_prog.deopt_out_ptr_slot_off = ctx.out_ptr_home_slot.offset;
            out_prog.deopt_frame_flags |= substrate::DEOPT_FRAME_HAS_OUT_PTR;
        }
    }

    out_prog.ret_kind = RetKind::I64;
    for (uint32_t b : ctx.dom.rpo) {
        ctx.bb_lbls[b] = out_prog.new_label();
        if (b != 0u) {
            for (uint32_t pid : opt_g.blocks[b].params.span()) {
                if (opt_g.nodes[pid].rep == val_rep::exact_acc)
                    return fail_res("UNSUPPORTED_EXACT_ACC_IN_MACH");
                ctx.vregs[pid] = out_prog.new_vreg(is_fp_rep(opt_g.nodes[pid].rep));
            }
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            const prim_node& n  = opt_g.nodes[id];
            const auto       op = static_cast<prim_op>(n.op);
            if ((op == prim_op::call_direct || op == prim_op::commit_virt
                 || op == prim_op::stream_kernel)
                && n.extra_u16 > ctx.max_helper_args)
                ctx.max_helper_args = n.extra_u16;
            if (op == prim_op::region_jump && n.aux_id == PRIM_RETURN_BB
                && cfg.abi == entry_abi::c_scalar) {
                const auto rets = opt_g.edge_args(b, 0u);
                if (rets.size() == 1u && is_fp_rep(opt_g.nodes[rets[0]].rep))
                    out_prog.ret_kind = RetKind::F64;
            }
        }
    }
    if (ctx.max_helper_args > 0u)
        ctx.helper_args_slot = out_prog.alloc_slot(ctx.max_helper_args * 8u, 8u);

    for (uint32_t b : ctx.dom.rpo) {
        out_prog.mark(ctx.bb_lbls[b]);
        if (b == 0u && cfg.abi == entry_abi::prim_status_out
            && env.on_deopt_spill_frame != nullptr) {
            const uint16_t home_addr = out_prog.slot_addr(ctx.out_ptr_home_slot, 0u);
            out_prog.st_i64(home_addr, 0, ctx.out_ptr_vreg);
        }
        if (b == 0u && env.detached_flag_addr != nullptr) {
            ctx.detached_lbl  = out_prog.new_label();
            const uint16_t ci = out_prog.add_const_u64(
                reinterpret_cast<uint64_t>(env.detached_flag_addr), "detached_flag"
            );
            ctx.br_nz(
                ctx.emit_typed_load(out_prog.ld_cp(ci), 0, val_rep::u8, 1u, 0u, 0u),
                ctx.detached_lbl,
                0u,
                0u
            );
        }
        if (b != 0u) {
            for (uint32_t pid : opt_g.blocks[b].params.span()) {
                ctx.def_bb[pid]   = b;
                ctx.def_step[pid] = ++ctx.cur_step;
            }
        }
        for (uint32_t id : opt_g.blocks[b].insts.span())
            if (!ctx.lower_node(b, id))
                return fail_res(ctx.err ? ctx.err : "PRIM_LOWER_NODE_FAILED");
    }

    for (const auto& em : ctx.edge_moves) {
        out_prog.mark(em.edge_lbl, em.line);
        ctx.emit_parallel_edge_copies(em.pred_bb, em.target_bb, em.arm, em.line, em.sid);
        out_prog.jmp(em.dst_lbl, em.line, em.sid);
    }
    if (!ctx.emit_cold_sections()) {
        return fail_res(ctx.err ? ctx.err : "PRIM_LOWER_COLD_FAILED");
    }
    if (out_prog.oom()) res.error = "COMPILE_ARENA_OOM";
    return res;
}

substrate::compiled_unit* compile_prim_unit(
    const prim_graph&   opt_g,
    const lower_env&    env,
    const lower_config& cfg,
    TargetArch          arch,
    lower_result*       out_res,
    compile_metrics*    out_metrics,
    InspectArtifact*    out_inspect
) noexcept {
    const uint64_t t0 = substrate::clock_monotonic_ns();
    lower_result   local_res{};
    auto           flush_err = [&]() noexcept -> substrate::compiled_unit* {
        if (out_res != nullptr) *out_res = local_res;
        return nullptr;
    };
    if (opt_g.arena == nullptr || opt_g.oom()) {
        local_res.verify.err = verify_err::oom_or_corrupt_id;
        local_res.error      = "INVALID_PRIM_GRAPH";
        return flush_err();
    }

    MachProgram prog(*opt_g.arena);
    local_res = lower_prim_to_mach(opt_g, env, cfg, prog);
    if (!local_res.ok()) return flush_err();

    CompileOptions copts{
        .simd_mode       = substrate::default_simd_mode(arch),
        .allow_pmost_abi = cfg.allow_pmost_abi && substrate::host_supports_pmost(),
    };
    if (out_inspect != nullptr) [[unlikely]] {
        out_inspect->reg_alloc.clear();
        out_inspect->disasm.clear();
    }

    const CompiledArtifact art = substrate::compile_mach_program(prog, arch, copts, out_inspect);
    if (!art.ok()) {
        local_res.error = art.error ? art.error : "MACH_COMPILE_FAILED";
        return flush_err();
    }
    if (out_res != nullptr) *out_res = local_res;

    const auto                   csz = static_cast<uint32_t>(art.code_size());
    substrate::arena_vec<pc_loc> pc_locs(*opt_g.arena);
    uint32_t first_body_off = csz, prev_off = UINT32_MAX, prev_prim = UINT32_MAX;
    size_t   last_body_idx = SIZE_MAX;

    for (size_t i = 0; i < art.pc_marks.size(); ++i) {
        const auto& rec = art.pc_marks[i];
        if (rec.ssa_id == 0u || rec.code_offset >= csz) continue;
        const uint32_t prim_idx = rec.ssa_id - 1u;
        if (prim_idx >= opt_g.locs.size()) continue;
        if (first_body_off == csz) first_body_off = rec.code_offset;
        last_body_idx = i;
        if ((prev_off == UINT32_MAX || rec.code_offset > prev_off) && prim_idx != prev_prim) {
            (void)pc_locs.push_back(pc_loc{rec.code_offset, prim_idx});
            prev_off  = rec.code_offset;
            prev_prim = prim_idx;
        }
    }

    uint16_t prologue_bytes = 0u, epilogue_bytes = 0u;
    uint32_t epilogue_offset = csz;
    if (last_body_idx != SIZE_MAX) {
        prologue_bytes = static_cast<uint16_t>(std::min<uint32_t>(first_body_off, UINT16_MAX));
        if (last_body_idx + 1u < art.pc_marks.size()) {
            const uint32_t next_off = art.pc_marks[last_body_idx + 1u].code_offset;
            if (next_off >= prologue_bytes && next_off <= csz) epilogue_offset = next_off;
        }
        if (art.hot_code_bytes > epilogue_offset && epilogue_offset <= csz) {
            const uint32_t hot_tail = std::min<uint32_t>(art.hot_code_bytes, csz) - epilogue_offset;
            epilogue_bytes = static_cast<uint16_t>(std::min<uint32_t>(hot_tail, UINT16_MAX));
        }
    }

    compile_metrics m{};
    if (out_metrics != nullptr) m = *out_metrics;
    const uint64_t dt = substrate::clock_monotonic_ns() - t0;
    m.compile_ns      = static_cast<uint32_t>(std::min<uint64_t>(dt, UINT32_MAX));
    if (m.prim_nodes_final == 0u) {
        size_t inst_sum = 0u;
        for (const auto& blk : opt_g.blocks) inst_sum += blk.insts.size;
        m.prim_nodes_final = static_cast<uint16_t>(std::min<size_t>(inst_sum, UINT16_MAX));
    }
    const uint32_t hot_b = std::min<uint32_t>(art.hot_code_bytes, csz);
    m.hot_code_bytes     = static_cast<uint16_t>(std::min<uint32_t>(hot_b, UINT16_MAX));
    m.cold_code_bytes    = static_cast<uint16_t>(std::min<uint32_t>(csz - hot_b, UINT16_MAX));
    m.frame_bytes        = prog.scratch_bytes() + art.spill_bytes;
    m.pc_loc_count       = static_cast<uint16_t>(std::min<size_t>(pc_locs.size(), UINT16_MAX));
    m.spilled_vregs      = art.spilled_vregs;
    m.cutpoint_count = static_cast<uint16_t>(std::min<size_t>(opt_g.cutpoints.size(), UINT16_MAX));
    if (out_metrics != nullptr) *out_metrics = m;
    if (arch != substrate::host_arch()) return nullptr;

    substrate::code_entry_spec spec{
        .artifact        = &art,
        .symbol_name     = cfg.qualname,
        .inspect         = out_inspect,
        .filename        = cfg.filename,
        .pc_locs         = pc_locs.span(),
        .prim_locs       = opt_g.locs.span(),
        .epilogue_offset = epilogue_offset,
        .prologue_bytes  = prologue_bytes,
        .epilogue_bytes  = epilogue_bytes,
    };
    substrate::compiled_unit* unit
        = substrate::acquire_compiled_unit(std::span<const substrate::code_entry_spec>(&spec, 1u));
    if (unit != nullptr) unit->metrics = m;
    return unit;
}

}   // namespace v16::prim
