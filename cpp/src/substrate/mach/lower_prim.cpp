// SPDX-License-Identifier: MIT
#include "substrate/prim/lower.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include "substrate/mach_ir.hpp"
#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"
#include "substrate/runtime/code_pool.hpp"

namespace v16::prim {

static_assert(offsetof(prim_call_out, status) == 0, "status must sit at byte 0");
static_assert(offsetof(prim_call_out, cutpoint_id) == 4, "cutpoint_id must sit at byte 4");
static_assert(offsetof(prim_call_out, fault_kind) == 6, "fault_kind must sit at byte 6");

namespace {

using namespace substrate;

uint64_t V16_PRESERVE_MOST shr_u64_leaf(uint64_t a, uint64_t b) noexcept {
    return b < 64u ? (a >> b) : 0ULL;
}
int64_t V16_PRESERVE_MOST floor_div_i64_leaf(int64_t a, int64_t b) noexcept {
    return b ? floordiv_i64_nonzero(a, b) : 0;
}
int64_t V16_PRESERVE_MOST floor_mod_i64_leaf(int64_t a, int64_t b) noexcept {
    return b ? mod_i64_nonzero(a, b) : 0;
}
uint64_t V16_PRESERVE_MOST div_u64_leaf(uint64_t a, uint64_t b) noexcept { return b ? a / b : 0; }
uint64_t V16_PRESERVE_MOST mod_u64_leaf(uint64_t a, uint64_t b) noexcept { return b ? a % b : 0; }
double floor_div_f64_leaf(double x, double y) noexcept { return floordiv_f64_nonzero(x, y); }
double floor_mod_f64_leaf(double x, double y) noexcept { return mod_f64_nonzero(x, y); }
double cvt_u64_to_f64_leaf(uint64_t x) noexcept { return static_cast<double>(x); }

[[nodiscard]] constexpr bool is_uint_rep(val_rep r) noexcept {
    return r == val_rep::bool_ || r == val_rep::u8 || r == val_rep::u16 || r == val_rep::u32
           || r == val_rep::u64;
}
[[nodiscard]] constexpr bool is_int_or_bool_rep(val_rep r) noexcept {
    return is_signed_int_rep(r) || is_uint_rep(r);
}
[[nodiscard]] constexpr uint8_t rep_bytes(val_rep r) noexcept {
    if (r == val_rep::bool_ || r == val_rep::i8 || r == val_rep::u8) return 1u;
    if (r == val_rep::i16 || r == val_rep::u16) return 2u;
    return (r == val_rep::i32 || r == val_rep::u32 || r == val_rep::f32) ? 4u : 8u;
}
[[nodiscard]] constexpr uint32_t rep_bits(val_rep r) noexcept {
    return r == val_rep::bool_ ? 1u : uint32_t(rep_bytes(r)) * 8u;
}
[[nodiscard]] constexpr int64_t signed_rep_min(val_rep r) noexcept {
    return r == val_rep::i8 ?
               INT8_MIN :
               (r == val_rep::i16 ? INT16_MIN : (r == val_rep::i32 ? INT32_MIN : INT64_MIN));
}
template<typename Fn>
[[nodiscard]] uint64_t fn_u64(Fn* fn) noexcept {
    return reinterpret_cast<uint64_t>(fn);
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
    uint16_t cold_lbl = 0, ok_lbl = 0, boxed_lbl = 0, exc_lbl = 0;
    uint16_t st_vreg = kInvalidVReg, out_ptr = kInvalidVReg;
    uint32_t call_id = 0, arg_off = 0;
    uint16_t arg_cnt  = 0;
    bool     relay_fn = false;
};
struct hot_edge_move {
    uint16_t edge_lbl = 0, dst_lbl = 0;
    uint32_t pred_bb = 0, target_bb = 0;
    uint8_t  arm  = 0;
    uint16_t sid  = 0;
    uint32_t line = 0;
};
struct idx_addr {
    uint16_t addr = kInvalidVReg;
    int32_t  off  = 0;
    uint8_t  ew   = 0;
    bool     ok   = false;
};

struct lower_ctx {
    using u16_list = std::initializer_list<uint16_t>;
    const prim_graph&           g;
    const lower_env&            env;
    const lower_config&         cfg;
    MachProgram&                p;
    compile_arena&              arena;
    arena_vec<uint16_t>         vregs, bb_lbls;
    cfg_dom_tree                dom;
    arena_vec<uint32_t>         def_bb, def_step;
    arena_vec<deopt_site>       deopt_sites;
    arena_vec<cold_decref_site> decref_sites;
    arena_vec<cold_call_site>   call_sites;
    arena_vec<hot_edge_move>    edge_moves;
    uint16_t        out_ptr_vreg = kInvalidVReg, detached_lbl = 0xFFFFu, oom_abort_lbl = 0xFFFFu;
    uint32_t        cur_step = 0, max_args = 0, cur_bb = 0;
    FrameSlot       scratch_8b{}, err_i32_slot{}, helper_args_slot{}, call_out_slot{};
    FrameSlot       host_res_slot{}, out_ptr_home_slot{};
    host_res_layout res_layout{};
    bool            use_pmost = false;
    const char*     err       = nullptr;

    lower_ctx(
        const prim_graph& gr, const lower_env& e, const lower_config& c, MachProgram& prog
    ) noexcept :
        g(gr), env(e), cfg(c), p(prog), arena(prog.arena()), vregs(arena), bb_lbls(arena),
        dom(arena), def_bb(arena), def_step(arena), deopt_sites(arena), decref_sites(arena),
        call_sites(arena), edge_moves(arena),
        use_pmost(c.allow_pmost_abi && host_supports_pmost()) {}

    [[nodiscard]] bool fail(const char* msg) noexcept { return err ? false : (err = msg, false); }
    [[nodiscard]] int64_t ctx_i64() const noexcept {
        return int64_t(reinterpret_cast<uintptr_t>(env.deopt_ctx));
    }
    uint16_t cond_neg(uint16_t v, uint16_t c) noexcept {
        return p.emit_sel(false, p.def_mi(MachOp::NegI64, false, v), v, c);
    }

    uint16_t canon_int(uint16_t v, val_rep r) noexcept {
        switch (r) {
        case val_rep::bool_: return p.and_imm(v, 1);
        case val_rep::u8: return p.and_imm(v, 0xFF);
        case val_rep::u16: return p.and_imm(v, 0xFFFF);
        case val_rep::u32: return p.sh_imm(ShiftKind::ShrU, p.sh_imm(ShiftKind::Shl, v, 32), 32);
        case val_rep::i8:
        case val_rep::i16:
        case val_rep::i32: {
            const auto sh = static_cast<int32_t>(64u - rep_bits(r));
            return p.sh_imm(ShiftKind::Sar, p.sh_imm(ShiftKind::Shl, v, sh), sh);
        }
        default: return v;
        }
    }

    FrameSlot ensure_slot(FrameSlot& s, uint32_t bytes = 8u) noexcept {
        if (!s.valid()) s = p.alloc_slot(bytes, 8u);
        return s;
    }
    FrameSlot ensure_call_out() noexcept {
        return ensure_slot(call_out_slot, uint32_t(sizeof(prim_call_out)));
    }
    uint16_t ensure_oom_lbl() noexcept {
        if (oom_abort_lbl == 0xFFFFu) oom_abort_lbl = p.new_label();
        return oom_abort_lbl;
    }
    uint16_t req_deopt(uint16_t cp_id, uint16_t fault = V16_FAULT_NONE) noexcept {
        const uint16_t lbl = p.new_label();
        return (void)deopt_sites.push_back({lbl, fault, cur_bb, cur_step, cp_id}), lbl;
    }
    void record_def(uint32_t id, uint16_t vr) noexcept {
        vregs[id] = vr, def_bb[id] = cur_bb, def_step[id] = ++cur_step;
    }
    void pre_store_fence(const prim_node& n) noexcept {
        const mem_order mo = node_mem_order(n);
        if (mo == mem_order::release || mo == mem_order::volatile_locked)
            p.emit_fence(uint8_t(mem_order::release));
    }
    void post_mem_fence(const prim_node& n, bool is_load) noexcept {
        const mem_order mo = node_mem_order(n);
        if (mo == mem_order::volatile_locked || (is_load && mo == mem_order::acquire))
            p.emit_fence(uint8_t(mo));
    }

    uint16_t emit_const_call(
        MachOp                    op,
        uint64_t                  fn,
        const char*               sym,
        std::span<const uint16_t> args,
        bool                      has_dst,
        bool                      pmost = false,
        bool                      cold  = false
    ) noexcept {
        const uint16_t d = has_dst ? p.new_vreg(op == MachOp::CallConstPtrF64) : kInvalidVReg;
        MachInst       mi{};
        mi.op = op, mi.is_cold_call = uint8_t{cold}, mi.is_pmost_call = uint8_t{pmost};
        mi.num_call_args = uint8_t(args.size()), mi.dst = d,
        mi.const_idx    = p.add_const_u64(fn, sym);
        mi.call_arg_off = args.empty() ? uint16_t{0} : p.push_call_args(args);
        mi.ssa_id = p.cur_sid(), mi.py_line = p.cur_line();
        return p.emit(mi), d;
    }
    uint16_t call_i_raw(
        uint64_t fn, u16_list a, bool dst = true, bool pm = false, bool cd = false
    ) noexcept {
        return emit_const_call(
            MachOp::CallConstPtrI64, fn, "fn_i64", {a.begin(), a.size()}, dst, pm, cd
        );
    }
    template<typename Fn>
    uint16_t call_i(Fn* fn, u16_list a, bool pm = false, bool cd = false) noexcept {
        return call_i_raw(fn_u64(fn), a, true, pm, cd);
    }
    template<typename Fn>
    void call_v(Fn* fn, u16_list a, bool pm = false, bool cd = false) noexcept {
        (void)call_i_raw(fn_u64(fn), a, false, pm, cd);
    }
    uint16_t call_f_raw(uint64_t fn, u16_list a, bool cd = false) noexcept {
        return emit_const_call(
            MachOp::CallConstPtrF64, fn, "fn_f64", {a.begin(), a.size()}, true, false, cd
        );
    }

    [[nodiscard]] const field_desc* lookup_field(uint16_t idx) noexcept {
        return idx < env.fields.size() ? &env.fields[idx] : (void(fail("FIELD_DESC_OOB")), nullptr);
    }

    uint16_t typed_load(uint16_t addr, int32_t off, val_rep rep, uint8_t bw = 0) noexcept {
        if (rep == val_rep::f64) return p.ld_f64(addr, off);
        if (rep == val_rep::f32)
            return p.def_mi(MachOp::LoadF32AsF64, true, addr, kInvalidVReg, off);
        const uint8_t w  = bw ? bw : rep_bytes(rep);
        const bool    sg = is_signed_int_rep(rep);
        MachOp        op = MachOp::LoadI64;
        if (w == 1)
            op = sg ? MachOp::LoadS8 : MachOp::LoadU8;
        else if (w == 2)
            op = sg ? MachOp::LoadS16 : MachOp::LoadU16;
        else if (w == 4)
            op = sg ? MachOp::LoadS32 : MachOp::LoadU32;
        else if (w != 8)
            return void(fail("INVALID_FIELD_BYTE_WIDTH")), kInvalidVReg;
        const uint16_t d = p.def_mi(op, false, addr, kInvalidVReg, off);
        return rep == val_rep::bool_ ? p.and_imm(d, 1) : d;
    }

    bool typed_store(
        uint16_t addr, int32_t off, uint16_t vr, val_rep rep, uint8_t bw = 0
    ) noexcept {
        if (rep == val_rep::f64) return p.st_f64(addr, off, vr), true;
        if (rep == val_rep::f32)
            return p.emit_mi(MachOp::StoreF64AsF32, kInvalidVReg, addr, vr, off), true;
        const uint8_t w  = bw ? bw : rep_bytes(rep);
        MachOp        op = MachOp::StoreI64;
        if (w == 1)
            op = MachOp::StoreU8;
        else if (w == 2)
            op = MachOp::StoreI16;
        else if (w == 4)
            op = MachOp::StoreI32;
        else if (w != 8)
            return fail("INVALID_FIELD_BYTE_WIDTH");
        return p.emit_mi(op, kInvalidVReg, addr, vr, off), true;
    }

    uint16_t scratch_cast(uint16_t sv, val_rep sr, val_rep lr, uint8_t bw) noexcept {
        const uint16_t sp = p.slot_addr(ensure_slot(scratch_8b));
        return (void)typed_store(sp, 0, sv, sr, bw), typed_load(sp, 0, lr, bw);
    }
    uint16_t checked_narrow(uint16_t sv, bool non_neg, val_rep dr, uint16_t cold) noexcept {
        if (non_neg) p.br_cmp_imm(CondCode::Lt, sv, 0, cold);
        const uint16_t nv = canon_int(sv, dr);
        return p.br_cmp(CondCode::Ne, sv, nv, cold), nv;
    }
    void record_raw_ret(uint32_t id, val_rep rep, uint16_t raw) noexcept {
        if (rep == val_rep::void_) return;
        if (!is_fp_rep(rep)) return record_def(id, canon_int(raw, rep));
        const uint16_t sp = p.slot_addr(ensure_slot(scratch_8b));
        p.st_i64(sp, 0, raw), record_def(id, p.ld_f64(sp, 0));
    }
    void trap_min(uint16_t v, val_rep r, uint16_t cold) noexcept {
        p.br_cmp(CondCode::Eq, v, p.imm_i64(signed_rep_min(r)), cold);
    }
    uint16_t scale_idx(uint16_t base, uint16_t idx, uint8_t ew) noexcept {
        if (ew != 1u && ew != 2u && ew != 4u && ew != 8u)
            return void(fail("INVALID_INDEX_ELEM_WIDTH")), kInvalidVReg;
        const auto sh = static_cast<int32_t>(std::countr_zero(ew));
        return p.bin_i64(MachOp::AddI64, base, sh > 0 ? p.sh_imm(ShiftKind::Shl, idx, sh) : idx);
    }
    idx_addr resolve_idx(const prim_node& n, uint32_t idx_id, val_rep rep) noexcept {
        const field_desc* fd = lookup_field(n.aux_id);
        if (!fd) return {};
        const uint8_t ew = fd->byte_width ? fd->byte_width : rep_bytes(rep);
        return {scale_idx(vregs[n.lhs], vregs[idx_id], ew), fd->byte_offset, ew, err == nullptr};
    }
    uint16_t spill_args(std::span<const uint32_t> ids) noexcept {
        if (ids.empty()) return p.imm_i64(0);
        const uint16_t ptr = p.slot_addr(helper_args_slot);
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint32_t aid = ids[i];
            if (is_fp_rep(g.nodes[aid].rep))
                p.st_f64(ptr, int32_t(i * 8u), vregs[aid]);
            else
                p.st_i64(ptr, int32_t(i * 8u), vregs[aid]);
        }
        return ptr;
    }

    bool emit_rc_op(bool retain, uint16_t obj_v) noexcept {
        const uint16_t done = p.new_label();
        p.br_z(obj_v, done);
        const bool gil_fast = env.rc.is_free_threaded == 0u
                              && env.rc.inline_binding == V16_BIND_INLINE_OFFSET
                              && env.rc.refcnt_width == 8u && env.rc.immortal_bit_check != 0u;
        if (gil_fast && (retain || env.rc.decref_cabi)) {
            const uint16_t lo   = typed_load(obj_v, env.rc.refcnt_offset, val_rep::u32, 4u);
            const uint16_t mask = p.imm_i64(int64_t(uint64_t(env.rc.immortal_bit_check)));
            p.br_nz(p.bin_i64(MachOp::AndI64, lo, mask), done);
            const uint16_t rc = p.ld_i64(obj_v, env.rc.refcnt_offset);
            if (!retain) {
                const uint16_t cold = p.new_label();
                (void)decref_sites.push_back({cold, done, obj_v});
                p.br_cmp_imm(CondCode::Le, rc, 1, cold);
            }
            p.st_i64(obj_v, env.rc.refcnt_offset, p.add_imm(rc, retain ? 1 : -1));
        } else if (retain) {
            const bool pm = use_pmost && env.rc.incref_pmost != nullptr;
            const auto fn = pm ? fn_u64(env.rc.incref_pmost) : fn_u64(env.rc.incref_cabi);
            if (!fn) return fail("MISSING_RC_INCREF_FN");
            (void)call_i_raw(fn, {obj_v}, false, pm, false);
        } else if (use_pmost && env.rc.decref_pmost && env.rc.decref_cabi) {
            const uint16_t cold = p.new_label();
            (void)decref_sites.push_back({cold, done, obj_v});
            p.br_nz(call_i(env.rc.decref_pmost, {obj_v}, true), cold);
        } else if (env.rc.decref_cabi) {
            call_v(env.rc.decref_cabi, {obj_v});
        } else {
            return fail("MISSING_RC_DECREF_FN");
        }
        return p.mark(done), true;
    }

    bool unpack_extra1(const prim_node& n, const char* msg, uint32_t& out_id) noexcept {
        out_id = n.rhs;
        if (n.extra_u16 == 0u) return true;
        const auto ex = g.extra_args_of(n);
        return !ex.empty() ? (out_id = ex[0], true) : fail(msg);
    }

    void emit_edge_copies(uint32_t pred, uint32_t dst_bb, uint8_t arm) noexcept {
        const auto   params = g.blocks[dst_bb].params.span(), args = g.edge_args(pred, arm);
        const size_t n = std::min(params.size(), args.size());
        if (n == 0u) return;
        uint16_t stk[32], *tmps = stk;
        if (n > 32u) {
            auto buf = arena.alloc_array<uint16_t>(n);
            if (buf.empty()) return;
            tmps = buf.data();
        }
        for (size_t i = 0; i < n; ++i) {
            const uint16_t s = vregs[args[i]], d = vregs[params[i]];
            if (s == d || s == kInvalidVReg || d == kInvalidVReg) {
                tmps[i] = kInvalidVReg;
                continue;
            }
            const bool fp = p.vreg_bank(d) == VRegBank::Fpr64;
            p.mov_v(fp, tmps[i] = p.new_vreg(fp), s);
        }
        for (size_t i = 0; i < n; ++i)
            if (tmps[i] != kInvalidVReg)
                p.mov_v(
                    p.vreg_bank(vregs[params[i]]) == VRegBank::Fpr64, vregs[params[i]], tmps[i]
                );
    }

    uint16_t checked_unbox_call(bool fp, uint64_t fn, uint16_t obj_v, uint16_t cold) noexcept {
        const uint16_t ok_ptr = p.slot_addr(ensure_slot(err_i32_slot));
        (void)typed_store(ok_ptr, 0, p.imm_i64(0), val_rep::i32, 4u);
        const uint16_t v = fp ? call_f_raw(fn, {obj_v, ok_ptr}) : call_i_raw(fn, {obj_v, ok_ptr});
        return p.br_z(typed_load(ok_ptr, 0, val_rep::i32, 4u), cold), v;
    }

    bool lower_unbox(uint32_t id, const prim_node& n) noexcept {
        const uint16_t obj_v = vregs[n.lhs], cold = req_deopt(n.aux_id);
        p.br_z(obj_v, cold);
        if (is_fp_rep(n.rep)) {
            if (!env.unbox_f64_fn) return fail("MISSING_UNBOX_F64_FN");
            return record_def(id, checked_unbox_call(true, fn_u64(env.unbox_f64_fn), obj_v, cold)),
                   true;
        }
        if (!is_int_or_bool_rep(n.rep)) return fail("UNSUPPORTED_UNBOX_REP");
        if (!env.int_layout.enabled && !env.unbox_int_fn) return fail("MISSING_UNBOX_INT_FN");

        uint16_t       res  = p.new_vreg(false);
        const uint16_t done = p.new_label(), slow = env.unbox_int_fn ? p.new_label() : cold;
        if (env.int_layout.enabled) {
            const auto&    il   = env.int_layout;
            const uint16_t zlbl = p.new_label(), slbl = p.new_label();
            const uint16_t tag = p.ld_i64(obj_v, il.lv_tag_offset);
            const uint16_t cnt = p.sh_imm(ShiftKind::ShrU, tag, il.non_size_bits);
            p.br_z(cnt, zlbl), p.br_cmp_imm(CondCode::Ugt, cnt, 2, slow);

            const uint16_t mag = p.new_vreg(false);
            const uint16_t d0  = typed_load(obj_v, il.ob_digit0_offset, val_rep::u32, 4u);
            p.mov_v(false, mag, d0), p.br_cmp_imm(CondCode::Eq, cnt, 1, slbl);
            const uint16_t d1 = typed_load(obj_v, il.ob_digit0_offset + 4, val_rep::u32, 4u);
            p.mov_v(
                false,
                mag,
                p.bin_i64(MachOp::OrI64, d0, p.sh_imm(ShiftKind::Shl, d1, il.digit_shift))
            );

            p.mark(slbl);
            const uint16_t sign = p.and_imm(tag, il.sign_mask);
            if (is_uint_rep(n.rep))
                p.br_cmp_imm(CondCode::Eq, sign, 2, cold), p.mov_v(false, res, mag);
            else
                p.mov_v(
                    false, res, cond_neg(mag, p.emit_cmp(false, CondCode::Eq, sign, p.imm_i64(2)))
                );
            p.jmp(done), p.mark(zlbl), p.mov_v(false, res, p.imm_i64(0)), p.jmp(done);
        }
        if (env.unbox_int_fn) {
            p.mark(slow);
            const uint16_t hv = checked_unbox_call(false, fn_u64(env.unbox_int_fn), obj_v, cold);
            if (n.rep == val_rep::u64) p.br_cmp_imm(CondCode::Lt, hv, 0, cold);
            p.mov_v(false, res, hv), p.jmp(done);
        }
        p.mark(done);
        if (rep_bits(n.rep) < 64u) res = checked_narrow(res, is_uint_rep(n.rep), n.rep, cold);
        return record_def(id, res), true;
    }

    bool lower_unary(uint32_t id, const prim_node& n) noexcept {
        const auto     k   = static_cast<unary_kind>(n.subop);
        const auto     pol = static_cast<ovf_policy>(n.policy);
        const uint16_t xv  = vregs[n.lhs];
        if (is_fp_rep(n.rep)) {
            MachOp mop = MachOp::NegF64;
            if (k == unary_kind::abs)
                mop = MachOp::AbsF64;
            else if (k == unary_kind::sqrt) {
                if (pol != ovf_policy::wrap)
                    p.br_fcmp(CondCode::Lt, xv, p.imm_f64(0.0), req_deopt(n.aux_id));
                mop = MachOp::SqrtF64;
            } else if (k != unary_kind::neg)
                return fail("INVALID_FP_UNARY");
            return record_def(id, p.def_mi(mop, true, xv)), true;
        }
        if (k == unary_kind::neg) {
            if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep)) {
                const uint16_t cold = req_deopt(n.aux_id);
                if (n.rep == val_rep::i64)
                    return record_def(id, p.def_ovf(MachOp::SubI64Ovf, p.imm_i64(0), xv, cold)),
                           true;
                trap_min(xv, n.rep, cold);
            }
            return record_def(id, canon_int(p.def_mi(MachOp::NegI64, false, xv), n.rep)), true;
        }
        if (k == unary_kind::bit_not) {
            const uint16_t mask = p.imm_i64(n.rep == val_rep::bool_ ? 1 : -1);
            return record_def(id, canon_int(p.bin_i64(MachOp::XorI64, xv, mask), n.rep)), true;
        }
        if (k == unary_kind::abs) {
            if (is_uint_rep(n.rep)) return record_def(id, xv), true;
            if (pol == ovf_policy::deopt_on_ovf) trap_min(xv, n.rep, req_deopt(n.aux_id));
            return record_def(
                       id,
                       canon_int(
                           cond_neg(xv, p.emit_cmp(false, CondCode::Lt, xv, p.imm_i64(0))), n.rep
                       )
                   ),
                   true;
        }
        return fail("INVALID_INT_UNARY");
    }

    bool lower_binary(uint32_t id, const prim_node& n) noexcept {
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
                    p.br_fcmp(CondCode::Eq, rv, p.imm_f64(0.0), req_deopt(n.aux_id));
                mop = MachOp::DivF64;
            } else if (k != binary_kind::add)
                return fail("INVALID_FP_BINARY");
            return record_def(id, p.bin_f64(mop, lv, rv)), true;
        }
        switch (k) {
        case binary_kind::add:
        case binary_kind::sub:
        case binary_kind::mul:
        case binary_kind::bit_and:
        case binary_kind::bit_or:
        case binary_kind::bit_xor: {
            const bool arith
                = k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul;
            const bool trap = arith && pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep);
            if (trap && n.rep == val_rep::i64) {
                const MachOp mop
                    = k == binary_kind::add ?
                          MachOp::AddI64Ovf :
                          (k == binary_kind::sub ? MachOp::SubI64Ovf : MachOp::MulI64Ovf);
                return record_def(id, p.def_ovf(mop, lv, rv, req_deopt(n.aux_id))), true;
            }
            const MachOp   mop = k == binary_kind::add     ? MachOp::AddI64 :
                                 k == binary_kind::sub     ? MachOp::SubI64 :
                                 k == binary_kind::mul     ? MachOp::MulI64 :
                                 k == binary_kind::bit_and ? MachOp::AndI64 :
                                 k == binary_kind::bit_or  ? MachOp::OrI64 :
                                                             MachOp::XorI64;
            const uint16_t w = p.bin_i64(mop, lv, rv), nr = canon_int(w, n.rep);
            if (trap) p.br_cmp(CondCode::Ne, w, nr, req_deopt(n.aux_id));
            return record_def(id, nr), true;
        }
        case binary_kind::shl: {
            const uint16_t cold = pol != ovf_policy::wrap ? req_deopt(n.aux_id) : 0xFFFFu;
            if (pol != ovf_policy::wrap)
                p.br_cmp_imm(CondCode::Uge, rv, int32_t(rep_bits(n.rep)), cold);
            const uint16_t nr = canon_int(p.bin_i64(MachOp::ShlI64, lv, rv), n.rep);
            if (pol == ovf_policy::deopt_on_ovf && is_signed_int_rep(n.rep))
                p.br_cmp(CondCode::Ne, p.bin_i64(MachOp::SarI64, nr, rv), lv, cold);
            return record_def(id, nr), true;
        }
        case binary_kind::shr:
            if (pol != ovf_policy::wrap)
                p.br_cmp_imm(CondCode::Uge, rv, int32_t(rep_bits(n.rep)), req_deopt(n.aux_id));
            if (n.rep == val_rep::u64)
                return record_def(id, call_i(&shr_u64_leaf, {lv, rv}, use_pmost)), true;
            return record_def(id, canon_int(p.bin_i64(MachOp::SarI64, lv, rv), n.rep)), true;
        default: return fail("INVALID_INT_BINARY");
        }
    }

    bool lower_cast(uint32_t id, const prim_node& n) noexcept {
        const auto     k  = static_cast<cast_kind>(n.subop);
        const auto     sr = static_cast<val_rep>(n.policy);
        const uint16_t sv = vregs[n.lhs];
        uint16_t       vr = kInvalidVReg;
        switch (k) {
        case cast_kind::widen_exact:
            vr = is_fp_rep(n.rep) ? (is_fp_rep(sr) ? sv : p.def_mi(MachOp::CvtI64ToF64, true, sv)) :
                                    canon_int(sv, n.rep);
            break;
        case cast_kind::int_to_float_ieee:
            if (!is_fp_rep(n.rep)) return fail("INVALID_INT_TO_FLOAT_DST");
            vr = sr == val_rep::u64 ? call_f_raw(fn_u64(&cvt_u64_to_f64_leaf), {sv}) :
                                      p.def_mi(MachOp::CvtI64ToF64, true, sv);
            break;
        case cast_kind::narrow_checked:
            if (is_fp_rep(n.rep) && is_fp_rep(sr))
                vr = scratch_cast(sv, val_rep::f32, val_rep::f32, 4u);
            else {
                const bool chk = (is_signed_int_rep(sr) && is_uint_rep(n.rep))
                                 || (sr == val_rep::u64 && is_signed_int_rep(n.rep));
                vr             = checked_narrow(sv, chk, n.rep, req_deopt(n.aux_id));
            }
            break;
        case cast_kind::bitcast:
            if (is_fp_rep(sr) && !is_fp_rep(n.rep))
                vr = sr == val_rep::f64 ?
                         canon_int(p.def_mi(MachOp::BitcastF64ToI64, false, sv), n.rep) :
                         scratch_cast(sv, val_rep::f32, n.rep, 4u);
            else if (!is_fp_rep(sr) && is_fp_rep(n.rep))
                vr = scratch_cast(sv, sr, n.rep, n.rep == val_rep::f32 ? 4u : 8u);
            else
                vr = is_fp_rep(n.rep) ? sv : canon_int(sv, n.rep);
            break;
        default: return fail("INVALID_CAST_KIND");
        }
        return record_def(id, vr), true;
    }

    bool lower_call_direct(uint32_t id, const prim_node& n) noexcept {
        const auto args = g.extra_args_of(n);
        const bool has_direct
            = n.lhs < env.direct_callees.size()
              && (env.direct_callees[n.lhs].kind == direct_callee_kind::self_recurse
                  || env.direct_callees[n.lhs].entry_pc != 0ULL);
        if (!has_direct && !env.direct_call_fn) return fail("MISSING_DIRECT_CALL_FN");

        const uint16_t out_ptr = p.slot_addr(ensure_call_out());
        const uint16_t b_lbl   = req_deopt(n.aux_id, V16_FAULT_NONE);
        const uint16_t e_lbl   = req_deopt(n.aux_id, V16_FAULT_CALLEE_EXC);
        const uint16_t c_lbl = p.new_label(), ok_lbl = p.new_label();
        uint16_t       st_vr = kInvalidVReg;
        uint8_t        ret_n = 1u;
        bool           relay = false;

        if (has_direct) {
            const auto& dc = env.direct_callees[n.lhs];
            if (dc.check_sig) {
                bool bad = dc.arity > K_MAX_DIRECT_ARITY || dc.ret_count > K_MAX_DIRECT_RETS
                           || args.size() != dc.arity;
                if (!bad) {
                    for (size_t i = 0; i < args.size(); ++i) {
                        const val_rep r = g.nodes[args[i]].rep;
                        bad |= r != dc.param_reps[i] || r == val_rep::void_
                               || r == val_rep::exact_acc;
                    }
                    const auto sig = compute_sig_key({dc.param_reps, dc.arity}, dc.call_flags);
                    bad |= sig.arity != dc.expected_sig.arity
                           || sig.call_flags != dc.expected_sig.call_flags
                           || sig.overflow_hash != dc.expected_sig.overflow_hash
                           || sig.first8_reps != dc.expected_sig.first8_reps;
                    const val_rep rr = (dc.ret_count > 1u || dc.ret_count == 0u) ?
                                           val_rep::obj_ref :
                                           dc.ret_reps[0];
                    bad |= n.rep != rr;
                }
                if (bad) return fail("DIRECT_CALLEE_SIG_MISMATCH");
            }
            if (args.size() != dc.arity || args.size() + 1u > kMaxCallArgs)
                return fail("DIRECT_CALLEE_ARITY_MISMATCH");
            uint16_t cargs[kMaxCallArgs]{};
            for (size_t i = 0; i < args.size(); ++i) cargs[i] = vregs[args[i]];
            cargs[args.size()] = out_ptr;
            const std::span<const uint16_t> sp{cargs, args.size() + 1u};

            if (dc.kind == direct_callee_kind::direct_entry) {
                st_vr = emit_const_call(
                    MachOp::CallConstPtrI64, dc.entry_pc, "direct_callee", sp, true
                );
            } else if (dc.kind == direct_callee_kind::self_recurse) {
                st_vr = p.new_vreg(false);
                MachInst mi{};
                mi.op = MachOp::CallSelfI64, mi.num_call_args = uint8_t(sp.size()), mi.dst = st_vr;
                mi.call_arg_off = p.push_call_args(sp), mi.ssa_id = p.cur_sid(),
                mi.py_line = p.cur_line();
                p.emit(mi);
            } else {
                const uint16_t fn_pc
                    = p.ld_i64(p.ld_cp(p.add_const_u64(dc.entry_pc, "direct_sig_slot")), 0);
                p.emit_fence(1u);
                st_vr = p.new_vreg(false);
                p.mov_v(false, st_vr, p.imm_i64(V16_STATUS_DETACHED)), p.br_z(fn_pc, c_lbl);
                const uint16_t cst = p.new_vreg(false);
                MachInst       mi{};
                mi.op = MachOp::CallIndirectI64, mi.num_call_args = uint8_t(sp.size());
                mi.dst = cst, mi.lhs = fn_pc, mi.call_arg_off = p.push_call_args(sp);
                mi.ssa_id = p.cur_sid(), mi.py_line = p.cur_line();
                p.emit(mi), p.mov_v(false, st_vr, cst), p.br_nz(st_vr, c_lbl);
            }
            ret_n = dc.ret_count, relay = env.direct_call_fn != nullptr;
        } else {
            const uint16_t ap = spill_args(args), cid = p.imm_i64(int64_t(n.lhs));
            const uint16_t ac = p.imm_i64(int64_t(args.size())), cv = p.imm_i64(ctx_i64());
            st_vr = call_i(env.direct_call_fn, {cid, ap, ac, out_ptr, cv});
        }

        const cold_call_site cs{
            c_lbl, ok_lbl, b_lbl, e_lbl, st_vr, out_ptr, n.lhs, n.rhs, n.extra_u16, relay
        };
        if (!call_sites.push_back(cs)) return fail("COMPILE_ARENA_OOM");
        p.br_nz(st_vr, c_lbl), p.mark(ok_lbl);
        constexpr auto roff = int32_t(offsetof(prim_call_out, rets));
        if (n.rep != val_rep::void_) {
            if (ret_n > 1u && n.rep == val_rep::obj_ref)
                record_def(id, p.add_imm(out_ptr, roff));
            else {
                const uint16_t rv = typed_load(out_ptr, roff, n.rep, rep_bytes(n.rep));
                if (err) return false;
                record_def(id, rv);
            }
        }
        return true;
    }

    bool lower_node(uint32_t bb_id, uint32_t id) noexcept {
        const prim_node& n = g.nodes[id];
        cur_bb             = bb_id;
        const uint16_t sid = id < 0xFFFEu ? uint16_t(id + 1u) : 0xFFFFu;
        const uint32_t ln  = (id < g.locs.size() && g.locs[id].py_lineno >= 0) ?
                                 uint32_t(g.locs[id].py_lineno) :
                                 0u;
        p.set_loc(ln, sid);
        if (n.rep == val_rep::exact_acc) return fail("UNSUPPORTED_EXACT_ACC_IN_MACH");

        switch (static_cast<prim_op>(n.op)) {
        case prim_op::constant: {
            if (const_kind(n.subop) == const_kind::block_param) return true;
            if (n.lhs >= g.consts.size()) return fail("CONST_INDEX_OOB");
            const val_slot& s  = g.consts[n.lhs];
            uint16_t        vr = 0;
            if (n.rep == val_rep::f64)
                vr = p.imm_f64(s.f64);
            else if (n.rep == val_rep::f32)
                vr = p.imm_f64(std::bit_cast<float>(uint32_t(s.u64)));
            else if (n.rep == val_rep::bool_)
                vr = p.imm_i64((s.u64 & 1ULL) ? 1 : 0);
            else
                vr = canon_int(p.imm_i64(is_signed_int_rep(n.rep) ? s.i64 : int64_t(s.u64)), n.rep);
            return record_def(id, vr), true;
        }
        case prim_op::unary: return lower_unary(id, n);
        case prim_op::binary: return lower_binary(id, n);
        case prim_op::divmod_floor: {
            const bool     div = divmod_kind(n.subop) == divmod_kind::floor_div;
            const uint16_t lv = vregs[n.lhs], rv = vregs[n.rhs], cold = req_deopt(n.aux_id);
            if (is_fp_rep(n.rep)) {
                p.br_fcmp(CondCode::Eq, rv, p.imm_f64(0.0), cold);
                const uint64_t fn = div ? fn_u64(&floor_div_f64_leaf) : fn_u64(&floor_mod_f64_leaf);
                return record_def(id, call_f_raw(fn, {lv, rv})), true;
            }
            p.br_z(rv, cold);
            uint64_t fn = div ? fn_u64(&div_u64_leaf) : fn_u64(&mod_u64_leaf);
            if (is_signed_int_rep(n.rep)) {
                const uint16_t ok = p.new_label();
                p.br_cmp_imm(CondCode::Ne, rv, -1, ok), trap_min(lv, n.rep, cold), p.mark(ok);
                fn = div ? fn_u64(&floor_div_i64_leaf) : fn_u64(&floor_mod_i64_leaf);
            }
            return record_def(id, canon_int(call_i_raw(fn, {lv, rv}, true, use_pmost), n.rep)),
                   true;
        }
        case prim_op::compare: {
            const auto pred = static_cast<CondCode>(n.subop);
            const bool flt  = is_fp_rep(val_rep(n.policy));
            if (flt && uint8_t(pred) > uint8_t(CondCode::Ge)) return fail("INVALID_FP_CMP_PRED");
            return record_def(id, p.emit_cmp(flt, pred, vregs[n.lhs], vregs[n.rhs])), true;
        }
        case prim_op::select: {
            const uint32_t cid = unpack_node_aux_u32(n);
            if (cid >= vregs.size()) return fail("SELECT_COND_OOB");
            return record_def(
                       id, p.emit_sel(is_fp_rep(n.rep), vregs[n.lhs], vregs[n.rhs], vregs[cid])
                   ),
                   true;
        }
        case prim_op::cast: return lower_cast(id, n);
        case prim_op::unbox: return lower_unbox(id, n);
        case prim_op::box: {
            const bool     fp = is_fp_rep(val_rep(n.policy));
            const uint64_t fn = fp ? fn_u64(env.box_f64_fn) : fn_u64(env.box_int_fn);
            if (!fn) return fail(fp ? "MISSING_BOX_F64_FN" : "MISSING_BOX_INT_FN");
            const uint16_t a[1] = {vregs[n.lhs]};
            const MachOp   cop  = fp ? MachOp::CallConstPtrBoxF64 : MachOp::CallConstPtrI64;
            const uint16_t dst  = emit_const_call(cop, fn, "box", a, true);
            return p.br_z(dst, ensure_oom_lbl()), record_def(id, dst), true;
        }
        case prim_op::depend_watch: return true;
        case prim_op::guard_pred: return p.br_z(vregs[n.lhs], req_deopt(n.aux_id)), true;
        case prim_op::guard_epoch: {
            const field_desc* fd = lookup_field(n.extra_u16);
            if (!fd) return false;
            const uint16_t cur_ep
                = typed_load(vregs[n.lhs], fd->byte_offset, val_rep::u64, fd->byte_width);
            if (err) return false;
            uint16_t exp_v = kInvalidVReg;
            if (guard_epoch_has_ssa_rhs(n)) {
                if (n.rhs >= vregs.size() || vregs[n.rhs] == kInvalidVReg)
                    return fail("GUARD_EPOCH_RHS_UNDEF");
                exp_v = vregs[n.rhs];
            } else
                exp_v = p.imm_i64(int64_t(uint64_t(n.rhs)));
            return p.br_cmp(CondCode::Ne, cur_ep, exp_v, req_deopt(n.aux_id)), true;
        }
        case prim_op::load_field: {
            const field_desc* fd = lookup_field(n.aux_id);
            if (!fd) return false;
            const uint16_t vr = typed_load(vregs[n.lhs], fd->byte_offset, n.rep, fd->byte_width);
            return err ? false : (post_mem_fence(n, true), record_def(id, vr), true);
        }
        case prim_op::store_field: {
            const field_desc* fd  = lookup_field(n.aux_id);
            uint32_t          vid = 0u;
            if (!fd || !unpack_extra1(n, "STORE_FIELD_ARGS_OOB", vid)) return false;
            pre_store_fence(n);
            if (!typed_store(
                    vregs[n.lhs], fd->byte_offset, vregs[vid], g.nodes[vid].rep, fd->byte_width
                ))
                return false;
            return post_mem_fence(n, false), true;
        }
        case prim_op::load_indexed: {
            uint32_t idx_id = 0u;
            if (!unpack_extra1(n, "LOAD_INDEXED_ARGS_OOB", idx_id)) return false;
            const auto ia = resolve_idx(n, idx_id, n.rep);
            if (!ia.ok) return false;
            const uint16_t vr = typed_load(ia.addr, ia.off, n.rep, ia.ew);
            return err ? false : (post_mem_fence(n, true), record_def(id, vr), true);
        }
        case prim_op::store_indexed: {
            const auto ex = g.extra_args_of(n);
            if (ex.size() < 2u) return fail("STORE_INDEXED_ARGS_OOB");
            const val_rep vr = g.nodes[ex[1]].rep;
            const auto    ia = resolve_idx(n, ex[0], vr);
            if (!ia.ok) return false;
            pre_store_fence(n);
            return typed_store(ia.addr, ia.off, vregs[ex[1]], vr, ia.ew)
                   && (post_mem_fence(n, false), true);
        }
        case prim_op::alloc_virt: return record_def(id, p.imm_i64(0)), true;
        case prim_op::commit_virt: {
            if (!env.direct_call_fn) return fail("UNLOWERED_VIRTUAL_OBJECT");
            const auto     args = g.extra_args_of(n);
            const uint16_t ap = spill_args(args), op = p.slot_addr(ensure_call_out());
            const uint16_t cid = p.imm_i64(int64_t(0x80000000u | n.aux_id));
            const uint16_t st  = call_i(
                env.direct_call_fn,
                {cid, ap, p.imm_i64(int64_t(args.size())), op, p.imm_i64(ctx_i64())}
            );
            p.br_cmp_imm(CondCode::Ne, st, V16_STATUS_OK, ensure_oom_lbl());
            return record_def(id, p.ld_i64(op, int32_t(offsetof(prim_call_out, rets)))), true;
        }
        case prim_op::retain_ref:
            return emit_rc_op(true, vregs[n.lhs]) && (record_def(id, vregs[n.lhs]), true);
        case prim_op::release_ref: return emit_rc_op(false, vregs[n.lhs]);
        case prim_op::borrow_pin: return record_def(id, vregs[n.lhs]), true;
        case prim_op::critical_enter: {
            if (!env.cs_enter_slot_fn || env.cs_slot_bytes == 0u) return fail("MISSING_CS_HOOK");
            const uint16_t sm
                = p.slot_addr(host_res_slot, (uint32_t(n.aux_id) * env.cs_slot_bytes) / 8u);
            const uint16_t bv = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg) ?
                                    vregs[n.rhs] :
                                    p.imm_i64(0);
            call_v(env.cs_enter_slot_fn, {sm, vregs[n.lhs], bv, p.imm_i64(int64_t(n.aux_id))});
            return record_def(id, sm), true;
        }
        case prim_op::critical_exit:
            if (!env.cs_exit_slot_fn || env.cs_slot_bytes == 0u) return fail("MISSING_CS_HOOK");
            call_v(env.cs_exit_slot_fn, {vregs[n.lhs]});
            return true;
        case prim_op::region_branch: {
            const uint32_t t_bb = n.aux_id, f_bb = n.extra_u16;
            uint16_t       t_lbl = bb_lbls[t_bb];
            if (!g.blocks[t_bb].params.empty()) {
                t_lbl = p.new_label();
                (void)edge_moves.push_back({t_lbl, bb_lbls[t_bb], bb_id, t_bb, 0u, sid, ln});
            }
            p.br_nz(vregs[n.lhs], t_lbl), emit_edge_copies(bb_id, f_bb, 1u);
            return p.jmp(bb_lbls[f_bb]), true;
        }
        case prim_op::region_jump:
            if (n.aux_id == PRIM_RETURN_BB) {
                const auto rets = g.edge_args(bb_id, 0u);
                if (cfg.abi == entry_abi::c_scalar) {
                    if (rets.size() > 1u) return fail("MULTI_RETURN_REQUIRES_STATUS_OUT");
                    const uint16_t rv  = rets.empty() ? p.imm_i64(0) : vregs[rets[0]];
                    const MachOp   rop = (!rets.empty() && p.ret_kind == RetKind::F64) ?
                                             MachOp::RetF64 :
                                             MachOp::RetI64;
                    return p.emit_ret(rop, rv), true;
                }
                if (rets.size() > 4u) return fail("TUPLE_RETURN_ARITY_EXCEEDED");
                const uint16_t z = p.imm_i64(0);
                p.st_i64(out_ptr_vreg, 0, z), p.set_loc(0, 0);
                for (size_t j = 0; j < rets.size(); ++j) {
                    const uint32_t rid = rets[j];
                    const auto off = int32_t(offsetof(prim_call_out, rets) + j * sizeof(val_slot));
                    if (g.nodes[rid].rep == val_rep::f32) p.st_i64(out_ptr_vreg, off, p.imm_i64(0));
                    (void)typed_store(out_ptr_vreg, off, vregs[rid], g.nodes[rid].rep, 8u);
                }
                return p.emit_ret(MachOp::RetI64, z), true;
            }
            return emit_edge_copies(bb_id, n.aux_id, 0u), p.jmp(bb_lbls[n.aux_id]), true;
        case prim_op::call_direct: return lower_call_direct(id, n);
        case prim_op::call_frame_pure: {
            if (n.lhs >= g.consts.size()) return fail("PURE_CALL_CONST_OOB");
            const uint64_t fn = g.consts[n.lhs].u64;
            if (!fn) return fail("PURE_CALL_NULL_FN");
            const auto args = g.extra_args_of(n);
            if (args.size() > kMaxCallArgs) return fail("PURE_CALL_ARITY_OOB");
            uint16_t cargs[kMaxCallArgs]{};
            for (size_t i = 0; i < args.size(); ++i) cargs[i] = vregs[args[i]];
            const MachOp cop = is_fp_rep(n.rep) ? MachOp::CallConstPtrF64 : MachOp::CallConstPtrI64;
            uint16_t     dst = emit_const_call(
                cop, fn, "fn_pure", {cargs, args.size()}, n.rep != val_rep::void_
            );
            if (!is_fp_rep(n.rep) && n.rep != val_rep::void_) dst = canon_int(dst, n.rep);
            if (pure_call_eff(n.subop) != pure_call_eff::pure_total && n.rep == val_rep::obj_ref)
                p.br_z(dst, req_deopt(n.aux_id, V16_FAULT_CALLEE_EXC));
            if (n.rep != val_rep::void_) record_def(id, dst);
            return true;
        }
        case prim_op::safepoint_poll: {
            if (!env.eval_breaker_addr) return fail("MISSING_EVAL_BREAKER");
            const uint16_t ci  = p.add_const_u64(fn_u64(env.eval_breaker_addr), "eval_breaker");
            const uint16_t cur = p.ld_i64(p.ld_cp(ci), 0), cold = req_deopt(n.aux_id);
            if (env.clean_eval_breaker_addr) {
                const uint16_t bi = p.add_const_u64(
                    fn_u64(env.clean_eval_breaker_addr), "clean_eval_breaker"
                );
                p.br_cmp(CondCode::Ne, cur, p.ld_i64(p.ld_cp(bi), 0), cold);
            } else if (env.clean_eval_breaker == 0u) {
                p.br_nz(cur, cold);
            } else {
                p.br_cmp(CondCode::Ne, cur, p.imm_i64(int64_t(env.clean_eval_breaker)), cold);
            }
            return true;
        }
        case prim_op::deopt_continue: return p.jmp(req_deopt(n.aux_id, n.subop)), true;
        case prim_op::span_acquire: {
            if (!env.span_acquire_slot_fn || env.span_slot_bytes == 0u)
                return fail("MISSING_SPAN_HOOK");
            const uint16_t cold = req_deopt(n.aux_id, V16_FAULT_CALLEE_EXC);
            p.br_z(vregs[n.lhs], cold);
            const uint32_t boff = uint32_t(env.cs_slot_bytes) * res_layout.cs_slot_count
                                  + uint32_t(n.subop) * env.span_slot_bytes;
            const uint16_t sm = p.slot_addr(host_res_slot, boff / 8u);
            const uint16_t sl = p.imm_i64(int64_t(n.subop)), pl = p.imm_i64(int64_t(n.policy));
            const uint16_t rc = call_i(
                env.span_acquire_slot_fn, {sm, vregs[n.lhs], sl, pl, p.imm_i64(ctx_i64())}
            );
            p.br_cmp_imm(CondCode::Lt, canon_int(rc, val_rep::i32), 0, cold);
            return record_def(id, sm), true;
        }
        case prim_op::span_release:
            if (!env.span_release_slot_fn || env.span_slot_bytes == 0u)
                return fail("MISSING_SPAN_HOOK");
            call_v(env.span_release_slot_fn, {vregs[n.lhs], p.imm_i64(ctx_i64())});
            return true;
        case prim_op::stream_kernel: {
            if (!env.stream_exec_fn) return fail("MISSING_STREAM_EXEC_FN");
            const auto     ins = g.node_args(n.lhs, n.extra_u16);
            const uint16_t ap = spill_args(ins), did = p.imm_i64(int64_t(n.aux_id));
            const uint16_t ov  = (n.rhs < vregs.size() && vregs[n.rhs] != kInvalidVReg) ?
                                     vregs[n.rhs] :
                                     p.imm_i64(0);
            const uint16_t ret = call_i_raw(
                fn_u64(env.stream_exec_fn),
                {did, ap, p.imm_i64(int64_t(ins.size())), ov},
                n.rep != val_rep::void_
            );
            return record_raw_ret(id, n.rep, ret), true;
        }
        }
        return fail("UNKNOWN_PRIM_OP");
    }

    void emit_deopt_tail(uint16_t cp_id, uint16_t fk) noexcept {
        if (cfg.abi == entry_abi::prim_status_out && env.on_deopt_spill_frame && cp_id != 0xFFFFu) {
            p.emit_ret(
                MachOp::RetI64,
                p.bin_i64(MachOp::AndI64, p.ld_i64(out_ptr_vreg, 0), p.imm_i64(0xFFFFFFFFLL))
            );
        } else if (cfg.abi == entry_abi::prim_status_out) {
            const uint64_t pk
                = uint64_t{V16_STATUS_EXC} | (uint64_t{cp_id} << 32u) | (uint64_t{fk} << 48u);
            p.st_i64(out_ptr_vreg, 0, p.imm_i64(int64_t(pk)));
            p.emit_ret(MachOp::RetI64, p.imm_i64(V16_STATUS_EXC));
        } else {
            const uint16_t sv  = p.imm_i64(env.deopt_sentinel_i64);
            const bool     f64 = p.ret_kind == RetKind::F64;
            p.emit_ret(
                f64 ? MachOp::RetF64 : MachOp::RetI64,
                f64 ? p.def_mi(MachOp::CvtI64ToF64, true, sv) : sv
            );
        }
    }

    [[nodiscard]] uint16_t vreg_dom_site(const deopt_site& s, uint32_t id) const noexcept {
        if (id >= vregs.size() || vregs[id] == kInvalidVReg) return kInvalidVReg;
        const uint32_t dbb = def_bb[id];
        const bool     ok = (dbb == s.bb_id && def_step[id] <= s.step)
                            || (dbb != s.bb_id && dbb != UINT32_MAX && dom.dominates(dbb, s.bb_id));
        return ok ? vregs[id] : kInvalidVReg;
    }

    [[nodiscard]] uint16_t resolve_deopt_vreg(const deopt_site& s, uint32_t id) const noexcept {
        if (id >= vregs.size()) return kInvalidVReg;
        if (const uint16_t vr = vreg_dom_site(s, id); vr != kInvalidVReg) return vr;
        const prim_node& sn = g.nodes[id];
        if (prim_op(sn.op) != prim_op::constant || const_kind(sn.subop) != const_kind::block_param)
            return kInvalidVReg;
        const auto& cb = g.blocks[s.bb_id];
        if (cb.insts.empty()) return kInvalidVReg;
        const auto& t   = g.nodes[cb.insts.data[cb.insts.size - 1u]];
        const auto  top = prim_op(t.op);
        if (top == prim_op::region_jump && t.aux_id == sn.aux_id
            && sn.extra_u16 < cb.edge_args[0].size)
            return vreg_dom_site(s, cb.edge_args[0].data[sn.extra_u16]);
        if (top == prim_op::region_branch) {
            const bool m0 = t.aux_id == sn.aux_id && sn.extra_u16 < cb.edge_args[0].size;
            const bool m1 = t.extra_u16 == sn.aux_id && sn.extra_u16 < cb.edge_args[1].size;
            if (m0
                && (!m1
                    || cb.edge_args[0].data[sn.extra_u16] == cb.edge_args[1].data[sn.extra_u16]))
                return vreg_dom_site(s, cb.edge_args[0].data[sn.extra_u16]);
            if (m1 && !m0) return vreg_dom_site(s, cb.edge_args[1].data[sn.extra_u16]);
        }
        return kInvalidVReg;
    }

    bool emit_cold_sections() noexcept {
        p.set_loc(0, 0);
        if (detached_lbl != 0xFFFFu) {
            p.mark_cold(detached_lbl);
            if (cfg.abi == entry_abi::prim_status_out) {
                const uint16_t st = p.imm_i64(V16_STATUS_DETACHED);
                p.st_i64(out_ptr_vreg, 0, st), p.emit_ret(MachOp::RetI64, st);
            } else
                emit_deopt_tail(0xFFFFu, V16_FAULT_NONE);
        }
        if (oom_abort_lbl != 0xFFFFu) {
            p.mark_cold(oom_abort_lbl), emit_deopt_tail(0xFFFFu, V16_FAULT_CALLEE_EXC);
        }
        for (const auto& ds : decref_sites) {
            p.mark_cold(ds.cold_lbl);
            call_v(env.rc.decref_cabi, {ds.obj_vreg}, false, true);
            p.jmp(ds.done_lbl);
        }
        for (const auto& cs : call_sites) {
            p.mark_cold(cs.cold_lbl);
            uint16_t st = cs.st_vreg;
            if (cs.relay_fn && env.direct_call_fn) {
                p.st_i64(cs.out_ptr, 0, cs.st_vreg);
                const auto     ca  = g.node_args(cs.arg_off, cs.arg_cnt);
                const uint16_t ap  = spill_args(ca),
                               cid = p.imm_i64(int64_t(0x80000000ULL | cs.call_id));
                const uint16_t ac = p.imm_i64(int64_t(ca.size())), cv = p.imm_i64(ctx_i64());
                st = call_i(env.direct_call_fn, {cid, ap, ac, cs.out_ptr, cv}, false, true);
                p.br_z(st, cs.ok_lbl);
            }
            p.br_cmp_imm(CondCode::Eq, st, V16_STATUS_EXC, cs.exc_lbl);
            p.jmp(cs.boxed_lbl);
        }
        arena_vec<slot_binding> binds(arena);
        for (const auto& site : deopt_sites) {
            uint32_t spill_len = 0u;
            binds.clear();
            if (site.cp_id < g.cutpoints.size() && g.cutpoints[site.cp_id].slot_count > 0u) {
                if (!decode_cp_slots(g, g.cutpoints[site.cp_id], binds))
                    return fail("INVALID_CUTPOINT_SLOT_MAP");
                for (const auto& it : binds)
                    spill_len = std::max<uint32_t>(spill_len, uint32_t(it.slot_idx) + 1u);
            }
            arena_vec<deopt_slot_spec> specs(arena);
            if (!binds.empty() && !specs.reserve(binds.size())) return fail("COMPILE_ARENA_OOM");
            for (const auto& b : binds) {
                const uint16_t vr = resolve_deopt_vreg(site, b.ssa_val_id);
                if (vr == kInvalidVReg) return fail("UNRESOLVED_DEOPT_LIVE_VALUE");
                if (!specs.push_back({vr, b.slot_idx, uint8_t(b.rep), {}}))
                    return fail("COMPILE_ARENA_OOM");
            }
            p.mark_cold(site.lbl);
            if (env.on_deopt_spill_frame) {
                const uint32_t pidx
                    = p.add_deopt_plan(site.cp_id, site.fault_kind, spill_len, specs.span());
                if (pidx == UINT32_MAX) return fail("COMPILE_ARENA_OOM");
                p.emit_deopt_spill(pidx);
            }
            emit_deopt_tail(site.cp_id, site.fault_kind);
        }
        return p.finalize_deopt_meta() || fail("COMPILE_ARENA_OOM");
    }
};

}   // namespace

lower_result lower_prim_to_mach(
    const prim_graph& opt_g, const lower_env& env, const lower_config& cfg, MachProgram& out_prog
) noexcept {
    lower_result res{};
    auto         fail_res = [&](const char* msg) noexcept { return res.error = msg, res; };
    if (opt_g.oom() || opt_g.blocks.empty() || !opt_g.arena || out_prog.oom()) {
        res.verify.err = verify_err::oom_or_corrupt_id;
        return fail_res("INVALID_PRIM_GRAPH");
    }
    if (cfg.run_verifier) {
        res.verify = verify_graph(opt_g, cfg.resume_g, env.rc.is_free_threaded != 0u);
        if (!res.verify.ok()) return fail_res("PRIM_VERIFY_FAILED");
    }

    lower_ctx  ctx(opt_g, env, cfg, out_prog);
    const bool use_cs   = env.cs_slot_bytes > 0u && env.cs_enter_slot_fn != nullptr;
    const bool use_span = env.span_slot_bytes > 0u && env.span_acquire_slot_fn != nullptr;
    if ((use_cs && (env.cs_slot_bytes & 7u)) || (use_span && (env.span_slot_bytes & 7u)))
        return fail_res("UNALIGNED_HOST_RES_SLOT");
    if (use_cs || use_span) {
        ctx.res_layout.cs_slot_bytes   = use_cs ? env.cs_slot_bytes : 0u;
        ctx.res_layout.span_slot_bytes = use_span ? env.span_slot_bytes : 0u;
        for (const auto& n : opt_g.nodes) {
            if (prim_op(n.op) == prim_op::critical_enter && use_cs) {
                if (n.aux_id >= 255u) return fail_res("HOST_RES_SLOT_OVERFLOW");
                ctx.res_layout.cs_slot_count
                    = std::max<uint8_t>(ctx.res_layout.cs_slot_count, uint8_t(n.aux_id + 1u));
            } else if (prim_op(n.op) == prim_op::span_acquire && use_span) {
                if (n.subop >= 255u) return fail_res("HOST_RES_SLOT_OVERFLOW");
                ctx.res_layout.span_slot_count
                    = std::max<uint8_t>(ctx.res_layout.span_slot_count, uint8_t(n.subop + 1u));
            }
        }
        res.res_layout = ctx.res_layout;
        if (ctx.res_layout.total_bytes() > 0u) {
            ctx.host_res_slot
                = out_prog.alloc_slot((ctx.res_layout.total_bytes() + 15u) & ~15u, 16u);
            out_prog.deopt_host_res_slot_off = ctx.host_res_slot.offset;
            out_prog.deopt_frame_flags |= DEOPT_FRAME_HAS_HOST_RES;
        }
    }
    if (!ctx.dom.build(opt_g, &ctx.err)) return fail_res(ctx.err ? ctx.err : "CFG_DOM_FAILED");

    const size_t ncnt = opt_g.nodes.size(), bcnt = opt_g.blocks.size();
    if (!ctx.vregs.resize(ncnt, kInvalidVReg) || !ctx.bb_lbls.resize(bcnt, 0xFFFFu)
        || !ctx.def_bb.resize(ncnt, UINT32_MAX) || !ctx.def_step.resize(ncnt, 0u))
        return fail_res("COMPILE_ARENA_OOM");

    const auto   eparams = opt_g.blocks[0].params.span();
    const size_t nabi    = eparams.size() + (cfg.abi == entry_abi::prim_status_out ? 1u : 0u);
    if (nabi > kMaxCallArgs) return fail_res("ENTRY_PARAM_ARITY_EXCEEDED");
    out_prog.num_params = uint8_t(nabi);
    for (uint32_t pid : eparams) {
        if (pid >= ncnt || opt_g.nodes[pid].rep == val_rep::exact_acc)
            return fail_res("INVALID_ENTRY_PARAM");
        ctx.record_def(pid, out_prog.new_vreg(is_fp_rep(opt_g.nodes[pid].rep)));
    }
    if (cfg.abi == entry_abi::prim_status_out) ctx.out_ptr_vreg = out_prog.new_vreg(false);
    if (env.on_deopt_spill_frame) {
        out_prog.deopt_spill_fn_addr  = fn_u64(env.on_deopt_spill_frame);
        out_prog.deopt_spill_ctx_addr = reinterpret_cast<uint64_t>(env.deopt_ctx);
        if (cfg.abi == entry_abi::prim_status_out) {
            ctx.out_ptr_home_slot           = out_prog.alloc_slot(8u, 8u);
            out_prog.deopt_out_ptr_slot_off = ctx.out_ptr_home_slot.offset;
            out_prog.deopt_frame_flags |= DEOPT_FRAME_HAS_OUT_PTR;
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
            const prim_node& n         = opt_g.nodes[id];
            const auto       op        = prim_op(n.op);
            const bool       has_extra = op == prim_op::call_direct || op == prim_op::commit_virt
                                         || op == prim_op::stream_kernel;
            if (has_extra && n.extra_u16 > ctx.max_args) ctx.max_args = n.extra_u16;
            if (op == prim_op::region_jump && n.aux_id == PRIM_RETURN_BB
                && cfg.abi == entry_abi::c_scalar) {
                const auto rets = opt_g.edge_args(b, 0u);
                if (rets.size() == 1u && is_fp_rep(opt_g.nodes[rets[0]].rep))
                    out_prog.ret_kind = RetKind::F64;
            }
        }
    }
    if (ctx.max_args > 0u) ctx.helper_args_slot = out_prog.alloc_slot(ctx.max_args * 8u, 8u);

    for (uint32_t b : ctx.dom.rpo) {
        out_prog.set_loc(0, 0), out_prog.mark(ctx.bb_lbls[b], 0);
        if (b == 0u && cfg.abi == entry_abi::prim_status_out && env.on_deopt_spill_frame)
            out_prog.st_i64(out_prog.slot_addr(ctx.out_ptr_home_slot, 0u), 0, ctx.out_ptr_vreg);
        if (b == 0u && env.detached_flag_addr) {
            ctx.detached_lbl = out_prog.new_label();
            const uint16_t ci
                = out_prog.add_const_u64(fn_u64(env.detached_flag_addr), "detached_flag");
            out_prog.br_nz(
                ctx.typed_load(out_prog.ld_cp(ci), 0, val_rep::u8, 1u), ctx.detached_lbl
            );
        }
        if (b != 0u)
            for (uint32_t pid : opt_g.blocks[b].params.span())
                ctx.def_bb[pid] = b, ctx.def_step[pid] = ++ctx.cur_step;
        for (uint32_t id : opt_g.blocks[b].insts.span())
            if (!ctx.lower_node(b, id))
                return fail_res(ctx.err ? ctx.err : "PRIM_LOWER_NODE_FAILED");
    }

    for (const auto& em : ctx.edge_moves) {
        out_prog.set_loc(em.line, em.sid), out_prog.mark(em.edge_lbl, em.line);
        ctx.emit_edge_copies(em.pred_bb, em.target_bb, em.arm);
        out_prog.jmp(em.dst_lbl);
    }
    if (!ctx.emit_cold_sections()) return fail_res(ctx.err ? ctx.err : "PRIM_LOWER_COLD_FAILED");
    if (out_prog.oom()) res.error = "COMPILE_ARENA_OOM";
    return res;
}

compiled_unit* compile_prim_unit(
    const prim_graph&   opt_g,
    const lower_env&    env,
    const lower_config& cfg,
    TargetArch          arch,
    lower_result*       out_res,
    compile_metrics*    out_metrics,
    InspectArtifact*    out_inspect
) noexcept {
    const uint64_t t0 = clock_monotonic_ns();
    lower_result   lres{};
    auto           flush = [&]() noexcept -> compiled_unit* {
        return out_res ? (*out_res = lres, nullptr) : nullptr;
    };
    if (!opt_g.arena || opt_g.oom()) {
        lres.verify.err   = verify_err::oom_or_corrupt_id;
        return lres.error = "INVALID_PRIM_GRAPH", flush();
    }

    MachProgram prog(*opt_g.arena);
    lres = lower_prim_to_mach(opt_g, env, cfg, prog);
    if (!lres.ok()) return flush();

    CompileOptions copts{
        default_simd_mode(arch), false, false, cfg.allow_pmost_abi && host_supports_pmost()
    };
    if (out_inspect) out_inspect->reg_alloc.clear(), out_inspect->disasm.clear();

    const CompiledArtifact art = compile_mach_program(prog, arch, copts, out_inspect);
    if (!art.ok()) return lres.error = art.error ? art.error : "MACH_COMPILE_FAILED", flush();
    if (out_res) *out_res = lres;

    const auto        csz = uint32_t(art.code_size());
    arena_vec<pc_loc> pc_locs(*opt_g.arena);
    uint32_t          first_off = csz, prev_off = UINT32_MAX, prev_prim = UINT32_MAX;
    size_t            last_idx = SIZE_MAX;

    for (size_t i = 0; i < art.pc_marks.size(); ++i) {
        const auto& rec = art.pc_marks[i];
        if (rec.ssa_id == 0u || rec.code_offset >= csz) continue;
        const uint32_t pidx = rec.ssa_id - 1u;
        if (pidx >= opt_g.locs.size()) continue;
        if (first_off == csz) first_off = rec.code_offset;
        last_idx = i;
        if ((prev_off == UINT32_MAX || rec.code_offset > prev_off) && pidx != prev_prim) {
            (void)pc_locs.push_back({rec.code_offset, pidx});
            prev_off = rec.code_offset, prev_prim = pidx;
        }
    }

    uint16_t prol_b = 0u, epil_b = 0u;
    uint32_t epil_off = csz;
    if (last_idx != SIZE_MAX) {
        prol_b = uint16_t(std::min<uint32_t>(first_off, UINT16_MAX));
        if (last_idx + 1u < art.pc_marks.size()) {
            const uint32_t noff = art.pc_marks[last_idx + 1u].code_offset;
            if (noff >= prol_b && noff <= csz) epil_off = noff;
        }
        if (art.hot_code_bytes > epil_off && epil_off <= csz) {
            const uint32_t tail = std::min<uint32_t>(art.hot_code_bytes, csz) - epil_off;
            epil_b              = uint16_t(std::min<uint32_t>(tail, UINT16_MAX));
        }
    }

    compile_metrics m = out_metrics ? *out_metrics : compile_metrics{};
    m.compile_ns      = uint32_t(std::min<uint64_t>(clock_monotonic_ns() - t0, UINT32_MAX));
    if (m.prim_nodes_final == 0u) {
        size_t sum = 0u;
        for (const auto& blk : opt_g.blocks) sum += blk.insts.size;
        m.prim_nodes_final = uint16_t(std::min<size_t>(sum, UINT16_MAX));
    }
    const uint32_t hot_b = std::min<uint32_t>(art.hot_code_bytes, csz);
    m.hot_code_bytes     = uint16_t(std::min<uint32_t>(hot_b, UINT16_MAX));
    m.cold_code_bytes    = uint16_t(std::min<uint32_t>(csz - hot_b, UINT16_MAX));
    m.frame_bytes        = prog.scratch_bytes() + art.spill_bytes;
    m.pc_loc_count       = uint16_t(std::min<size_t>(pc_locs.size(), UINT16_MAX));
    m.spilled_vregs      = art.spilled_vregs;
    m.cutpoint_count     = uint16_t(std::min<size_t>(opt_g.cutpoints.size(), UINT16_MAX));
    if (out_metrics) *out_metrics = m;
    if (arch != host_arch()) return nullptr;

    const code_entry_spec spec{
        &art,
        cfg.qualname,
        out_inspect,
        cfg.filename,
        pc_locs.span(),
        opt_g.locs.span(),
        epil_off,
        prol_b,
        epil_b
    };
    compiled_unit* unit = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
    if (unit) unit->metrics = m;
    return unit;
}

}   // namespace v16::prim
