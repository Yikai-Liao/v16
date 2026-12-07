// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "cpython_core_island.hpp"
#include "external_span.hpp"
#include "ic_recipe.hpp"
#include "py_runtime.hpp"
#include "speculative_env.hpp"
#include "swar_object.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/external_span_view.hpp"
#include "v16/abi_layout.hpp"
#include "v16/direct_dispatch.hpp"
#include "v16/watcher_graph.hpp"

namespace v16 {

using namespace v16::substrate;

namespace {

inline constexpr int64_t REC_DEPTH_LIMIT = 900;

alignas(64) inline constexpr uint64_t K_NIBBLE_MASK16[16] = {
    0x0000000000000000ULL, 0x000000000000FFFFULL, 0x00000000FFFF0000ULL, 0x00000000FFFFFFFFULL,
    0x0000FFFF00000000ULL, 0x0000FFFF0000FFFFULL, 0x0000FFFFFFFF0000ULL, 0x0000FFFFFFFFFFFFULL,
    0xFFFF000000000000ULL, 0xFFFF00000000FFFFULL, 0xFFFF0000FFFF0000ULL, 0xFFFF0000FFFFFFFFULL,
    0xFFFFFFFF00000000ULL, 0xFFFFFFFF0000FFFFULL, 0xFFFFFFFFFFFF0000ULL, 0xFFFFFFFFFFFFFFFFULL,
};

uint16_t emit_c_call(MachProgram& mp, MachOp op, void* fn_ptr, const char* sym,
                     std::initializer_list<uint16_t> args, uint32_t line = 0, bool cold = false) noexcept {
    const uint16_t dst = mp.new_vreg(op == MachOp::CallConstPtrF64 || op == MachOp::CallSelfF64);
    MachInst mi{.op = op, .is_cold_call = static_cast<uint8_t>(cold ? 1u : 0u),
                .num_call_args = static_cast<uint8_t>(args.size()), .dst = dst,
                .call_arg_off = mp.push_call_args(args), .py_line = line};
    if (fn_ptr) mi.const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(fn_ptr), sym);
    mp.emit(mi);
    return dst;
}

bool map_simple_binop(MidOp op, MachOp& out_mop, bool& out_ovf) noexcept {
    static constexpr struct { MidOp m; MachOp ma; bool ovf; } K_MAP[] = {
        {MidOp::AddI64, MachOp::AddI64, false}, {MidOp::SubI64, MachOp::SubI64, false}, {MidOp::MulI64, MachOp::MulI64, false},
        {MidOp::AddI64Ovf, MachOp::AddI64Ovf, true}, {MidOp::SubI64Ovf, MachOp::SubI64Ovf, true}, {MidOp::MulI64Ovf, MachOp::MulI64Ovf, true},
        {MidOp::BitAndI64, MachOp::AndI64, false}, {MidOp::BitOrI64, MachOp::OrI64, false}, {MidOp::BitXorI64, MachOp::XorI64, false},
        {MidOp::ShlI64Unchecked, MachOp::ShlI64, false}, {MidOp::SarI64Unchecked, MachOp::SarI64, false},
        {MidOp::AddF64, MachOp::AddF64, false}, {MidOp::SubF64, MachOp::SubF64, false}, {MidOp::MulF64, MachOp::MulF64, false},
    };
    for (const auto& e : K_MAP) if (e.m == op) { out_mop = e.ma; out_ovf = e.ovf; return true; }
    return false;
}

uint16_t emit_unbox_i64(MachProgram& mp, uint16_t py_v, FrameSlot ok_slot,
                        uint16_t bail_lbl, uint32_t line) noexcept {
    const uint16_t tp = mp.ld_i64(py_v, abi::PYOBJECT_TYPE_OFF, line);
    const uint16_t exp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type"), line);
    mp.br_cmp(CondCode::Ne, tp, exp, bail_lbl, line);

    const uint16_t res = mp.new_vreg(false);
    mp.emit({.op = MachOp::MovImm64, .dst = res, .imm64 = 0, .py_line = line});
    const uint16_t tag = mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, line);
    const uint16_t ndig = mp.sh_imm(ShiftKind::Sar, tag, 3, line);
    const uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label();
    mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, line);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, done_lbl, line);

    const uint16_t d0 = mp.new_vreg(false), neg_d0 = mp.new_vreg(false), is_neg = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF, .py_line = line});
    mp.emit({.op = MachOp::NegI64, .dst = neg_d0, .lhs = d0, .py_line = line});
    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = is_neg,
             .lhs = mp.and_imm(tag, 3, line), .rhs = mp.imm_i64(2, line), .py_line = line});
    mp.emit({.op = MachOp::SelectI64, .dst = res, .lhs = neg_d0, .rhs = d0, .fn_vreg = is_neg, .py_line = line});
    mp.jmp(done_lbl, line);

    mp.mark_cold(slow_lbl, line);
    const uint16_t ok_ptr = mp.slot_addr(ok_slot, 0, line);
    const uint16_t sv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_unbox_i64_slow),
                                    "v16_rt_unbox_i64_slow", {py_v, ok_ptr}, line, true);
    mp.emit({.op = MachOp::BranchZero, .lhs = mp.ld_i64(ok_ptr, 0, line), .target_label = bail_lbl, .py_line = line});
    mp.emit({.op = MachOp::MovReg, .dst = res, .lhs = sv, .py_line = line});
    mp.mark(done_lbl, line);
    return res;
}

uint16_t emit_unbox_f64(MachProgram& mp, uint16_t py_v, FrameSlot ok_slot,
                        uint16_t bail_lbl, uint32_t line, bool allow_int = true) noexcept {
    const uint16_t res = mp.new_vreg(true);
    mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = mp.imm_f64(0.0, line), .py_line = line});
    const uint16_t tp = mp.ld_i64(py_v, abi::PYOBJECT_TYPE_OFF, line);
    const uint16_t flt_tp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), line);
    const uint16_t chk_int = mp.new_label(), done = mp.new_label();
    mp.br_cmp(CondCode::Ne, tp, flt_tp, allow_int ? chk_int : bail_lbl, line);
    mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = mp.ld_f64(py_v, abi::PYFLOAT_FVAL_OFF, line), .py_line = line});
    mp.jmp(done, line);
    if (allow_int) {
        mp.mark_cold(chk_int, line);
        const uint16_t iv = emit_unbox_i64(mp, py_v, ok_slot, bail_lbl, line);
        const uint16_t cv = mp.new_vreg(true);
        mp.emit({.op = MachOp::CvtI64ToF64, .dst = cv, .lhs = iv, .py_line = line});
        mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = cv, .py_line = line});
    }
    mp.mark(done, line);
    return res;
}

bool detect_unboxed_self_rec_sig(const MidGraph& g, RetKind& out_rk, bool& out_pyobj) noexcept {
    out_rk = RetKind::I64;
    out_pyobj = false;
    if (!g.has_self_rec || g.num_params == 0u || g.num_params > 4u ||
        !g.root_co || g.root_co->co_nfreevars != 0 || g.root_co->co_kwonlyargcount != 0 ||
        (g.root_co->co_flags & (CO_VARARGS | CO_VARKEYWORDS)) != 0 ||
        g.has_external_call || !g.local_dicts.empty() || g.uses_span_nursery) return false;
    for (uint16_t p = 0; p < g.num_params; ++p) {
        if (g.unit && g.unit->param_types[p] != ValType::Int64 && g.unit->param_types[p] != ValType::Float64) return false;
    }
    bool saw_i = false, saw_f = false, saw_t = false;
    for (BlockId b = 0u; b < g.blocks.size(); ++b) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        if (blk.param_count > 0u || blk.edge0_argc > 0u || blk.edge1_argc > 0u) return false;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op != MidOp::Return) continue;
            if (inst.a == INVALID_VAL || inst.a >= g.vals.size()) return false;
            if (g.type_of(inst.a) == &PyLong_Type) saw_i = true;
            else if (g.type_of(inst.a) == &PyFloat_Type) saw_f = true;
            else if (g.type_of(inst.a) == &PyTuple_Type) saw_t = true;
            else return false;
        }
    }
    if (saw_i && !saw_f && !saw_t) { out_rk = RetKind::I64; return true; }
    if (saw_f && !saw_i && !saw_t) { out_rk = RetKind::F64; return true; }
    if (saw_t && !saw_i && !saw_f) { out_rk = RetKind::I64; out_pyobj = true; return true; }
    return false;
}

struct MidLowerer {
    const MidGraph& g;
    CompileArena& arena;
    MachProgram& mp;
    CompiledPyUnit& unit;
    TargetArch target_arch;
    SimdMode simd_mode;

    uint16_t v_args = kInvalidVReg, v_nargs = kInvalidVReg, v_ctx = kInvalidVReg;
    uint16_t v_bail = kInvalidVReg, v_span_mark = kInvalidVReg, v_ret_obj = kInvalidVReg;

    FrameSlot ok_slot, vc_raw_slot, vc_slot, pyslot_arr, ldict_arr, span_arr, iter_arr, vec_tmp_vel, vec_tmp_mask;
    int num_pyslots = 0, num_ldicts = 0, num_spans = 0, num_iters = 0;

    enum class RaiseKind : uint8_t { Div0 = 0, Ovf, Idx, NegSh, Dom, KeyErr };

    uint16_t lbl_func_ret = 0, lbl_bail_type = 0, lbl_bail_ovf = 0, lbl_callee_exc = 0;
    uint16_t lbl_raise[6]{};

    ArenaVec<uint16_t> val_vreg;
    ArenaVec<int32_t> val_pyslot, val_span_idx, val_ldict_idx, val_iter_idx;
    ArenaVec<uint16_t> blk_lbl;
    ArenaVec<ValId> unbox_ret_src;

    bool cur_post_se = false;
    bool has_tagged_pyslot = false;
    uint8_t inner_1arg_mode = 0u;
    uint32_t cur_line = 1;
    uint32_t max_vc_qwords = 16u;
    bool hit_forbidden_post_se_bail = false;

    MidLowerer(const MidGraph& graph, MachProgram& prog, CompiledPyUnit& u, TargetArch arch, uint8_t mode_1arg = 0u) noexcept
        : g(graph), arena(*graph.arena), mp(prog), unit(u), target_arch(arch), simd_mode(default_simd_mode(arch)),
          val_vreg(arena), val_pyslot(arena), val_span_idx(arena), val_ldict_idx(arena), val_iter_idx(arena),
          blk_lbl(arena), unbox_ret_src(arena), inner_1arg_mode(mode_1arg) {
        for (const auto& inst : g.insts) {
            uint32_t need = 0u;
            switch (inst.op) {
                case MidOp::PyBuildMap: need = static_cast<uint32_t>(inst.b) * 2u; break;
                case MidOp::PyBuildTuple: case MidOp::PyBuildList: case MidOp::PyBuildSet:
                case MidOp::CallNativeC: case MidOp::CallMethodPic: case MidOp::CallTablePoly:
                case MidOp::CallSelfDirect: need = inst.b; break;
                case MidOp::CallVectorcall: case MidOp::PyUnpackSeq: need = inst.c; break;
                case MidOp::CommitAlloc:
                    if (inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.virtual_schemas.size())
                        need = g.virtual_schemas[static_cast<size_t>(inst.imm)].num_fields;
                    break;
                default: break;
            }
            if (need > max_vc_qwords) max_vc_qwords = need;
        }
        ok_slot = mp.alloc_slot(16, 8);
        if (max_vc_qwords > 0u) {
            // Reserve leading `args[-1]` slot for `PY_VECTORCALL_ARGUMENTS_OFFSET`!
            const uint32_t alloc_qw = (max_vc_qwords <= 4096u) ? max_vc_qwords : 16u;
            vc_raw_slot = mp.alloc_slot((alloc_qw + 1u) * 8u, 8u);
            vc_slot = FrameSlot{vc_raw_slot.offset + 8, alloc_qw * 8u};
        }
        pyslot_arr = mp.begin_slot_array();
    }

    uint16_t raise_target(RaiseKind rk) noexcept {
        uint16_t& lbl = lbl_raise[static_cast<size_t>(rk)];
        if (lbl == 0u) lbl = mp.new_label();
        return lbl;
    }

    uint16_t r(ValId v) const noexcept { return (v != INVALID_VAL && v < val_vreg.size()) ? val_vreg[v] : kInvalidVReg; }
    void mov(uint16_t dst, uint16_t src) noexcept { mp.emit({.op = MachOp::MovReg, .dst = dst, .lhs = src, .py_line = cur_line}); }
    void movf(uint16_t dst, uint16_t src) noexcept { mp.emit({.op = MachOp::MovF64, .dst = dst, .lhs = src, .py_line = cur_line}); }
    uint16_t imm(int64_t v) noexcept { return mp.imm_i64(v, cur_line); }
    uint16_t cp_u64(uint64_t v, const char* sym) noexcept { return mp.ld_cp(mp.add_const_u64(v, sym), cur_line); }
    uint16_t const_pyobj(PyObject* o, const char* lbl = "pyobj") noexcept {
        g.keep_py_ref(o);
        return cp_u64(reinterpret_cast<uint64_t>(o), lbl);
    }
    uint16_t cmp_i64(CondCode cc, uint16_t a, uint16_t b) noexcept {
        const uint16_t d = mp.new_vreg(false);
        mp.emit({.op = MachOp::CmpI64, .cond = cc, .dst = d, .lhs = a, .rhs = b, .py_line = cur_line});
        return d;
    }
    uint16_t sel_i64(uint16_t cond, uint16_t t_v, uint16_t f_v) noexcept {
        const uint16_t d = mp.new_vreg(false);
        mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = t_v, .rhs = f_v, .fn_vreg = cond, .py_line = cur_line});
        return d;
    }
    uint16_t ld_u8(uint16_t base, int32_t off) noexcept {
        const uint16_t d = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU8, .dst = d, .lhs = base, .imm32 = off, .py_line = cur_line});
        return d;
    }
    uint16_t ld_u32(uint16_t base, int32_t off) noexcept {
        const uint16_t d = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU32, .dst = d, .lhs = base, .imm32 = off, .py_line = cur_line});
        return d;
    }
    uint16_t ld_i16(uint16_t ptr) noexcept {
        return mp.sh_imm(ShiftKind::Sar, mp.sh_imm(ShiftKind::Shl, mp.ld_u16(ptr, 0, cur_line), 48, cur_line), 48, cur_line);
    }
    void st_i16(uint16_t ptr, uint16_t val) noexcept {
        mp.emit({.op = MachOp::StoreU8, .lhs = ptr, .rhs = val, .imm32 = 0, .py_line = cur_line});
        mp.emit({.op = MachOp::StoreU8, .lhs = ptr, .rhs = mp.sh_imm(ShiftKind::ShrU, val, 8, cur_line), .imm32 = 1, .py_line = cur_line});
    }
    uint16_t f64_bits(uint16_t f_vreg) noexcept {
        const uint16_t p = mp.slot_addr(ok_slot, 0, cur_line);
        mp.st_f64(p, 0, f_vreg, cur_line);
        return mp.ld_i64(p, 0, cur_line);
    }
    uint16_t pack_vc_args(uint32_t arg_off, uint32_t count) noexcept {
        const uint16_t ap = mp.slot_addr(vc_slot, 0, cur_line);
        for (uint32_t i = 0; i < count; ++i) mp.st_i64(ap, static_cast<int32_t>(i * 8u), r(g.op_args[arg_off + i]), cur_line);
        return ap;
    }
    uint16_t check_bounds(uint16_t idx, uint16_t len, int32_t mode) noexcept {
        if (mode == 0) {
            const uint16_t adj = sel_i64(cmp_i64(CondCode::Lt, idx, imm(0)), mp.bin_i64(MachOp::AddI64, idx, len, cur_line), idx);
            mp.br_cmp(CondCode::Uge, adj, len, raise_target(RaiseKind::Idx), cur_line);
            return adj;
        }
        if (mode == 2) mp.br_cmp(CondCode::Uge, idx, len, raise_target(RaiseKind::Idx), cur_line);
        return idx;
    }

    bool cur_in_loop = false;

    // Inline CPython 3.15+ biased RC IncRef / DecRef (with 3.15t fallback)!
    void emit_inline_incref(uint16_t py_v, bool nullable, bool is_tagged = false) noexcept {
        if ((!cur_in_loop && g.insts.size() > 256u) || mp.num_labels > 2500u) {
            (void)nullable; (void)is_tagged;
            (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_incref), "v16_rt_incref", {py_v}, cur_line);
            return;
        }
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        const uint16_t skip = mp.new_label();
        if (is_tagged) mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.and_imm(py_v, 1, cur_line), .target_label = skip, .py_line = cur_line});
        if (nullable) mp.emit({.op = MachOp::BranchZero, .lhs = py_v, .target_label = skip, .py_line = cur_line});
        const uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, skip, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v, .rhs = mp.add_imm(rc32, 1, cur_line), .imm32 = 0, .py_line = cur_line});
        mp.mark(skip, cur_line);
#else
        (void)nullable; (void)is_tagged;
        (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_incref), "v16_rt_incref", {py_v}, cur_line);
#endif
    }

    void emit_inline_decref(uint16_t py_v, bool nullable, bool is_tagged = false) noexcept {
        if ((!cur_in_loop && g.insts.size() > 256u) || mp.num_labels > 2500u) {
            (void)nullable; (void)is_tagged;
            (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_decref), "v16_rt_decref", {py_v}, cur_line);
            return;
        }
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        const uint16_t done = mp.new_label(), cold_dealloc = mp.new_label();
        if (is_tagged) mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.and_imm(py_v, 1, cur_line), .target_label = done, .py_line = cur_line});
        if (nullable) mp.emit({.op = MachOp::BranchZero, .lhs = py_v, .target_label = done, .py_line = cur_line});
        const uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, done, cur_line);
        const uint16_t dec = mp.add_imm(rc32, -1, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v, .rhs = dec, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Eq, dec, 0, cold_dealloc, cur_line);
        mp.jmp(done, cur_line);
        mp.mark_cold(cold_dealloc, cur_line);
        (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_dealloc_cold),
                          "v16_rt_dealloc_cold", {py_v}, cur_line, true);
        mp.mark(done, cur_line);
#else
        (void)nullable; (void)is_tagged;
        (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_decref), "v16_rt_decref", {py_v}, cur_line);
#endif
    }

    void move_into_pyslot(int sidx, uint16_t new_v, bool is_tagged = false) noexcept {
        const uint16_t addr = mp.slot_addr(pyslot_arr, static_cast<uint32_t>(sidx), cur_line);
        const uint16_t old_v = mp.ld_i64(addr, 0, cur_line);
        mp.st_i64(addr, 0, new_v, cur_line);
        emit_inline_decref(old_v, true, is_tagged);
    }

    void clear_pyslot(int sidx, bool is_tagged = false) noexcept {
        const uint16_t addr = mp.slot_addr(pyslot_arr, static_cast<uint32_t>(sidx), cur_line);
        const uint16_t old_v = mp.ld_i64(addr, 0, cur_line);
        mp.st_i64(addr, 0, imm(0), cur_line);
        emit_inline_decref(old_v, true, is_tagged);
    }

    void commit_owned_def(ValId v, uint16_t vr) noexcept {
        if (v != INVALID_VAL && v < val_pyslot.size() && val_pyslot[v] >= 0) {
            if (g.vals[v].aux_tag == 1u || !cur_in_loop)
                mp.st_i64(mp.slot_addr(pyslot_arr, static_cast<uint32_t>(val_pyslot[v]), cur_line), 0, vr, cur_line);
            else
                move_into_pyslot(val_pyslot[v], vr, g.vals[v].rep == RepKind::TaggedVal);
        }
    }

    // Standard C runtime call helpers eliminating repetitive NULL/<0 checks!
    void rt_obj(ValId dst_id, uint16_t dst_vr, void* fn, const char* sym, std::initializer_list<uint16_t> args,
                MachOp op = MachOp::CallConstPtrI64, bool cold = false) noexcept {
        const uint16_t ov = emit_c_call(mp, op, fn, sym, args, cur_line, cold);
        mp.emit({.op = MachOp::BranchZero, .lhs = ov, .target_label = lbl_callee_exc, .py_line = cur_line});
        mov(dst_vr, ov);
        commit_owned_def(dst_id, dst_vr);
    }
    void rt_ok(void* fn, const char* sym, std::initializer_list<uint16_t> args, bool cold = false) noexcept {
        const uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, fn, sym, args, cur_line, cold);
        mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_callee_exc, .py_line = cur_line});
    }
    void rt_neg_exc(uint16_t dst_vr, void* fn, const char* sym, std::initializer_list<uint16_t> args) noexcept {
        const uint16_t tv = emit_c_call(mp, MachOp::CallConstPtrI64, fn, sym, args, cur_line);
        mp.br_cmp_imm(CondCode::Lt, tv, 0, lbl_callee_exc, cur_line);
        mov(dst_vr, tv);
    }
    void rt_guard(void* fn, const char* sym, std::initializer_list<uint16_t> args) noexcept {
        const uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, fn, sym, args, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
    }

    uint16_t bail_target(uint16_t lbl) noexcept {
        if (cur_post_se) {
            hit_forbidden_post_se_bail = true;
            return lbl_callee_exc;
        }
        return lbl;
    }

    uint16_t span_slot_ptr(ValId span_v) noexcept {
        const int idx = (span_v < val_span_idx.size()) ? val_span_idx[span_v] : -1;
        if (idx < 0) return imm(0);
        uint16_t base = mp.slot_addr(span_arr, 0, cur_line);
        return (idx > 0) ? mp.add_imm(base, static_cast<int32_t>(idx * sizeof(ExternalSpanView)), cur_line) : base;
    }

    uint16_t iter_slot_ptr(ValId it_v) noexcept {
        const int idx = (it_v < val_iter_idx.size()) ? val_iter_idx[it_v] : -1;
        if (idx < 0) return imm(0);
        uint16_t base = mp.slot_addr(iter_arr, 0, cur_line);
        return (idx > 0) ? mp.add_imm(base, static_cast<int32_t>(idx * sizeof(V16LocalDictIterState)), cur_line) : base;
    }

    AttrPicSite* alloc_attr_pic(const AttrSiteMeta& am, bool for_store = false) noexcept {
        auto pic = std::make_unique<AttrPicSite>();
        pic->attr_name = g.keep_py_ref(am.name);
        if (am.seed_tp && am.seed_ver != 0u) {
            g.keep_py_ref(reinterpret_cast<PyObject*>(am.seed_tp));
            (void)ic::populate_attr_pic_entry(*pic, 0, am.seed_tp, for_store);
        }
        AttrPicSite* raw = pic.get();
        unit.attr_pics.push_back(std::move(pic));
        return raw;
    }

    MethPicSite* alloc_meth_pic(const MethSiteMeta& mm) noexcept {
        auto pic = std::make_unique<MethPicSite>();
        pic->meth_name = g.keep_py_ref(mm.name);
        if (mm.seed_tp && mm.seed_fn && mm.seed_ver != 0u) {
            g.keep_py_ref(reinterpret_cast<PyObject*>(mm.seed_tp));
            g.keep_py_ref(reinterpret_cast<PyObject*>(mm.seed_fn));
            (void)ic::populate_meth_pic_entry(*pic, 0, mm.seed_tp, mm.seed_fn);
        }
        MethPicSite* raw = pic.get();
        unit.meth_pics.push_back(std::move(pic));
        return raw;
    }

#if !defined(Py_GIL_DISABLED)
    uint16_t emit_inline_pic_guard(uint16_t obj_v, const AttrPicSite* site, uint16_t l_slow) noexcept {
        const uint16_t tp = mp.ld_i64(obj_v, abi::PYOBJECT_TYPE_OFF, cur_line);
        mp.br_cmp(CondCode::Ne, tp, cp_u64(reinterpret_cast<uint64_t>(site->fast_i16_tp), "ic_tp"), l_slow, cur_line);
        mp.br_cmp(CondCode::Ne, ld_u32(tp, abi::PYTYPE_VERSION_TAG_OFF), imm(static_cast<int64_t>(site->fast_i16_ver)), l_slow, cur_line);
        mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, abi::MANAGED_DICT_OFF, cur_line), .target_label = l_slow, .py_line = cur_line});
        mp.emit({.op = MachOp::BranchZero, .lhs = ld_u8(obj_v, site->entries[0].valid_off), .target_label = l_slow, .py_line = cur_line});
        const uint16_t fv = mp.ld_i64(obj_v, site->fast_i16_off, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = fv, .target_label = l_slow, .py_line = cur_line});
        return fv;
    }

    void emit_swar_slot_guard(uint16_t obj_v, PyTypeObject* tp, uint32_t tp_ver, uint32_t shape_id,
                              uint16_t sidx, abi::SwarTag want_tag, uint16_t l_slow) noexcept {
        const uint16_t ob_tp = mp.ld_i64(obj_v, abi::PYOBJECT_TYPE_OFF, cur_line);
        mp.br_cmp(CondCode::Ne, ob_tp, cp_u64(reinterpret_cast<uint64_t>(tp), "swar_tp"), l_slow, cur_line);
        mp.br_cmp(CondCode::Ne, ld_u32(ob_tp, abi::PYTYPE_VERSION_TAG_OFF), imm(static_cast<int64_t>(tp_ver)), l_slow, cur_line);
        mp.br_cmp(CondCode::Ne, ld_u32(obj_v, abi::PYOBJECT_SIZE + 4), imm(static_cast<int64_t>(shape_id)), l_slow, cur_line);
        mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, abi::MANAGED_DICT_OFF, cur_line),
                 .target_label = l_slow, .py_line = cur_line});
        const uint16_t tags = mp.ld_i64(obj_v, abi::PYOBJECT_SIZE + 8, cur_line);
        const uint16_t sh = (sidx > 0u) ? mp.sh_imm(ShiftKind::ShrU, tags, static_cast<int32_t>(sidx * 2u), cur_line) : tags;
        mp.br_cmp_imm(CondCode::Ne, mp.and_imm(sh, 3, cur_line), static_cast<int32_t>(want_tag), l_slow, cur_line);
    }

    // Inline 4-instruction unshadowed-method check using `ic::build_call_method_recipe`; jumps to `l_slow` if not proven.
    bool emit_inline_method_unshad(uint16_t obj_v, PyTypeObject* tp, PyObject* nm, uint16_t l_slow) noexcept {
        if (!tp || !nm) return false;
        if (!(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) return true;
        const ic::IcRecipe rec = ic::build_method_recipe(tp, nm);
        if (!rec.valid()) return false;
        if (rec.shadow_mode == ic::IcMethodShadowMode::NoInstanceDict) return true;
        if (rec.shadow_mode == ic::IcMethodShadowMode::SwarNegCache && rec.swar_shape) {
            mp.br_cmp(CondCode::Ne, ld_u32(obj_v, abi::PYOBJECT_SIZE + 4), imm(static_cast<int64_t>(rec.swar_shape->shape_id)), l_slow, cur_line);
            mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, abi::MANAGED_DICT_OFF, cur_line), .target_label = l_slow, .py_line = cur_line});
            if (rec.shadow_match_idx >= 0) {
                const uint16_t tags = mp.ld_i64(obj_v, abi::PYOBJECT_SIZE + 8, cur_line);
                const uint16_t sh = (rec.shadow_match_idx > 0) ? mp.sh_imm(ShiftKind::ShrU, tags, rec.shadow_match_idx * 2, cur_line) : tags;
                mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.and_imm(sh, 3, cur_line), .target_label = l_slow, .py_line = cur_line});
            }
            return true;
        }
        if (rec.shadow_mode == ic::IcMethodShadowMode::InlineNegCache && rec.shadow_dk_ptr) {
            mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, abi::MANAGED_DICT_OFF, cur_line), .target_label = l_slow, .py_line = cur_line});
            mp.emit({.op = MachOp::BranchZero, .lhs = ld_u8(obj_v, rec.valid_off), .target_label = l_slow, .py_line = cur_line});
            const uint16_t tp_r = cp_u64(reinterpret_cast<uint64_t>(tp), "m_tp");
            const uint16_t dk_r = cp_u64(reinterpret_cast<uint64_t>(rec.shadow_dk_ptr), "dk_ptr");
            mp.br_cmp(CondCode::Ne, mp.ld_i64(tp_r, abi::PYHEAPTYPE_CACHED_KEYS_OFF, cur_line), dk_r, l_slow, cur_line);
            if (rec.shadow_match_idx >= 0) {
                mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, rec.shadow_val_off, cur_line), .target_label = l_slow, .py_line = cur_line});
            } else {
                mp.br_cmp(CondCode::Ne, mp.ld_i64(dk_r, rec.shadow_nentries_off, cur_line), imm(rec.shadow_nentries), l_slow, cur_line);
            }
            return true;
        }
        return false;
    }

    void emit_float_inplace_store(uint16_t old_v, uint16_t fval, bool check_null,
                                  void* slow_fn, const char* slow_sym, uint16_t arg0, uint16_t arg1) noexcept {
        const uint16_t l_slow = mp.new_label(), l_done = mp.new_label();
        if (check_null) mp.emit({.op = MachOp::BranchZero, .lhs = old_v, .target_label = l_slow, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, ld_u32(old_v, abi::PYOBJECT_REFCNT_OFF), 1, l_slow, cur_line);
        mp.br_cmp(CondCode::Ne, mp.ld_i64(old_v, abi::PYOBJECT_TYPE_OFF, cur_line),
                  cp_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), l_slow, cur_line);
        mp.st_f64(old_v, abi::PYFLOAT_FVAL_OFF, fval, cur_line);
        mp.jmp(l_done, cur_line);
        mp.mark_cold(l_slow, cur_line);
        rt_ok(slow_fn, slow_sym, {arg0, arg1, f64_bits(fval)}, true);
        mp.mark(l_done, cur_line);
    }
#endif

    void emit_edge_moves(BlockId src_blk, BlockId dst_blk, uint32_t succ_idx) noexcept {
        if (dst_blk == INVALID_BLOCK || dst_blk >= g.blocks.size()) return;
        const auto params = g.block_param_span(dst_blk), args = g.edge_arg_span(src_blk, succ_idx);
        const size_t n = std::min(params.size(), args.size());
        if (n == 0u) return;

        bool needs_tmp = false;
        for (size_t i = 0; i < n && !needs_tmp; ++i) {
            const ValId pv = params[i], av = args[i];
            if (pv == av || av == INVALID_VAL || pv == INVALID_VAL) continue;
            if (is_gc_rep(g.vals[pv].rep) && g.vals[pv].own == OwnKind::Owned) { needs_tmp = true; break; }
            const uint16_t dst_vr = val_vreg[pv];
            for (size_t j = 0; j < n; ++j) {
                if (j != i && args[j] != INVALID_VAL && params[j] != args[j] && val_vreg[args[j]] == dst_vr) {
                    needs_tmp = true;
                    break;
                }
            }
        }
        if (!needs_tmp) {
            for (size_t i = 0; i < n; ++i) {
                const ValId pv = params[i], av = args[i];
                if (pv == av || av == INVALID_VAL || pv == INVALID_VAL) continue;
                if (g.vals[pv].rep == RepKind::Float64) movf(val_vreg[pv], val_vreg[av]);
                else mov(val_vreg[pv], val_vreg[av]);
            }
            return;
        }
        ArenaVec<uint16_t> tmps(arena);
        if (!tmps.resize(n, kInvalidVReg)) return;
        for (size_t i = 0; i < n; ++i) {
            const ValId pv = params[i], av = args[i];
            if (pv == av || av == INVALID_VAL || pv == INVALID_VAL) continue;
            const bool is_f = (g.vals[pv].rep == RepKind::Float64);
            const uint16_t t = mp.new_vreg(is_f);
            if (is_f) movf(t, val_vreg[av]); else mov(t, val_vreg[av]);
            if (is_gc_rep(g.vals[pv].rep) && g.vals[pv].own == OwnKind::Owned) emit_inline_incref(t, true, g.vals[pv].rep == RepKind::TaggedVal);
            tmps[i] = t;
        }
        for (size_t i = 0; i < n; ++i) {
            if (tmps[i] == kInvalidVReg) continue;
            const ValId pv = params[i];
            if (g.vals[pv].rep == RepKind::Float64) movf(val_vreg[pv], tmps[i]); else mov(val_vreg[pv], tmps[i]);
            commit_owned_def(pv, val_vreg[pv]);
        }
    }

    void emit_branch_edges(BlockId b, const MidBlock& blk, uint16_t l_true) noexcept {
        emit_edge_moves(b, blk.succ1, 1u);
        mp.jmp(blk_lbl[blk.succ1], cur_line);
        mp.mark(l_true, cur_line);
        emit_edge_moves(b, blk.succ0, 0u);
        mp.jmp(blk_lbl[blk.succ0], cur_line);
    }

    // Native Dual-ISA `MachOp::Vec*` & `ExternalSpan` kernel emission (retires `hwy_splice`!).
    void emit_vec_loop_kernel(const MidInst& inst) noexcept {
        if (inst.imm < 0 || static_cast<size_t>(inst.imm) >= g.vec_plans.size()) return;
        const VecKernelPlan& p = g.vec_plans[static_cast<size_t>(inst.imm)];
        const uint32_t vbytes = (simd_mode == SimdMode::Avx2_256) ? 32u : 16u;
        auto load_span = [&](ValId sv, uint16_t& base, uint16_t& len) noexcept {
            const uint16_t sp = span_slot_ptr(sv);
            base = mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, data)), cur_line);
            len = mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, len)), cur_line);
        };

        auto emit_disjoint = [&](uint16_t a_s, uint16_t a_e, uint16_t b_s, uint16_t b_e, uint16_t l_ok, uint16_t l_ov) noexcept {
            mp.br_cmp(CondCode::Uge, a_s, b_e, l_ok, cur_line);
            mp.br_cmp(CondCode::Ult, b_s, a_e, l_ov, cur_line);
            mp.mark(l_ok, cur_line);
        };
        auto emit_ieee_reduce = [&](uint16_t acc, uint16_t pa, uint16_t pb, uint16_t cnt) noexcept -> uint16_t {
            if (p.kind == VecKernelKind::Sum1DF64)
                return emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_sum_ieee_f64), "v16_rt_sum_ieee_f64", {acc, pa, cnt}, cur_line);
            return emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_dot_ieee_f64), "v16_rt_dot_ieee_f64", {acc, pa, pb, cnt}, cur_line);
        };

        if (p.kind == VecKernelKind::Sum1DF64 || p.kind == VecKernelKind::Dot1DF64) {
            const uint16_t acc_in = val_vreg[p.acc_in], start_r = val_vreg[p.start_v], end_r = val_vreg[p.end_v];
            const uint16_t cnt_r = mp.bin_i64(MachOp::SubI64, end_r, start_r, cur_line), dst_f = val_vreg[inst.dst];
            movf(dst_f, acc_in);
            const uint16_t skip_lbl = mp.new_label();
            mp.br_cmp_imm(CondCode::Le, cnt_r, 0, skip_lbl, cur_line);
            if (p.rank_mode == 0u) {
                uint16_t base_a, len_a, base_b = kInvalidVReg, len_b = kInvalidVReg;
                load_span(p.ptr_a, base_a, len_a);
                if (p.kind == VecKernelKind::Dot1DF64) load_span(p.ptr_b, base_b, len_b);
                const uint16_t l_scalar = mp.new_label();
                mp.br_cmp_imm(CondCode::Lt, start_r, 0, l_scalar, cur_line);
                mp.br_cmp(CondCode::Gt, end_r, len_a, l_scalar, cur_line);
                if (p.kind == VecKernelKind::Dot1DF64) mp.br_cmp(CondCode::Gt, end_r, len_b, l_scalar, cur_line);
                const uint16_t off_b = mp.sh_imm(ShiftKind::Shl, start_r, 3, cur_line);
                const uint16_t ptr_a = mp.bin_i64(MachOp::AddI64, base_a, off_b, cur_line);
                const uint16_t ptr_b = (p.kind == VecKernelKind::Dot1DF64) ? mp.bin_i64(MachOp::AddI64, base_b, off_b, cur_line) : kInvalidVReg;
                movf(dst_f, emit_ieee_reduce(acc_in, ptr_a, ptr_b, cnt_r));
                mp.jmp(skip_lbl, cur_line);

                mp.mark_cold(l_scalar, cur_line);
                const uint16_t iv_s = mp.new_vreg(false), sloop = mp.new_label();
                mov(iv_s, start_r);
                mp.mark(sloop, cur_line);
                mp.br_cmp(CondCode::Ge, iv_s, end_r, skip_lbl, cur_line);
                const uint16_t ia = check_bounds(iv_s, len_a, 0);
                const uint16_t va = mp.ld_f64(mp.bin_i64(MachOp::AddI64, base_a, mp.sh_imm(ShiftKind::Shl, ia, 3, cur_line), cur_line), 0, cur_line);
                uint16_t term = va;
                if (p.kind == VecKernelKind::Dot1DF64) {
                    const uint16_t ib = check_bounds(iv_s, len_b, 0);
                    const uint16_t vb = mp.ld_f64(mp.bin_i64(MachOp::AddI64, base_b, mp.sh_imm(ShiftKind::Shl, ib, 3, cur_line), cur_line), 0, cur_line);
                    term = mp.new_vreg(true);
                    mp.emit({.op = MachOp::MulF64, .dst = term, .lhs = va, .rhs = vb, .py_line = cur_line});
                }
                const uint16_t nacc = mp.new_vreg(true);
                mp.emit({.op = MachOp::AddF64, .dst = nacc, .lhs = dst_f, .rhs = term, .py_line = cur_line});
                movf(dst_f, nacc);
                mov(iv_s, mp.add_imm(iv_s, 1, cur_line));
                mp.jmp(sloop, cur_line);
            } else {
                mp.br_cmp_imm(CondCode::Lt, start_r, 0, bail_target(lbl_bail_type), cur_line);
                const FrameSlot tile_a = mp.alloc_slot(1024u * 8u, 32u);
                const FrameSlot tile_b = (p.kind == VecKernelKind::Dot1DF64) ? mp.alloc_slot(1024u * 8u, 32u) : FrameSlot{};
                const uint16_t off_v = mp.new_vreg(false), loop_l = mp.new_label();
                mov(off_v, start_r);
                mp.mark(loop_l, cur_line);
                mp.br_cmp(CondCode::Ge, off_v, end_r, skip_lbl, cur_line);
                const uint16_t rem = mp.bin_i64(MachOp::SubI64, end_r, off_v, cur_line);
                const uint16_t chunk = sel_i64(cmp_i64(CondCode::Gt, rem, imm(1024)), imm(1024), rem);
                auto fetch_t = [&](ValId pv, FrameSlot sl) noexcept -> uint16_t {
                    const uint16_t got = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_fetch_tile_f64),
                        "v16_rt_fetch_tile_f64", {val_vreg[pv], off_v, chunk, mp.slot_addr(sl, 0, cur_line)}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = got, .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                    return got;
                };
                const uint16_t got_a = fetch_t(p.ptr_a, tile_a);
                const uint16_t got_b = (p.kind == VecKernelKind::Dot1DF64) ? fetch_t(p.ptr_b, tile_b) : kInvalidVReg;
                movf(dst_f, emit_ieee_reduce(dst_f, got_a, got_b, chunk));
                mov(off_v, mp.bin_i64(MachOp::AddI64, off_v, chunk, cur_line));
                mp.jmp(loop_l, cur_line);
            }
            mp.mark(skip_lbl, cur_line);
            return;
        }

        if (p.kind == VecKernelKind::PianorollFillU8I16) {
            const uint16_t start_r = val_vreg[p.start_v], end_r = val_vreg[p.end_v];
            const uint16_t row_r = val_vreg[p.scalar_a], v_r = val_vreg[p.scalar_b], done_lbl = mp.new_label();
            const uint16_t cnt_r = mp.bin_i64(MachOp::SubI64, end_r, start_r, cur_line);
            mp.br_cmp_imm(CondCode::Le, cnt_r, 0, done_lbl, cur_line);

            uint16_t base_u8, len_u8, base_i16, len_i16;
            load_span(p.ptr_a, base_u8, len_u8);
            load_span(p.ptr_b, base_i16, len_i16);
            if ((p.sub_op & 2u) == 0u) {
                mp.br_cmp_imm(CondCode::Lt, v_r, 0, bail_target(lbl_bail_type), cur_line);
                mp.br_cmp_imm(CondCode::Gt, v_r, 255, bail_target(lbl_bail_type), cur_line);
            }
            const uint16_t cell_s = mp.bin_i64(MachOp::AddI64, row_r, start_r, cur_line);
            const uint16_t cell_e = mp.bin_i64(MachOp::AddI64, row_r, end_r, cur_line);
            const uint16_t l_scalar = mp.new_label(), l_vec_ok = mp.new_label();
            mp.br_cmp_imm(CondCode::Lt, cell_s, 0, l_scalar, cur_line);
            mp.br_cmp(CondCode::Gt, cell_e, len_u8, l_scalar, cur_line);
            mp.br_cmp(CondCode::Gt, cell_e, len_i16, l_scalar, cur_line);
            const uint16_t u8_s = mp.bin_i64(MachOp::AddI64, base_u8, cell_s, cur_line);
            const uint16_t u8_e = mp.bin_i64(MachOp::AddI64, base_u8, cell_e, cur_line);
            const uint16_t i16_s = mp.bin_i64(MachOp::AddI64, base_i16, mp.sh_imm(ShiftKind::Shl, cell_s, 1, cur_line), cur_line);
            const uint16_t i16_e = mp.bin_i64(MachOp::AddI64, base_i16, mp.sh_imm(ShiftKind::Shl, cell_e, 1, cur_line), cur_line);
            emit_disjoint(u8_s, u8_e, i16_s, i16_e, l_vec_ok, l_scalar);

            // Loop A: U8 VecMax
            const uint16_t v_splat_u8 = mp.vec_splat(VecElem::U8, v_r, cur_line);
            const uint16_t p_u8 = mp.new_vreg(false), rem_u8 = mp.new_vreg(false);
            mov(p_u8, mp.bin_i64(MachOp::AddI64, base_u8, cell_s, cur_line));
            mov(rem_u8, cnt_r);
            const uint16_t vl_u8 = mp.new_label(), tl_u8 = mp.new_label(), end_u8 = mp.new_label();
            mp.mark(vl_u8, cur_line);
            mp.br_cmp_imm(CondCode::Lt, rem_u8, static_cast<int32_t>(vbytes), tl_u8, cur_line);
            mp.vec_store(VecElem::U8, p_u8, 0, mp.vec_bin(MachOp::VecMax, VecElem::U8, mp.vec_load(VecElem::U8, p_u8, 0, cur_line), v_splat_u8, cur_line), cur_line);
            mov(p_u8, mp.add_imm(p_u8, static_cast<int32_t>(vbytes), cur_line));
            mov(rem_u8, mp.add_imm(rem_u8, -static_cast<int32_t>(vbytes), cur_line));
            mp.jmp(vl_u8, cur_line);

            auto emit_fill_u8_one = [&](uint16_t ptr) noexcept {
                const uint16_t cu8 = ld_u8(ptr, 0);
                mp.emit({.op = MachOp::StoreU8, .lhs = ptr, .rhs = sel_i64(cmp_i64(CondCode::Gt, v_r, cu8), v_r, cu8), .imm32 = 0, .py_line = cur_line});
            };
            auto emit_fill_i16_one = [&](uint16_t ptr) noexcept {
                const uint16_t sum16 = mp.bin_i64(MachOp::AddI64, ld_i16(ptr), v_r, cur_line);
                st_i16(ptr, sel_i64(cmp_i64(CondCode::Lt, sum16, imm(p.const_clamp)), sum16, imm(p.const_clamp)));
            };

            mp.mark(tl_u8, cur_line);
            mp.br_cmp_imm(CondCode::Le, rem_u8, 0, end_u8, cur_line);
            emit_fill_u8_one(p_u8);
            mov(p_u8, mp.add_imm(p_u8, 1, cur_line));
            mov(rem_u8, mp.add_imm(rem_u8, -1, cur_line));
            mp.jmp(tl_u8, cur_line);
            mp.mark(end_u8, cur_line);

            // Loop B: I16 VecAddSatI16 + VecMin(const_clamp)
            const uint32_t lanes16 = vbytes / 2u;
            const uint16_t v_splat_i16 = mp.vec_splat(VecElem::I16, v_r, cur_line);
            const uint16_t v_clamp_i16 = mp.vec_splat(VecElem::I16, imm(p.const_clamp), cur_line);
            const uint16_t p_i16 = mp.new_vreg(false), rem_i16 = mp.new_vreg(false);
            mov(p_i16, i16_s);
            mov(rem_i16, cnt_r);
            const uint16_t vl_i16 = mp.new_label(), tl_i16 = mp.new_label();
            mp.mark(vl_i16, cur_line);
            mp.br_cmp_imm(CondCode::Lt, rem_i16, static_cast<int32_t>(lanes16), tl_i16, cur_line);
            const uint16_t sat = mp.vec_bin(MachOp::VecAddSatI16, VecElem::I16, mp.vec_load(VecElem::I16, p_i16, 0, cur_line), v_splat_i16, cur_line);
            mp.vec_store(VecElem::I16, p_i16, 0, mp.vec_bin(MachOp::VecMin, VecElem::I16, sat, v_clamp_i16, cur_line), cur_line);
            mov(p_i16, mp.add_imm(p_i16, static_cast<int32_t>(vbytes), cur_line));
            mov(rem_i16, mp.add_imm(rem_i16, -static_cast<int32_t>(lanes16), cur_line));
            mp.jmp(vl_i16, cur_line);

            mp.mark(tl_i16, cur_line);
            mp.br_cmp_imm(CondCode::Le, rem_i16, 0, done_lbl, cur_line);
            emit_fill_i16_one(p_i16);
            mov(p_i16, mp.add_imm(p_i16, 2, cur_line));
            mov(rem_i16, mp.add_imm(rem_i16, -1, cur_line));
            mp.jmp(tl_i16, cur_line);

            mp.mark_cold(l_scalar, cur_line);
            const uint16_t ts = mp.new_vreg(false), sloop = mp.new_label();
            mov(ts, start_r);
            mp.mark(sloop, cur_line);
            mp.br_cmp(CondCode::Ge, ts, end_r, done_lbl, cur_line);
            const uint16_t scell = mp.bin_i64(MachOp::AddI64, row_r, ts, cur_line);
            emit_fill_u8_one(mp.bin_i64(MachOp::AddI64, base_u8, check_bounds(scell, len_u8, 0), cur_line));
            emit_fill_i16_one(mp.bin_i64(MachOp::AddI64, base_i16, mp.sh_imm(ShiftKind::Shl, check_bounds(scell, len_i16, 0), 1, cur_line), cur_line));
            mov(ts, mp.add_imm(ts, 1, cur_line));
            mp.jmp(sloop, cur_line);

            mp.mark(done_lbl, cur_line);
            return;
        }

        if (p.kind == VecKernelKind::PianorollReduceI16) {
            const uint16_t start_r = val_vreg[p.start_v], end_r = val_vreg[p.end_v];
            const uint16_t row_r = val_vreg[p.scalar_a], w_r = val_vreg[p.scalar_b];
            const uint16_t chk_in = val_vreg[p.acc_in], dst_chk = val_vreg[inst.dst], done_lbl = mp.new_label();
            mov(dst_chk, chk_in);
            mp.br_cmp(CondCode::Ge, start_r, end_r, done_lbl, cur_line);

            uint16_t base_vel, len_vel, base_acc, len_acc, base_fv, len_fv;
            load_span(p.ptr_a, base_vel, len_vel);
            load_span(p.ptr_b, base_acc, len_acc);
            load_span(p.ptr_c, base_fv, len_fv);
            if ((p.sub_op & 1u) == 0u) {
                const uint16_t cnt_chk = mp.bin_i64(MachOp::SubI64, end_r, start_r, cur_line);
                mp.br_cmp(CondCode::Lt, chk_in, cp_u64(static_cast<uint64_t>(-(1LL << 60)), "chk_lo"), bail_target(lbl_bail_ovf), cur_line);
                mp.br_cmp(CondCode::Gt, chk_in, cp_u64(static_cast<uint64_t>(1LL << 60), "chk_hi"), bail_target(lbl_bail_ovf), cur_line);
                mp.br_cmp_imm(CondCode::Lt, w_r, -(1 << 20), bail_target(lbl_bail_ovf), cur_line);
                mp.br_cmp_imm(CondCode::Gt, w_r, (1 << 20), bail_target(lbl_bail_ovf), cur_line);
                mp.br_cmp_imm(CondCode::Gt, cnt_chk, (1 << 24), bail_target(lbl_bail_ovf), cur_line);
            }
            const uint16_t cell_s = mp.bin_i64(MachOp::AddI64, row_r, start_r, cur_line);
            const uint16_t cell_e = mp.bin_i64(MachOp::AddI64, row_r, end_r, cur_line);
            const uint16_t l_scalar = mp.new_label(), l_chk_fv = mp.new_label(), l_vec_ok = mp.new_label();
            mp.br_cmp_imm(CondCode::Lt, start_r, 0, l_scalar, cur_line);
            mp.br_cmp_imm(CondCode::Lt, cell_s, 0, l_scalar, cur_line);
            mp.br_cmp(CondCode::Gt, cell_e, len_vel, l_scalar, cur_line);
            mp.br_cmp(CondCode::Gt, cell_e, len_acc, l_scalar, cur_line);
            mp.br_cmp(CondCode::Ge, mp.sh_imm(ShiftKind::Sar, mp.add_imm(end_r, -1, cur_line), 3, cur_line), len_fv, l_scalar, cur_line);
            const uint16_t acc_s = mp.bin_i64(MachOp::AddI64, base_acc, mp.sh_imm(ShiftKind::Shl, cell_s, 1, cur_line), cur_line);
            const uint16_t acc_e = mp.bin_i64(MachOp::AddI64, base_acc, mp.sh_imm(ShiftKind::Shl, cell_e, 1, cur_line), cur_line);
            const uint16_t vel_s = mp.bin_i64(MachOp::AddI64, base_vel, cell_s, cur_line);
            const uint16_t vel_e = mp.bin_i64(MachOp::AddI64, base_vel, cell_e, cur_line);
            emit_disjoint(acc_s, acc_e, vel_s, vel_e, l_chk_fv, l_scalar);
            const uint16_t fv_s = mp.bin_i64(MachOp::AddI64, base_fv, mp.sh_imm(ShiftKind::Sar, start_r, 3, cur_line), cur_line);
            const uint16_t fv_e = mp.bin_i64(MachOp::AddI64, base_fv, mp.add_imm(mp.sh_imm(ShiftKind::Sar, mp.add_imm(end_r, -1, cur_line), 3, cur_line), 1, cur_line), cur_line);
            emit_disjoint(acc_s, acc_e, fv_s, fv_e, l_vec_ok, l_scalar);

            const uint16_t t_r = mp.new_vreg(false), row_sum = mp.new_vreg(false);
            mov(t_r, start_r);
            mp.emit({.op = MachOp::MovImm64, .dst = row_sum, .imm64 = 0, .py_line = cur_line});

            auto emit_scalar_one = [&](uint16_t tr, uint16_t acc_dst, bool checked, bool mul_w) noexcept {
                const uint16_t fvi = checked ? check_bounds(mp.sh_imm(ShiftKind::Sar, tr, 3, cur_line), len_fv, 0) : mp.sh_imm(ShiftKind::Sar, tr, 3, cur_line);
                const uint16_t fbyte = ld_u8(mp.bin_i64(MachOp::AddI64, base_fv, fvi, cur_line), 0);
                const uint16_t bit = mp.and_imm(mp.bin_i64(MachOp::SarI64, fbyte, mp.and_imm(tr, 7, cur_line), cur_line), 1, cur_line);
                const uint16_t skip_s = mp.new_label();
                mp.emit({.op = MachOp::BranchZero, .lhs = bit, .target_label = skip_s, .py_line = cur_line});
                const uint16_t cell = mp.bin_i64(MachOp::AddI64, row_r, tr, cur_line);
                const uint16_t aidx = checked ? check_bounds(cell, len_acc, 0) : cell;
                const uint16_t vidx = checked ? check_bounds(cell, len_vel, 0) : cell;
                const uint16_t acc_p = mp.bin_i64(MachOp::AddI64, base_acc, mp.sh_imm(ShiftKind::Shl, aidx, 1, cur_line), cur_line);
                const uint16_t nv = mp.sh_imm(ShiftKind::Sar, mp.bin_i64(MachOp::AddI64, ld_i16(acc_p), ld_u8(mp.bin_i64(MachOp::AddI64, base_vel, vidx, cur_line), 0), cur_line), 1, cur_line);
                st_i16(acc_p, nv);
                const uint16_t term = mul_w ? mp.bin_i64(MachOp::MulI64, nv, w_r, cur_line) : nv;
                mov(acc_dst, mp.bin_i64(MachOp::AddI64, acc_dst, term, cur_line));
                mp.mark(skip_s, cur_line);
                mov(tr, mp.add_imm(tr, 1, cur_line));
            };

            const uint16_t pro_l = mp.new_label(), vec_entry = mp.new_label(), tail_l = mp.new_label(), fin_l = mp.new_label();
            mp.mark(pro_l, cur_line);
            mp.br_cmp(CondCode::Ge, t_r, end_r, fin_l, cur_line);
            mp.emit({.op = MachOp::BranchZero, .lhs = mp.and_imm(t_r, 7, cur_line), .target_label = vec_entry, .py_line = cur_line});
            emit_scalar_one(t_r, row_sum, false, false);
            mp.jmp(pro_l, cur_line);

            mp.mark(vec_entry, cur_line);
            const uint32_t lanes16 = vbytes / 2u, n_chunks = lanes16 / 8u;
            const uint16_t v_zero = mp.vec_splat(VecElem::I16, kInvalidVReg, cur_line);
            const uint16_t v_tot = mp.new_vreg(VRegBank::Vec);
            mp.emit({.op = MachOp::VecMov, .aux = static_cast<uint8_t>(VecElem::I64), .dst = v_tot, .lhs = v_zero, .py_line = cur_line});
            const uint16_t tbl_ptr = cp_u64(reinterpret_cast<uint64_t>(K_NIBBLE_MASK16), "K_NIBBLE_MASK16");
            const uint16_t mask_lo16 = cp_u64(0x0000FFFF0000FFFFULL, "m16"), mask_lo8 = cp_u64(0x00FF00FF00FF00FFULL, "m8");
            const uint16_t tmp_vel_p = mp.slot_addr(vec_tmp_vel, 0, cur_line), tmp_msk_p = mp.slot_addr(vec_tmp_mask, 0, cur_line);

            const uint16_t vl = mp.new_label();
            mp.mark(vl, cur_line);
            mp.br_cmp_imm(CondCode::Lt, mp.bin_i64(MachOp::SubI64, end_r, t_r, cur_line), static_cast<int32_t>(lanes16), tail_l, cur_line);
            const uint16_t cell_v = mp.bin_i64(MachOp::AddI64, row_r, t_r, cur_line);
            const uint16_t vel_p = mp.bin_i64(MachOp::AddI64, base_vel, cell_v, cur_line);
            const uint16_t acc_p = mp.bin_i64(MachOp::AddI64, base_acc, mp.sh_imm(ShiftKind::Shl, cell_v, 1, cur_line), cur_line);
            const uint16_t fv_p = mp.bin_i64(MachOp::AddI64, base_fv, mp.sh_imm(ShiftKind::Sar, t_r, 3, cur_line), cur_line);

            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const int32_t v_off = static_cast<int32_t>(ch * 8u), t_off = static_cast<int32_t>(ch * 16u);
                for (int32_t half = 0; half < 2; ++half) {
                    const uint16_t x0 = ld_u32(vel_p, v_off + half * 4);
                    const uint16_t x1 = mp.bin_i64(MachOp::AndI64, mp.bin_i64(MachOp::OrI64, x0, mp.sh_imm(ShiftKind::Shl, x0, 16, cur_line), cur_line), mask_lo16, cur_line);
                    const uint16_t x2 = mp.bin_i64(MachOp::AndI64, mp.bin_i64(MachOp::OrI64, x1, mp.sh_imm(ShiftKind::Shl, x1, 8, cur_line), cur_line), mask_lo8, cur_line);
                    mp.st_i64(tmp_vel_p, t_off + half * 8, x2, cur_line);
                }
                const uint16_t fb = ld_u8(fv_p, static_cast<int32_t>(ch));
                auto ld_nmask = [&](uint16_t nib) noexcept {
                    return mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl_ptr, mp.sh_imm(ShiftKind::Shl, nib, 3, cur_line), cur_line), 0, cur_line);
                };
                mp.st_i64(tmp_msk_p, t_off, ld_nmask(mp.and_imm(fb, 15, cur_line)), cur_line);
                mp.st_i64(tmp_msk_p, t_off + 8, ld_nmask(mp.sh_imm(ShiftKind::ShrU, fb, 4, cur_line)), cur_line);
            }

            const uint16_t v_acc = mp.vec_load(VecElem::I16, acc_p, 0, cur_line);
            const uint16_t v_vel = mp.vec_load(VecElem::I16, tmp_vel_p, 0, cur_line);
            const uint16_t v_msk = mp.vec_load(VecElem::I16, tmp_msk_p, 0, cur_line);
            const uint16_t v_nv = mp.vec_bin(MachOp::VecAdd, VecElem::I16,
                mp.vec_bin(MachOp::VecBitAnd, VecElem::I16, v_acc, v_vel, cur_line),
                mp.vec_shift_imm(MachOp::VecSarImm, VecElem::I16, mp.vec_bin(MachOp::VecBitXor, VecElem::I16, v_acc, v_vel, cur_line), 1, cur_line), cur_line);
            mp.vec_store(VecElem::I16, acc_p, 0, mp.vec_select(VecElem::I16, v_msk, v_nv, v_acc, cur_line), cur_line);
            const uint16_t v_nxt = mp.vec_bin(MachOp::VecAdd, VecElem::I64, v_tot,
                mp.vec_widen_sum_i64(VecElem::I16, mp.vec_select(VecElem::I16, v_msk, v_nv, v_zero, cur_line), cur_line), cur_line);
            mp.emit({.op = MachOp::VecMov, .aux = static_cast<uint8_t>(VecElem::I64), .dst = v_tot, .lhs = v_nxt, .py_line = cur_line});
            mov(t_r, mp.add_imm(t_r, static_cast<int32_t>(lanes16), cur_line));
            mp.jmp(vl, cur_line);

            mp.mark(tail_l, cur_line);
            mov(row_sum, mp.bin_i64(MachOp::AddI64, row_sum, mp.vec_reduce_add(VecElem::I64, v_tot, cur_line), cur_line));
            const uint16_t tl_loop = mp.new_label();
            mp.mark(tl_loop, cur_line);
            mp.br_cmp(CondCode::Ge, t_r, end_r, fin_l, cur_line);
            emit_scalar_one(t_r, row_sum, false, false);
            mp.jmp(tl_loop, cur_line);

            mp.mark(fin_l, cur_line);
            mov(dst_chk, mp.bin_i64(MachOp::AddI64, chk_in, mp.bin_i64(MachOp::MulI64, row_sum, w_r, cur_line), cur_line));
            mp.jmp(done_lbl, cur_line);

            mp.mark_cold(l_scalar, cur_line);
            const uint16_t ts = mp.new_vreg(false), sloop = mp.new_label();
            mov(ts, start_r);
            mp.mark(sloop, cur_line);
            mp.br_cmp(CondCode::Ge, ts, end_r, done_lbl, cur_line);
            emit_scalar_one(ts, dst_chk, true, true);
            mp.jmp(sloop, cur_line);

            mp.mark(done_lbl, cur_line);
        }
    }

    bool lower_graph() noexcept {
        if (max_vc_qwords > 4096u) return false;
        const size_t nv = g.vals.size(), nb = g.blocks.size();
        if (!val_vreg.resize(nv, kInvalidVReg) || !val_pyslot.resize(nv, -1) || !val_span_idx.resize(nv, -1) ||
            !val_ldict_idx.resize(nv, -1) || !val_iter_idx.resize(nv, -1) || !blk_lbl.resize(nb, 0u) ||
            !unbox_ret_src.resize(nv, INVALID_VAL)) return false;

        if (inner_1arg_mode != 0u) {
            ArenaVec<ValId> bsrc(arena);
            if (!bsrc.resize(nv, INVALID_VAL)) return false;
            for (const auto& inst : g.insts) {
                if (inner_1arg_mode == 1u && inst.op == MidOp::BoxI64 && inst.dst < nv) bsrc[inst.dst] = inst.a;
                else if (inner_1arg_mode == 2u && inst.op == MidOp::BoxF64 && inst.dst < nv) bsrc[inst.dst] = inst.a;
            }
            for (const auto& inst : g.insts) {
                if (inst.op == MidOp::Return && inst.a < nv && bsrc[inst.a] != INVALID_VAL) unbox_ret_src[inst.a] = bsrc[inst.a];
            }
            mp.num_params = 3;
            mp.ret_kind = (inner_1arg_mode == 2u) ? RetKind::F64 : RetKind::I64;
            v_args = mp.new_vreg(false);
            v_ctx = mp.new_vreg(false);
            v_bail = mp.new_vreg(false);
            v_ret_obj = mp.new_vreg(inner_1arg_mode == 2u);
        } else {
            mp.num_params = 4;
            v_args = mp.new_vreg(false); v_nargs = mp.new_vreg(false);
            v_ctx = mp.new_vreg(false);  v_bail = mp.new_vreg(false);
            v_ret_obj = mp.new_vreg(false);
        }

        for (ValId v = 1u; v < nv; ++v) {
            const auto& vm = g.vals[v];
            if (vm.rep == RepKind::Void || unbox_ret_src[v] != INVALID_VAL) continue;
            val_vreg[v] = mp.new_vreg(vm.rep == RepKind::Float64);
            if (is_gc_rep(vm.rep) && vm.own == OwnKind::Owned && vm.aux_tag != 0u) {
                if (vm.rep == RepKind::TaggedVal) has_tagged_pyslot = true;
                val_pyslot[v] = static_cast<int32_t>(mp.push_slot_array(pyslot_arr));
                num_pyslots = static_cast<int>(pyslot_arr.count_qwords());
            } else if (vm.rep == RepKind::Span) val_span_idx[v] = num_spans++;
            else if (vm.rep == RepKind::LocalDict) val_ldict_idx[v] = num_ldicts++;
            else if (vm.rep == RepKind::Ptr) val_iter_idx[v] = num_iters++;
        }
        if (num_spans > 0) span_arr = mp.alloc_slot(static_cast<uint32_t>(num_spans * sizeof(ExternalSpanView)), 32u);
        if (num_ldicts > 0) ldict_arr = mp.alloc_slot(static_cast<uint32_t>(num_ldicts) * 8u, 8u);
        if (num_iters > 0) iter_arr = mp.alloc_slot(static_cast<uint32_t>(num_iters * sizeof(V16LocalDictIterState)), 8u);
        if (g.uses_vec_ops) { vec_tmp_vel = mp.alloc_slot(32u, 32u); vec_tmp_mask = mp.alloc_slot(32u, 32u); }

        for (BlockId b = 0u; b < nb; ++b) blk_lbl[b] = mp.new_label();
        lbl_func_ret = mp.new_label();  lbl_bail_type = mp.new_label(); lbl_bail_ovf = mp.new_label();
        lbl_callee_exc = mp.new_label();

        cur_line = g.root_co ? static_cast<uint32_t>(g.root_co->co_firstlineno) : 1u;
        if (num_pyslots > 0) {
            const uint16_t sa = mp.slot_addr(pyslot_arr, 0, cur_line);
            if (num_pyslots > 16) {
                (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&std::memset),
                                  "memset", {sa, imm(0), imm(static_cast<int64_t>(num_pyslots) * 8)}, cur_line);
            } else {
                const uint16_t z = imm(0);
                for (int s = 0; s < num_pyslots; ++s) mp.st_i64(sa, s * 8, z, cur_line);
            }
        }
        if (num_ldicts > 0) {
            const uint16_t z = imm(0), la = mp.slot_addr(ldict_arr, 0, cur_line);
            for (int d = 0; d < num_ldicts; ++d) mp.st_i64(la, d * 8, z, cur_line);
        }
        if (g.uses_span_nursery) {
            v_span_mark = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_span_nursery_enter),
                                      "v16_span_nursery_enter", {}, cur_line);
        }

        ArenaVec<BlockId> rpo(arena), emit_order(arena);
        compute_rpo_order(g, rpo);
        if (!emit_order.reserve(rpo.size())) return false;
        for (int pass = 0; pass < 2; ++pass) {
            for (BlockId b : rpo) {
                if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
                if (((g.blocks[b].flags & block_flags::BF_COLD) != 0u) == (pass == 1)) (void)emit_order.push_back(b);
            }
        }

        ArenaVec<uint8_t> blk_in_loop(arena), vis(arena);
        ArenaVec<BlockId> q(arena);
        if (!blk_in_loop.resize_zeroed(nb) || !vis.resize_zeroed(nb) || !q.reserve(nb)) return false;
        for (BlockId s = 0u; s < nb; ++s) {
            if ((g.blocks[s].flags & block_flags::BF_DEAD) != 0u) continue;
            std::fill(vis.begin(), vis.end(), uint8_t{0});
            q.clear();
            auto push = [&](BlockId x) noexcept {
                if (x != INVALID_BLOCK && x < nb && !vis[x] && (g.blocks[x].flags & block_flags::BF_DEAD) == 0u) {
                    vis[x] = 1u; (void)q.push_back(x);
                }
            };
            push(g.blocks[s].succ0); push(g.blocks[s].succ1);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                const BlockId u = q[qi];
                if (u == s) { blk_in_loop[s] = 1u; break; }
                push(g.blocks[u].succ0); push(g.blocks[u].succ1);
            }
        }

        for (BlockId b : emit_order) {
            const auto& blk = g.blocks[b];
            cur_in_loop = (blk_in_loop[b] != 0u);
            cur_post_se = (b < g.block_post_se.size() && g.block_post_se[b] != 0u);
            if ((blk.flags & block_flags::BF_COLD) != 0u) mp.mark_cold(blk_lbl[b], cur_line);
            else mp.mark(blk_lbl[b], cur_line);

            auto is_local_se = [&](const MidInst& inst) noexcept -> bool {
                if (is_pure_native_c(g, inst) || inst.op == MidOp::LocalDictIterNext) return true;
                if ((inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictPop || inst.op == MidOp::LocalDictDel) &&
                    (inst.sub_op == static_cast<uint8_t>(LocalDictKind::I64ToI64) ||
                     inst.sub_op == static_cast<uint8_t>(LocalDictKind::PairI64ToI64))) {
                    for (const auto& ld : g.local_dicts) if (ld.escaped != 0u) return false;
                    return true;
                }
                return false;
            };
            for (const auto& inst : g.block_insts(b)) {
                cur_line = g.line_for_pc(inst.bc_pc);
                if (!lower_inst(b, blk, inst)) return false;
                if (g.any_observable_side_effect != 0u && !is_local_se(inst) &&
                    mid_eff::has_observable_side_effect(mid_op_effects(inst.op))) cur_post_se = true;
            }
        }

        cur_in_loop = false;
        auto emit_cleanup = [&](bool cold) noexcept {
            if (num_pyslots > 0) {
                const uint16_t sa = mp.slot_addr(pyslot_arr, 0, cur_line);
                if (!cold && num_pyslots <= 6) {
                    for (int s = 0; s < num_pyslots; ++s) emit_inline_decref(mp.ld_i64(sa, s * 8, cur_line), true, has_tagged_pyslot);
                } else {
                    (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_clear_pyslots),
                                      "v16_rt_clear_pyslots", {sa, imm(num_pyslots)}, cur_line, cold);
                }
            }
            if (num_ldicts > 0) {
                const uint16_t la = mp.slot_addr(ldict_arr, 0, cur_line);
                for (int d = 0; d < num_ldicts; ++d) {
                    const uint16_t dp = mp.ld_i64(la, d * 8, cur_line), sk = mp.new_label();
                    mp.emit({.op = MachOp::BranchZero, .lhs = dp, .target_label = sk, .py_line = cur_line});
                    (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_ldict_destroy),
                                      "v16_rt_ldict_destroy", {dp}, cur_line, cold);
                    mp.mark(sk, cur_line);
                }
            }
            if (g.uses_span_nursery) {
                (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_release_external_span),
                                  "v16_release_external_span", {v_span_mark}, cur_line, cold);
            }
        };

        mp.mark(lbl_func_ret, cur_line);
        emit_cleanup(false);
        mp.emit({.op = (inner_1arg_mode == 2u) ? MachOp::RetF64 : MachOp::RetI64, .lhs = v_ret_obj, .py_line = cur_line});

        static const struct { void* fn; const char* sym; } K_RAISE_FNS[6] = {
            {reinterpret_cast<void*>(&v16_rt_raise_div0), "v16_rt_raise_div0"},
            {reinterpret_cast<void*>(&v16_rt_raise_overflow), "v16_rt_raise_overflow"},
            {reinterpret_cast<void*>(&v16_rt_raise_index_err), "v16_rt_raise_index_err"},
            {reinterpret_cast<void*>(&v16_rt_raise_neg_shift), "v16_rt_raise_neg_shift"},
            {reinterpret_cast<void*>(&v16_rt_raise_math_domain), "v16_rt_raise_math_domain"},
            {reinterpret_cast<void*>(&v16_rt_raise_keyerror), "v16_rt_raise_keyerror"},
        };
        for (size_t ri = 0; ri < 6u; ++ri) {
            if (lbl_raise[ri] == 0u) continue;
            mp.mark_cold(lbl_raise[ri], cur_line);
            (void)emit_c_call(mp, MachOp::CallConstPtrI64, K_RAISE_FNS[ri].fn, K_RAISE_FNS[ri].sym, {}, cur_line, true);
            mp.jmp(lbl_callee_exc, cur_line);
        }

        bool need_bail_type = false, need_bail_ovf = false, need_callee_exc = false;
        for (const auto& mi : mp.insts) {
            if (mi.op == MachOp::Label) continue;
            if (mi.target_label == lbl_bail_type) need_bail_type = true;
            else if (mi.target_label == lbl_bail_ovf) need_bail_ovf = true;
            else if (mi.target_label == lbl_callee_exc) need_callee_exc = true;
        }

        const int64_t fline = g.root_co ? static_cast<int64_t>(g.root_co->co_firstlineno) : 1;
        auto emit_bail = [&](uint16_t lbl, BailoutReason reason) noexcept {
            mp.mark_cold(lbl, cur_line);
            emit_cleanup(true);
            mp.st_i64(v_bail, 0, imm((fline << 8) | static_cast<int64_t>(reason)), cur_line);
            if (inner_1arg_mode == 2u) mp.emit({.op = MachOp::RetF64, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            else mp.emit({.op = MachOp::RetI64, .lhs = imm(0), .py_line = cur_line});
        };
        if (need_bail_type) emit_bail(lbl_bail_type, BailoutReason::TypeGuardMismatch);
        if (need_bail_ovf) emit_bail(lbl_bail_ovf, BailoutReason::Int64Overflow);

        if (need_callee_exc) {
            mp.mark_cold(lbl_callee_exc, cur_line);
            const uint16_t saved_exc = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_exc_save),
                                                   "v16_rt_exc_save", {}, cur_line, true);
            emit_cleanup(true);
            (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_exc_restore),
                              "v16_rt_exc_restore", {saved_exc}, cur_line, true);
            mp.st_i64(v_bail, 0, imm(inner_1arg_mode != 0u ? -1 : 0), cur_line);
            if (inner_1arg_mode == 2u) mp.emit({.op = MachOp::RetF64, .lhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
            else mp.emit({.op = MachOp::RetI64, .lhs = imm(0), .py_line = cur_line});
        }
        return !mp.oom() && !hit_forbidden_post_se_bail;
    }

    bool lower_inst(BlockId b, const MidBlock& blk, const MidInst& inst) noexcept {
        auto store_obj_slot = [&](uint16_t base, int32_t off, uint16_t new_v, uint16_t old_v, bool nullable_old) noexcept {
            emit_inline_incref(new_v, false);
            mp.st_i64(base, off, new_v, cur_line);
            emit_inline_decref(old_v, nullable_old);
        };
        auto finish_cold_obj = [&](ValId did, uint16_t dr, uint16_t l_slow, auto&& emit_call) noexcept {
            const uint16_t l_done = mp.new_label();
            mp.jmp(l_done, cur_line);
            mp.mark_cold(l_slow, cur_line);
            const uint16_t ov = emit_call();
            mp.emit({.op = MachOp::BranchZero, .lhs = ov, .target_label = lbl_callee_exc, .py_line = cur_line});
            mov(dr, ov);
            mp.mark(l_done, cur_line);
            commit_owned_def(did, dr);
        };
        const uint16_t dst = (inst.dst != INVALID_VAL) ? val_vreg[inst.dst] : kInvalidVReg;
        MachOp bin_mop{};
        bool bin_ovf = false;
        if (map_simple_binop(inst.op, bin_mop, bin_ovf)) {
            mp.emit({.op = bin_mop, .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b),
                     .target_label = bin_ovf ? bail_target(lbl_bail_ovf) : uint16_t{0}, .py_line = cur_line});
            return true;
        }
        switch (inst.op) {
            case MidOp::Param:
                if (inner_1arg_mode != 0u) { mov(dst, v_args); return true; }
                mp.emit({.op = MachOp::LoadI64, .dst = dst, .lhs = v_args, .imm32 = inst.imm * 8, .py_line = cur_line});
                return true;
            case MidOp::ConstI64: mov(dst, imm(g.const_i64_pool[static_cast<size_t>(inst.imm)])); return true;
            case MidOp::ConstF64: movf(dst, mp.imm_f64(g.const_f64_pool[static_cast<size_t>(inst.imm)], cur_line)); return true;
            case MidOp::ConstBool: mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = inst.imm ? 1 : 0, .py_line = cur_line}); return true;
            case MidOp::ConstPyObj: mov(dst, const_pyobj(g.const_py_pool[static_cast<size_t>(inst.imm)], "cpy")); return true;
            case MidOp::ConstNull: mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 0, .py_line = cur_line}); return true;
            case MidOp::Copy:
                if (dst != kInvalidVReg) {
                    if (g.vals[inst.dst].rep == RepKind::Float64) movf(dst, r(inst.a));
                    else {
                        mov(dst, r(inst.a));
                        if (is_gc_rep(g.vals[inst.dst].rep) && g.vals[inst.dst].own == OwnKind::Owned) {
                            emit_inline_incref(dst, true, g.vals[inst.dst].rep == RepKind::TaggedVal);
                            commit_owned_def(inst.dst, dst);
                        }
                    }
                }
                return true;

            case MidOp::GuardType:
                if (inst.imm > 0 && static_cast<size_t>(inst.imm) < g.type_table.size()) {
                    PyTypeObject* tp = g.type_table[static_cast<size_t>(inst.imm)];
                    if (tp) mp.br_cmp(CondCode::Ne, mp.ld_i64(r(inst.a), abi::PYOBJECT_TYPE_OFF, cur_line),
                                      const_pyobj(reinterpret_cast<PyObject*>(tp), tp->tp_name), bail_target(lbl_bail_type), cur_line);
                }
                return true;
            case MidOp::GuardTypeVer:
                if (inst.sub_op == 1u) rt_guard(reinterpret_cast<void*>(&v16_rt_list_all_exact_f64), "v16_rt_list_all_exact_f64", {r(inst.a)});
                else if (inst.sub_op == 2u) rt_guard(reinterpret_cast<void*>(&v16_rt_list2d_all_exact_f64), "v16_rt_list2d_all_exact_f64", {r(inst.a)});
                else if (inst.sub_op == 3u && inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.obj_list_schemas.size()) {
                    const auto& sch = g.obj_list_schemas[static_cast<size_t>(inst.imm)];
                    const uint16_t ob = mp.slot_addr(mp.alloc_slot(std::max<uint32_t>((static_cast<uint32_t>(sch.n_f64) + sch.n_i64) * 4u, 8u)), 0, cur_line);
                    for (uint8_t k = 0; k < sch.n_f64; ++k) mp.emit({.op = MachOp::StoreI32, .lhs = ob, .rhs = imm(sch.f64_offs[k]), .imm32 = static_cast<int32_t>(k * 4u), .py_line = cur_line});
                    for (uint8_t k = 0; k < sch.n_i64; ++k) mp.emit({.op = MachOp::StoreI32, .lhs = ob, .rhs = imm(sch.i64_offs[k]), .imm32 = static_cast<int32_t>((sch.n_f64 + k) * 4u), .py_line = cur_line});
                    rt_guard(reinterpret_cast<void*>(&v16_rt_validate_obj_list), "v16_rt_validate_obj_list",
                             {r(inst.a), cp_u64(reinterpret_cast<uint64_t>(sch.elem_tp), "sch_tp"), ob, imm(sch.n_f64),
                              mp.add_imm(ob, static_cast<int32_t>(sch.n_f64 * 4u), cur_line), imm(sch.n_i64)});
                } else if (inst.sub_op == 4u) {
                    const uint16_t otp = mp.ld_i64(r(inst.a), abi::PYOBJECT_TYPE_OFF, cur_line);
                    mp.br_cmp(CondCode::Ne, ld_u32(otp, abi::PYTYPE_VERSION_TAG_OFF), imm(static_cast<uint32_t>(inst.imm)), bail_target(lbl_bail_type), cur_line);
#if !defined(Py_GIL_DISABLED)
                    if (PyTypeObject* stp = g.type_of(inst.a); stp && (stp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) {
                        mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(r(inst.a), abi::MANAGED_DICT_OFF, cur_line), .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                        mp.emit({.op = MachOp::BranchZero, .lhs = ld_u8(r(inst.a), static_cast<int32_t>(stp->tp_basicsize + abi::PYDICTV_VALID_OFF)), .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                    }
#endif
                } else if (inst.sub_op == 5u) {
                    rt_guard(reinterpret_cast<void*>(&v16_rt_list_all_exact_tuple_i64), "v16_rt_list_all_exact_tuple_i64", {r(inst.a), imm(inst.imm)});
                } else if (inst.sub_op == 6u) {
                    rt_guard(reinterpret_cast<void*>(&v16_rt_dict_all_exact_prim), "v16_rt_dict_all_exact_prim", {r(inst.a)});
                }
                return true;
            case MidOp::GuardI64Range:
                mp.br_cmp_imm(CondCode::Lt, r(inst.a), -inst.imm, bail_target(lbl_bail_ovf), cur_line);
                mp.br_cmp_imm(CondCode::Gt, r(inst.a), inst.imm, bail_target(lbl_bail_ovf), cur_line);
                return true;
            case MidOp::GuardNotNull: {
                const uint16_t ok_l = mp.new_label();
                mp.emit({.op = MachOp::BranchNonZero, .lhs = r(inst.a), .target_label = ok_l, .py_line = cur_line});
                PyObject* nm = (inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.name_table.size()) ? g.name_table[static_cast<size_t>(inst.imm)] : Py_None;
                (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_raise_unbound), "v16_rt_raise_unbound", {const_pyobj(nm, "lname")}, cur_line, true);
                mp.jmp(lbl_callee_exc, cur_line);
                mp.mark(ok_l, cur_line);
                return true;
            }
            case MidOp::GuardMethodUnshad: {
                PyTypeObject* tp = (inst.imm > 0 && static_cast<size_t>(inst.imm) < g.type_table.size()) ? g.type_table[static_cast<size_t>(inst.imm)] : nullptr;
                PyObject* nm = (inst.b < g.name_table.size()) ? g.name_table[inst.b] : nullptr;
                const bool pred = (inst.sub_op == 1u);
                if (tp && !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) && tp->tp_dictoffset == 0) {
                    if (pred) mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 1, .py_line = cur_line});
                    return true;
                }
#if !defined(Py_GIL_DISABLED)
                if (pred && tp && nm) {
                    const uint16_t l_slow = mp.new_label(), l_done = mp.new_label();
                    if (emit_inline_method_unshad(r(inst.a), tp, nm, l_slow)) {
                        mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 1, .py_line = cur_line});
                        mp.jmp(l_done, cur_line);
                        mp.mark_cold(l_slow, cur_line);
                        mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 0, .py_line = cur_line});
                        mp.mark(l_done, cur_line);
                        return true;
                    }
                }
#endif
                if (nm) {
                    const uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_method_unshadowed),
                                                    "v16_rt_method_unshadowed", {r(inst.a), const_pyobj(nm, "mname")}, cur_line);
                    if (pred) mov(dst, ok); else mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                } else if (pred) mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 0, .py_line = cur_line});
                return true;
            }

            case MidOp::UnboxI64: mov(dst, emit_unbox_i64(mp, r(inst.a), ok_slot, bail_target(lbl_bail_type), cur_line)); return true;
            case MidOp::UnboxF64:
                if (inst.sub_op == 1u) {
                    const uint16_t oa = r(inst.a), l_slow = mp.new_label(), l_done = mp.new_label();
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(oa, abi::PYOBJECT_TYPE_OFF, cur_line),
                              cp_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), l_slow, cur_line);
                    movf(dst, mp.ld_f64(oa, abi::PYFLOAT_FVAL_OFF, cur_line));
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_slow, cur_line);
                    const uint16_t errp = mp.slot_addr(ok_slot, 0, cur_line);
                    const uint16_t fv = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_as_f64_total),
                                                    "v16_rt_as_f64_total", {oa, errp}, cur_line, true);
                    mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(errp, 0, cur_line), .target_label = lbl_callee_exc, .py_line = cur_line});
                    movf(dst, fv);
                    mp.mark(l_done, cur_line);
                    return true;
                }
                movf(dst, emit_unbox_f64(mp, r(inst.a), ok_slot, bail_target(lbl_bail_type), cur_line, true));
                return true;
            case MidOp::UnboxBool:
                mp.br_cmp(CondCode::Ne, mp.ld_i64(r(inst.a), abi::PYOBJECT_TYPE_OFF, cur_line),
                          const_pyobj(reinterpret_cast<PyObject*>(&PyBool_Type), "PyBool_Type"), bail_target(lbl_bail_type), cur_line);
                mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = dst, .lhs = r(inst.a), .rhs = const_pyobj(Py_True, "Py_True"), .py_line = cur_line});
                return true;
            case MidOp::BoxI64: {
                if (inst.dst < unbox_ret_src.size() && unbox_ret_src[inst.dst] != INVALID_VAL) return true;
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
                const uint16_t l_slow = mp.new_label();
                const uint16_t sh = mp.add_imm(r(inst.a), static_cast<int32_t>(-rt::SMALL_INT_MIN), cur_line);
                mp.br_cmp_imm(CondCode::Ugt, sh, static_cast<int32_t>(rt::SMALL_INT_MAX - rt::SMALL_INT_MIN), l_slow, cur_line);
                const uint16_t tbl = cp_u64(reinterpret_cast<uint64_t>(rt::fast_small_int_table()), "small_int_tbl");
                mov(dst, mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl, mp.sh_imm(ShiftKind::Shl, sh, 3, cur_line), cur_line), 0, cur_line));
                finish_cold_obj(inst.dst, dst, l_slow, [&] {
                    return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {r(inst.a)}, cur_line, true);
                });
#else
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {r(inst.a)});
#endif
                return true;
            }
            case MidOp::BoxF64:
                if (inst.dst < unbox_ret_src.size() && unbox_ret_src[inst.dst] != INVALID_VAL) return true;
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {r(inst.a)}, MachOp::CallConstPtrBoxF64);
                return true;
            case MidOp::BoxBool:
                mp.emit({.op = MachOp::SelectI64, .dst = dst, .lhs = const_pyobj(Py_True, "Py_True"),
                         .rhs = const_pyobj(Py_False, "Py_False"), .fn_vreg = r(inst.a), .py_line = cur_line});
                return true;
            case MidOp::CvtI64ToF64: mp.emit({.op = MachOp::CvtI64ToF64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line}); return true;
            case MidOp::CvtF64ToPyInt: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_f64_to_int), "v16_rt_f64_to_int", {r(inst.a)}, MachOp::CallConstPtrBoxF64); return true;
            case MidOp::ToBoolPure:
                if (g.vals[inst.a].rep == RepKind::Float64)
                    mp.emit({.op = MachOp::CmpF64, .cond = CondCode::Ne, .dst = dst, .lhs = r(inst.a), .rhs = mp.imm_f64(0.0, cur_line), .py_line = cur_line});
                else mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Ne, .dst = dst, .lhs = r(inst.a), .rhs = imm(0), .py_line = cur_line});
                return true;
            case MidOp::ToBool: {
                const uint16_t oa = r(inst.a);
                if (g.vals[inst.a].rep == RepKind::TaggedVal) {
                    const uint16_t l_obj = mp.new_label(), l_done = mp.new_label();
                    mp.emit({.op = MachOp::BranchZero, .lhs = mp.and_imm(oa, 1, cur_line), .target_label = l_obj, .py_line = cur_line});
                    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Ne, .dst = dst, .lhs = oa, .rhs = imm(1), .py_line = cur_line});
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_obj, cur_line);
                    const uint16_t tv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_truthy), "v16_rt_truthy", {oa}, cur_line, true);
                    mp.br_cmp_imm(CondCode::Lt, tv, 0, lbl_callee_exc, cur_line);
                    mov(dst, tv);
                    mp.mark(l_done, cur_line);
                    return true;
                }
                const uint16_t l_true = mp.new_label(), l_false = mp.new_label(), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.br_cmp(CondCode::Eq, oa, const_pyobj(Py_True, "Py_True"), l_true, cur_line);
                mp.br_cmp(CondCode::Eq, oa, const_pyobj(Py_False, "Py_False"), l_false, cur_line);
                mp.br_cmp(CondCode::Eq, oa, const_pyobj(Py_None, "Py_None"), l_false, cur_line);
                mp.jmp(l_slow, cur_line);
                mp.mark(l_true, cur_line);
                mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 1, .py_line = cur_line});
                mp.jmp(l_done, cur_line);
                mp.mark(l_false, cur_line);
                mp.emit({.op = MachOp::MovImm64, .dst = dst, .imm64 = 0, .py_line = cur_line});
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                const uint16_t tv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_truthy), "v16_rt_truthy", {oa}, cur_line, true);
                mp.br_cmp_imm(CondCode::Lt, tv, 0, lbl_callee_exc, cur_line);
                mov(dst, tv);
                mp.mark(l_done, cur_line);
                return true;
            }
            case MidOp::TagI64: {
                const uint16_t xv = r(inst.a), l_slow = mp.new_label();
                const uint16_t sh = mp.sh_imm(ShiftKind::Shl, xv, 1, cur_line);
                mp.br_cmp_imm(CondCode::Lt, mp.bin_i64(MachOp::XorI64, xv, sh, cur_line), 0, l_slow, cur_line);
                mov(dst, mp.bin_i64(MachOp::OrI64, sh, imm(1), cur_line));
                finish_cold_obj(inst.dst, dst, l_slow, [&] {
                    return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {xv}, cur_line, true);
                });
                return true;
            }
            case MidOp::TagPyObj: {
                const uint16_t oa = r(inst.a);
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
                const uint16_t l_not_int = mp.new_label(), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.br_cmp(CondCode::Ne, mp.ld_i64(oa, abi::PYOBJECT_TYPE_OFF, cur_line),
                          cp_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type"), l_not_int, cur_line);
                const uint16_t lv_tag = mp.ld_i64(oa, abi::PYLONG_LV_TAG_OFF, cur_line);
                mp.br_cmp_imm(CondCode::Uge, lv_tag, 16, l_slow, cur_line);
                const uint16_t d0 = ld_u32(oa, abi::PYLONG_OB_DIGIT_OFF);
                const uint16_t is_zero = cmp_i64(CondCode::Eq, mp.and_imm(lv_tag, 3, cur_line), imm(1));
                const uint16_t is_neg = cmp_i64(CondCode::Eq, mp.and_imm(lv_tag, 3, cur_line), imm(2));
                const uint16_t neg_d0 = mp.new_vreg(false);
                mp.emit({.op = MachOp::NegI64, .dst = neg_d0, .lhs = d0, .py_line = cur_line});
                const uint16_t sval = sel_i64(is_zero, imm(0), sel_i64(is_neg, neg_d0, d0));
                mov(dst, mp.bin_i64(MachOp::OrI64, mp.sh_imm(ShiftKind::Shl, sval, 1, cur_line), imm(1), cur_line));
                mp.jmp(l_done, cur_line);
                mp.mark(l_not_int, cur_line);
                emit_inline_incref(oa, false, false);
                mov(dst, oa);
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                const uint16_t cv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_tag_pyobj), "v16_rt_tag_pyobj", {oa}, cur_line, true);
                mov(dst, cv);
                mp.mark(l_done, cur_line);
                commit_owned_def(inst.dst, dst);
#else
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_tag_pyobj), "v16_rt_tag_pyobj", {oa});
#endif
                return true;
            }
            case MidOp::BoxTagged: {
                const uint16_t tv = r(inst.a);
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
                const uint16_t l_ptr = mp.new_label(), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.emit({.op = MachOp::BranchZero, .lhs = mp.and_imm(tv, 1, cur_line), .target_label = l_ptr, .py_line = cur_line});
                const uint16_t iv = mp.sh_imm(ShiftKind::Sar, tv, 1, cur_line);
                const uint16_t sh = mp.add_imm(iv, static_cast<int32_t>(-rt::SMALL_INT_MIN), cur_line);
                mp.br_cmp_imm(CondCode::Ugt, sh, static_cast<int32_t>(rt::SMALL_INT_MAX - rt::SMALL_INT_MIN), l_slow, cur_line);
                const uint16_t tbl = cp_u64(reinterpret_cast<uint64_t>(rt::fast_small_int_table()), "small_int_tbl");
                mov(dst, mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl, mp.sh_imm(ShiftKind::Shl, sh, 3, cur_line), cur_line), 0, cur_line));
                mp.jmp(l_done, cur_line);
                mp.mark(l_ptr, cur_line);
                emit_inline_incref(tv, false, false);
                mov(dst, tv);
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                const uint16_t ov = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {iv}, cur_line, true);
                mp.emit({.op = MachOp::BranchZero, .lhs = ov, .target_label = lbl_callee_exc, .py_line = cur_line});
                mov(dst, ov);
                mp.mark(l_done, cur_line);
                commit_owned_def(inst.dst, dst);
#else
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_box_tagged), "v16_rt_box_tagged", {tv});
#endif
                return true;
            }
            case MidOp::TaggedBinOp: {
                const uint16_t av = r(inst.a), bv = r(inst.b), l_slow = mp.new_label();
                const int base = (inst.sub_op >= 13u && inst.sub_op <= 25u) ? (static_cast<int>(inst.sub_op) - 13) : static_cast<int>(inst.sub_op);
                const bool inline_ok = (base == 0 || base == 1 || base == 3 || base == 5 || base == 7 || base == 9 || base == 10 || base == 12 || base == 27 || base == 28);
                if (!inline_ok) {
                    rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_tagged_binop_cold), "v16_rt_tagged_binop_cold", {av, bv, imm(inst.sub_op)});
                    return true;
                }
                const uint16_t both = mp.and_imm(mp.bin_i64(MachOp::AndI64, av, bv, cur_line), 1, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = both, .target_label = l_slow, .py_line = cur_line});
                if (base == 0 || base == 10) {
                    const uint16_t be = mp.add_imm(bv, -1, cur_line);
                    mp.emit({.op = (base == 0) ? MachOp::AddI64Ovf : MachOp::SubI64Ovf, .dst = dst, .lhs = av, .rhs = be, .target_label = l_slow, .py_line = cur_line});
                } else if (base == 5) {
                    const uint16_t ax = mp.sh_imm(ShiftKind::Sar, av, 1, cur_line), be = mp.add_imm(bv, -1, cur_line), prod = mp.new_vreg(false);
                    mp.emit({.op = MachOp::MulI64Ovf, .dst = prod, .lhs = ax, .rhs = be, .target_label = l_slow, .py_line = cur_line});
                    mov(dst, mp.bin_i64(MachOp::OrI64, prod, imm(1), cur_line));
                } else if (base == 1) {
                    mov(dst, mp.bin_i64(MachOp::AndI64, av, bv, cur_line));
                } else if (base == 7) {
                    mov(dst, mp.bin_i64(MachOp::OrI64, av, bv, cur_line));
                } else if (base == 12) {
                    mov(dst, mp.bin_i64(MachOp::OrI64, mp.bin_i64(MachOp::XorI64, av, bv, cur_line), imm(1), cur_line));
                } else if (base == 3) {
                    const uint16_t sh = mp.sh_imm(ShiftKind::Sar, bv, 1, cur_line);
                    mp.br_cmp_imm(CondCode::Ugt, sh, 61, l_slow, cur_line);
                    const uint16_t ae = mp.and_imm(av, ~int64_t{1}, cur_line);
                    const uint16_t sv = mp.bin_i64(MachOp::ShlI64, ae, sh, cur_line);
                    mp.br_cmp(CondCode::Ne, mp.bin_i64(MachOp::SarI64, sv, sh, cur_line), ae, l_slow, cur_line);
                    mov(dst, mp.bin_i64(MachOp::OrI64, sv, imm(1), cur_line));
                } else if (base == 9) {
                    const uint16_t sh = mp.sh_imm(ShiftKind::Sar, bv, 1, cur_line);
                    mp.br_cmp_imm(CondCode::Lt, sh, 0, l_slow, cur_line);
                    const uint16_t csh = sel_i64(cmp_i64(CondCode::Gt, sh, imm(63)), imm(63), sh);
                    mov(dst, mp.bin_i64(MachOp::OrI64, mp.bin_i64(MachOp::SarI64, av, csh, cur_line), imm(1), cur_line));
                } else {
                    mov(dst, sel_i64(cmp_i64((base == 27) ? CondCode::Lt : CondCode::Gt, av, bv), av, bv));
                }
                finish_cold_obj(inst.dst, dst, l_slow, [&] {
                    return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_tagged_binop_cold),
                                       "v16_rt_tagged_binop_cold", {av, bv, imm(inst.sub_op)}, cur_line, true);
                });
                return true;
            }
            case MidOp::TaggedUnaryOp: {
                const uint16_t av = r(inst.a), l_slow = mp.new_label();
                mp.emit({.op = MachOp::BranchZero, .lhs = mp.and_imm(av, 1, cur_line), .target_label = l_slow, .py_line = cur_line});
                if (inst.sub_op == 1u) {
                    mov(dst, mp.bin_i64(MachOp::OrI64, mp.bin_i64(MachOp::XorI64, av, imm(-1), cur_line), imm(1), cur_line));
                } else if (inst.sub_op == 0u) {
                    mp.emit({.op = MachOp::SubI64Ovf, .dst = dst, .lhs = imm(2), .rhs = av, .target_label = l_slow, .py_line = cur_line});
                } else {
                    const uint16_t neg_v = mp.new_vreg(false);
                    mp.emit({.op = MachOp::SubI64Ovf, .dst = neg_v, .lhs = imm(2), .rhs = av, .target_label = l_slow, .py_line = cur_line});
                    mov(dst, sel_i64(cmp_i64(CondCode::Lt, av, imm(0)), neg_v, av));
                }
                finish_cold_obj(inst.dst, dst, l_slow, [&] {
                    return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_tagged_unary_cold),
                                       "v16_rt_tagged_unary_cold", {av, imm(inst.sub_op)}, cur_line, true);
                });
                return true;
            }
            case MidOp::TaggedCmp: {
                const uint16_t av = r(inst.a), bv = r(inst.b), l_slow = mp.new_label(), l_done = mp.new_label();
                const uint16_t both = mp.and_imm(mp.bin_i64(MachOp::AndI64, av, bv, cur_line), 1, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = both, .target_label = l_slow, .py_line = cur_line});
                mp.emit({.op = MachOp::CmpI64, .cond = static_cast<CondCode>(inst.sub_op), .dst = dst, .lhs = av, .rhs = bv, .py_line = cur_line});
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                static constexpr int K_CC_TO_PY[6] = {Py_EQ, Py_NE, Py_LT, Py_LE, Py_GT, Py_GE};
                const int py_op = (inst.sub_op < 6u) ? K_CC_TO_PY[inst.sub_op] : Py_EQ;
                const uint16_t cr = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_tagged_cmp_cold),
                                                "v16_rt_tagged_cmp_cold", {av, bv, imm(py_op)}, cur_line, true);
                mp.br_cmp_imm(CondCode::Lt, cr, 0, lbl_callee_exc, cur_line);
                mov(dst, cr);
                mp.mark(l_done, cur_line);
                return true;
            }
            case MidOp::UnboxIndexTotal: {
                const uint16_t tv = r(inst.a), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.emit({.op = MachOp::BranchZero, .lhs = mp.and_imm(tv, 1, cur_line), .target_label = l_slow, .py_line = cur_line});
                mov(dst, mp.sh_imm(ShiftKind::Sar, tv, 1, cur_line));
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                const uint16_t errp = mp.slot_addr(ok_slot, 0, cur_line);
                const uint16_t iv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_unbox_index_total),
                                                "v16_rt_unbox_index_total", {tv, errp}, cur_line, true);
                mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(errp, 0, cur_line), .target_label = lbl_callee_exc, .py_line = cur_line});
                mov(dst, iv);
                mp.mark(l_done, cur_line);
                return true;
            }

            // Unboxed Int64 ALU
            case MidOp::FloorDivI64: {
                mp.emit({.op = MachOp::BranchZero, .lhs = r(inst.b), .target_label = raise_target(RaiseKind::Div0), .py_line = cur_line});
                const bool not_m1 = inst.b < g.vals.size() && (g.vals[inst.b].flags & val_flags::VF_CONST_VAL) != 0u &&
                    g.vals[inst.b].extra_id < g.const_i64_pool.size() && g.const_i64_pool[g.vals[inst.b].extra_id] != -1;
                if (!not_m1) {
                    const uint16_t ok_fd = mp.new_label();
                    mp.br_cmp_imm(CondCode::Ne, r(inst.b), -1, ok_fd, cur_line);
                    mp.br_cmp(CondCode::Eq, r(inst.a), cp_u64(static_cast<uint64_t>(INT64_MIN), "I64_MIN"), bail_target(lbl_bail_ovf), cur_line);
                    mp.mark(ok_fd, cur_line);
                }
                mov(dst, emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_floordiv_i64), "v16_rt_floordiv_i64", {r(inst.a), r(inst.b)}, cur_line));
                return true;
            }
            case MidOp::ModI64:
                mp.emit({.op = MachOp::BranchZero, .lhs = r(inst.b), .target_label = raise_target(RaiseKind::Div0), .py_line = cur_line});
                mov(dst, emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_mod_i64), "v16_rt_mod_i64", {r(inst.a), r(inst.b)}, cur_line));
                return true;
            case MidOp::ShlI64: {
                mp.br_cmp_imm(CondCode::Lt, r(inst.b), 0, raise_target(RaiseKind::NegSh), cur_line);
                mp.br_cmp_imm(CondCode::Ge, r(inst.b), 63, bail_target(lbl_bail_ovf), cur_line);
                const uint16_t shv = mp.bin_i64(MachOp::ShlI64, r(inst.a), r(inst.b), cur_line);
                mp.br_cmp(CondCode::Ne, mp.bin_i64(MachOp::SarI64, shv, r(inst.b), cur_line), r(inst.a), bail_target(lbl_bail_ovf), cur_line);
                mov(dst, shv);
                return true;
            }
            case MidOp::SarI64:
                mp.br_cmp_imm(CondCode::Lt, r(inst.b), 0, raise_target(RaiseKind::NegSh), cur_line);
                mp.emit({.op = MachOp::SarI64, .dst = dst, .lhs = r(inst.a),
                         .rhs = sel_i64(cmp_i64(CondCode::Gt, r(inst.b), imm(63)), imm(63), r(inst.b)), .py_line = cur_line});
                return true;
            case MidOp::NegI64: mp.emit({.op = MachOp::NegI64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line}); return true;
            case MidOp::NegI64Ovf:
                mp.br_cmp(CondCode::Eq, r(inst.a), cp_u64(static_cast<uint64_t>(INT64_MIN), "I64_MIN"), bail_target(lbl_bail_ovf), cur_line);
                mp.emit({.op = MachOp::NegI64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line});
                return true;
            case MidOp::AbsI64:
            case MidOp::AbsI64Ovf: {
                if (inst.op == MidOp::AbsI64Ovf) mp.br_cmp(CondCode::Eq, r(inst.a), cp_u64(static_cast<uint64_t>(INT64_MIN), "I64_MIN"), bail_target(lbl_bail_ovf), cur_line);
                const uint16_t neg = mp.new_vreg(false);
                mp.emit({.op = MachOp::NegI64, .dst = neg, .lhs = r(inst.a), .py_line = cur_line});
                mp.emit({.op = MachOp::SelectI64, .dst = dst, .lhs = neg, .rhs = r(inst.a), .fn_vreg = cmp_i64(CondCode::Lt, r(inst.a), imm(0)), .py_line = cur_line});
                return true;
            }
            case MidOp::InvertI64: mp.emit({.op = MachOp::XorI64, .dst = dst, .lhs = r(inst.a), .rhs = imm(-1), .py_line = cur_line}); return true;
            case MidOp::MinI64:
            case MidOp::MaxI64:
                mp.emit({.op = MachOp::SelectI64, .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b),
                         .fn_vreg = cmp_i64((inst.op == MidOp::MinI64) ? CondCode::Lt : CondCode::Gt, r(inst.a), r(inst.b)), .py_line = cur_line});
                return true;
            case MidOp::CmpI64: mp.emit({.op = MachOp::CmpI64, .cond = static_cast<CondCode>(inst.sub_op), .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b), .py_line = cur_line}); return true;

            // Unboxed IEEE-754 Float64 ALU
            case MidOp::DivF64:
                mp.br_fcmp(CondCode::Eq, r(inst.b), mp.imm_f64(0.0, cur_line), raise_target(RaiseKind::Div0), cur_line);
                mp.emit({.op = MachOp::DivF64, .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b), .py_line = cur_line});
                return true;
            case MidOp::FloorDivF64:
                mp.br_fcmp(CondCode::Eq, r(inst.b), mp.imm_f64(0.0, cur_line), raise_target(RaiseKind::Div0), cur_line);
                movf(dst, emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_float_floordiv), "v16_rt_float_floordiv", {r(inst.a), r(inst.b)}, cur_line));
                return true;
            case MidOp::PowF64: {
                const uint16_t stp = mp.slot_addr(ok_slot, 0, cur_line);
                const uint16_t pv = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_pow_f64), "v16_rt_pow_f64", {r(inst.a), r(inst.b), stp}, cur_line);
                const uint16_t st = mp.ld_i64(stp, 0, cur_line);
                mp.br_cmp_imm(CondCode::Eq, st, 1, lbl_callee_exc, cur_line);
                mp.br_cmp_imm(CondCode::Eq, st, 2, bail_target(lbl_bail_type), cur_line);
                movf(dst, pv);
                return true;
            }
            case MidOp::NegF64: mp.emit({.op = MachOp::NegF64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line}); return true;
            case MidOp::AbsF64: mp.emit({.op = MachOp::AbsF64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line}); return true;
            case MidOp::SqrtF64:
                mp.br_fcmp(CondCode::Lt, r(inst.a), mp.imm_f64(0.0, cur_line), raise_target(RaiseKind::Dom), cur_line);
                mp.emit({.op = MachOp::SqrtF64, .dst = dst, .lhs = r(inst.a), .py_line = cur_line});
                return true;
            case MidOp::MinF64:
            case MidOp::MaxF64: {
                const uint16_t c = mp.new_vreg(false);
                mp.emit({.op = MachOp::CmpF64, .cond = (inst.op == MidOp::MinF64) ? CondCode::Lt : CondCode::Gt,
                         .dst = c, .lhs = r(inst.b), .rhs = r(inst.a), .py_line = cur_line});
                mp.emit({.op = MachOp::SelectF64, .dst = dst, .lhs = r(inst.b), .rhs = r(inst.a), .fn_vreg = c, .py_line = cur_line});
                return true;
            }
            case MidOp::CmpF64: mp.emit({.op = MachOp::CmpF64, .cond = static_cast<CondCode>(inst.sub_op), .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b), .py_line = cur_line}); return true;
            case MidOp::CallLibm1:
            case MidOp::CallLibm2: {
                const auto lid = static_cast<LibmId>(inst.sub_op);
                if (lid == LibmId::Pow) {
                    const uint16_t errp = mp.slot_addr(ok_slot, 0, cur_line);
                    const uint16_t pv = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_math_pow),
                                                    "v16_rt_math_pow", {r(inst.a), r(inst.b), errp}, cur_line);
                    mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(errp, 0, cur_line), .target_label = lbl_callee_exc, .py_line = cur_line});
                    movf(dst, pv);
                    return true;
                }
                void* fp = libm_func_ptr(lid);
                if (!fp) return false;
                const uint16_t pos_inf = mp.imm_f64(std::numeric_limits<double>::infinity(), cur_line);
                if (lid == LibmId::Log) {
                    mp.br_fcmp(CondCode::Le, r(inst.a), mp.imm_f64(0.0, cur_line), raise_target(RaiseKind::Dom), cur_line);
                } else if (lid == LibmId::Sin || lid == LibmId::Cos || lid == LibmId::Tan) {
                    const uint16_t ax = mp.new_vreg(true);
                    mp.emit({.op = MachOp::AbsF64, .dst = ax, .lhs = r(inst.a), .py_line = cur_line});
                    mp.br_fcmp(CondCode::Eq, ax, pos_inf, raise_target(RaiseKind::Dom), cur_line);
                }
                const uint16_t res = (inst.op == MidOp::CallLibm1)
                    ? emit_c_call(mp, MachOp::CallConstPtrF64, fp, "libm1", {r(inst.a)}, cur_line)
                    : emit_c_call(mp, MachOp::CallConstPtrF64, fp, "libm2", {r(inst.a), r(inst.b)}, cur_line);
                if (lid == LibmId::Exp) {
                    const uint16_t ok_exp = mp.new_label();
                    mp.br_fcmp(CondCode::Ne, res, pos_inf, ok_exp, cur_line);
                    mp.br_fcmp(CondCode::Ne, r(inst.a), pos_inf, raise_target(RaiseKind::Ovf), cur_line);
                    mp.mark(ok_exp, cur_line);
                }
                movf(dst, res);
                return true;
            }

            // Generic Python operations
            case MidOp::PyBinOp: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_binop), "v16_rt_binop", {imm(inst.sub_op), r(inst.a), r(inst.b)}); return true;
            case MidOp::PyUnaryNeg:
            case MidOp::PyUnaryInv:
                rt_obj(inst.dst, dst, (inst.op == MidOp::PyUnaryNeg) ? reinterpret_cast<void*>(&v16_rt_unary_neg) : reinterpret_cast<void*>(&v16_rt_unary_inv), "v16_rt_unary", {r(inst.a)});
                return true;
            case MidOp::PyRichCmp:
                if ((inst.sub_op & 16) != 0) rt_neg_exc(dst, reinterpret_cast<void*>(&v16_rt_richcmp), "v16_rt_richcmp", {r(inst.a), r(inst.b), imm(inst.sub_op & 7)});
                else rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_richcmp_obj), "v16_rt_richcmp_obj", {r(inst.a), r(inst.b), imm(inst.sub_op & 7)});
                return true;
            case MidOp::PyIsOp: mp.emit({.op = MachOp::CmpI64, .cond = inst.sub_op ? CondCode::Ne : CondCode::Eq, .dst = dst, .lhs = r(inst.a), .rhs = r(inst.b), .py_line = cur_line}); return true;
            case MidOp::PyContainsOp: rt_neg_exc(dst, reinterpret_cast<void*>(&v16_rt_contains), "v16_rt_contains", {r(inst.a), r(inst.b), imm(inst.sub_op)}); return true;
            case MidOp::PyIsInstance: rt_neg_exc(dst, reinterpret_cast<void*>(&v16_rt_isinstance), "v16_rt_isinstance", {r(inst.a), r(inst.b)}); return true;
            case MidOp::SeqLenFast:
                if (g.vals[inst.a].rep == RepKind::Span)
                    mp.emit({.op = MachOp::LoadI64, .dst = dst, .lhs = span_slot_ptr(inst.a), .imm32 = static_cast<int32_t>(offsetof(ExternalSpanView, len)), .py_line = cur_line});
                else mp.emit({.op = MachOp::LoadI64, .dst = dst, .lhs = r(inst.a), .imm32 = abi::PYVAR_SIZE_OFF, .py_line = cur_line});
                return true;
            case MidOp::PyLen: rt_neg_exc(dst, reinterpret_cast<void*>(&PyObject_Length), "PyObject_Length", {r(inst.a)}); return true;
            case MidOp::PyGetIter: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_get_iter), "v16_rt_get_iter", {r(inst.a)}); return true;
            case MidOp::PyIterNext: {
                const uint16_t ov = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_iter_next), "v16_rt_iter_next", {r(inst.a)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = ov, .target_label = lbl_callee_exc, .py_line = cur_line});
                mov(dst, ov);
                if (inst.dst < val_pyslot.size() && val_pyslot[inst.dst] >= 0) {
                    const uint16_t sk = mp.new_label();
                    mp.br_cmp_imm(CondCode::Eq, ov, 1, sk, cur_line);
                    commit_owned_def(inst.dst, dst);
                    mp.mark(sk, cur_line);
                }
                return true;
            }
            case MidOp::PyUnpackSeq: {
                const uint16_t seq_v = r(inst.a);
#if !defined(Py_GIL_DISABLED)
                if (inst.c >= 1u && inst.c <= 8u) {
                    const uint16_t l_slow = mp.new_label(), l_done = mp.new_label();
                    mp.br_cmp(CondCode::Ne, mp.ld_i64(seq_v, abi::PYOBJECT_TYPE_OFF, cur_line),
                              cp_u64(reinterpret_cast<uint64_t>(&PyTuple_Type), "PyTuple_Type"), l_slow, cur_line);
                    mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(seq_v, abi::PYVAR_SIZE_OFF, cur_line), static_cast<int32_t>(inst.c), l_slow, cur_line);
                    for (uint16_t k = 0; k < inst.c; ++k) {
                        const uint16_t iv = mp.ld_i64(seq_v, abi::PYTUPLE_ITEM_OFF + static_cast<int32_t>(k * 8u), cur_line);
                        emit_inline_incref(iv, false);
                        mov(val_vreg[g.op_args[inst.b + k]], iv);
                    }
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_slow, cur_line);
                    const uint16_t out_p = mp.slot_addr(vc_slot, 0, cur_line);
                    rt_ok(reinterpret_cast<void*>(&v16_rt_unpack_seq), "v16_rt_unpack_seq", {seq_v, out_p, imm(inst.c)}, true);
                    for (uint16_t k = 0; k < inst.c; ++k) mov(val_vreg[g.op_args[inst.b + k]], mp.ld_i64(out_p, static_cast<int32_t>(k * 8u), cur_line));
                    mp.mark(l_done, cur_line);
                    for (uint16_t k = 0; k < inst.c; ++k) commit_owned_def(g.op_args[inst.b + k], val_vreg[g.op_args[inst.b + k]]);
                    return true;
                }
#endif
                const uint16_t out_p = mp.slot_addr(vc_slot, 0, cur_line);
                rt_ok(reinterpret_cast<void*>(&v16_rt_unpack_seq), "v16_rt_unpack_seq", {seq_v, out_p, imm(inst.c)});
                for (uint16_t k = 0; k < inst.c; ++k) {
                    const ValId ov = g.op_args[inst.b + k];
                    mov(val_vreg[ov], mp.ld_i64(out_p, static_cast<int32_t>(k * 8u), cur_line));
                    commit_owned_def(ov, val_vreg[ov]);
                }
                return true;
            }
            case MidOp::PyLoadGlobal:
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_load_global), "v16_rt_load_global",
                       {const_pyobj(g.root_fn->func_globals, "globals"), const_pyobj(g.root_fn->func_builtins, "builtins"),
                        const_pyobj(g.name_table[static_cast<size_t>(inst.imm)], "gname")});
                return true;
            case MidOp::PyStoreGlobal:
                rt_ok(reinterpret_cast<void*>(&v16_rt_store_global), "v16_rt_store_global",
                      {const_pyobj(g.root_fn->func_globals, "globals"), const_pyobj(g.name_table[static_cast<size_t>(inst.imm)], "gname"), r(inst.a)});
                return true;
            case MidOp::PyLoadDeref: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_load_deref), "v16_rt_load_deref", {v_ctx, imm(inst.imm)}); return true;
            case MidOp::PyMakeFunction: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_make_function), "v16_rt_make_function", {r(inst.a), const_pyobj(g.root_fn->func_globals, "globals")}); return true;
            case MidOp::PyBuildTuple:
            case MidOp::PyBuildList:
            case MidOp::PyBuildSet:
            case MidOp::PyBuildMap: {
                const uint16_t arr_p = pack_vc_args(inst.a, (inst.op == MidOp::PyBuildMap) ? static_cast<uint32_t>(inst.b) * 2u : inst.b);
                void* fn_p = (inst.op == MidOp::PyBuildTuple) ? reinterpret_cast<void*>(&v16_rt_build_tuple)
                           : (inst.op == MidOp::PyBuildList)  ? reinterpret_cast<void*>(&v16_rt_build_list)
                           : (inst.op == MidOp::PyBuildSet)   ? reinterpret_cast<void*>(&v16_rt_build_set)
                                                              : reinterpret_cast<void*>(&v16_rt_build_map);
                rt_obj(inst.dst, dst, fn_p, "v16_rt_build", {arr_p, imm(inst.b)});
                return true;
            }
            case MidOp::PyBuildSlice: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_build_slice), "v16_rt_build_slice", {r(inst.a), r(inst.b), r(inst.c)}); return true;
            case MidOp::PyBinarySlice: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_binary_slice), "v16_rt_binary_slice", {r(inst.a), r(inst.b), r(inst.c)}); return true;
            case MidOp::PyStoreSlice: rt_ok(reinterpret_cast<void*>(&v16_rt_store_slice), "v16_rt_store_slice", {r(g.op_args[inst.a]), r(g.op_args[inst.a + 1u]), r(g.op_args[inst.a + 2u]), r(g.op_args[inst.a + 3u])}); return true;
            case MidOp::PyDelSubscr: rt_ok(reinterpret_cast<void*>(&v16_rt_del_subscr), "v16_rt_del_subscr", {r(inst.a), r(inst.b)}); return true;
            case MidOp::PyDelAttr: rt_ok(reinterpret_cast<void*>(&v16_rt_del_attr), "v16_rt_del_attr", {r(inst.a), const_pyobj(g.name_table[static_cast<size_t>(inst.imm)], "aname")}); return true;
            case MidOp::PyListAppend: {
#if !defined(Py_GIL_DISABLED)
                const uint16_t lv = r(inst.a), vv = r(inst.b), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.br_cmp(CondCode::Ne, mp.ld_i64(lv, abi::PYOBJECT_TYPE_OFF, cur_line),
                          cp_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type"), l_slow, cur_line);
                const uint16_t sz = mp.ld_i64(lv, abi::PYVAR_SIZE_OFF, cur_line);
                mp.br_cmp(CondCode::Ge, sz, mp.ld_i64(lv, static_cast<int32_t>(offsetof(PyListObject, allocated)), cur_line), l_slow, cur_line);
                emit_inline_incref(vv, false);
                const uint16_t items = mp.ld_i64(lv, abi::PYLIST_ITEM_OFF, cur_line);
                mp.st_i64(mp.bin_i64(MachOp::AddI64, items, mp.sh_imm(ShiftKind::Shl, sz, 3, cur_line), cur_line), 0, vv, cur_line);
                mp.st_i64(lv, abi::PYVAR_SIZE_OFF, mp.add_imm(sz, 1, cur_line), cur_line);
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                rt_ok(reinterpret_cast<void*>(&v16_rt_list_append), "v16_rt_list_append", {lv, vv}, true);
                mp.mark(l_done, cur_line);
                return true;
#else
                rt_ok(reinterpret_cast<void*>(&v16_rt_list_append), "v16_rt_list_append", {r(inst.a), r(inst.b)});
                return true;
#endif
            }
            case MidOp::PyBytearrayAppend: {
                if (inst.sub_op == 1u) {
                    rt_ok(reinterpret_cast<void*>(&v16_rt_bytearray_append_any), "v16_rt_bytearray_append_any", {r(inst.a), r(inst.b)});
                    return true;
                }
#if !defined(Py_GIL_DISABLED)
                const uint16_t bav = r(inst.a), bv = r(inst.b), l_slow = mp.new_label(), l_done = mp.new_label();
                mp.br_cmp(CondCode::Ne, mp.ld_i64(bav, abi::PYOBJECT_TYPE_OFF, cur_line),
                          cp_u64(reinterpret_cast<uint64_t>(&PyByteArray_Type), "PyByteArray_Type"), l_slow, cur_line);
                mp.br_cmp_imm(CondCode::Ugt, bv, 255, l_slow, cur_line);
                mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(bav, static_cast<int32_t>(offsetof(PyByteArrayObject, ob_exports)), cur_line),
                         .target_label = l_slow, .py_line = cur_line});
                const uint16_t sz = mp.ld_i64(bav, abi::PYVAR_SIZE_OFF, cur_line);
                const uint16_t nsz = mp.add_imm(sz, 1, cur_line);
                mp.br_cmp(CondCode::Ge, nsz, mp.ld_i64(bav, static_cast<int32_t>(offsetof(PyByteArrayObject, ob_alloc)), cur_line), l_slow, cur_line);
                const uint16_t ptr = mp.bin_i64(MachOp::AddI64, mp.ld_i64(bav, abi::PYBYTEARRAY_START_OFF, cur_line), sz, cur_line);
                mp.emit({.op = MachOp::StoreU8, .lhs = ptr, .rhs = bv, .imm32 = 0, .py_line = cur_line});
                mp.emit({.op = MachOp::StoreU8, .lhs = ptr, .rhs = imm(0), .imm32 = 1, .py_line = cur_line});
                mp.st_i64(bav, abi::PYVAR_SIZE_OFF, nsz, cur_line);
                mp.jmp(l_done, cur_line);
                mp.mark_cold(l_slow, cur_line);
                rt_ok(reinterpret_cast<void*>(&v16_rt_bytearray_append), "v16_rt_bytearray_append", {bav, bv}, true);
                mp.mark(l_done, cur_line);
                return true;
#else
                rt_ok(reinterpret_cast<void*>(&v16_rt_bytearray_append), "v16_rt_bytearray_append", {r(inst.a), r(inst.b)});
                return true;
#endif
            }
            case MidOp::PyListPop:
                if (inst.imm == 0) rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_list_pop_last), "v16_rt_list_pop_last", {r(inst.a)});
                else rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_list_pop_idx), "v16_rt_list_pop_idx", {r(inst.a), r(inst.b)});
                return true;
            case MidOp::PySetAdd: rt_ok(reinterpret_cast<void*>(&v16_rt_set_add), "v16_rt_set_add", {r(inst.a), r(inst.b)}); return true;
            case MidOp::PyMapAdd: rt_ok(reinterpret_cast<void*>(&v16_rt_map_add), "v16_rt_map_add", {r(inst.a), r(inst.b), r(inst.c)}); return true;

            // Attributes, containers, and ExternalSpans
            case MidOp::LoadAttrPic: {
                AttrPicSite* site = alloc_attr_pic(g.attr_sites[static_cast<size_t>(inst.imm)], false);
                const uint16_t obj_v = r(inst.a), sp = cp_u64(reinterpret_cast<uint64_t>(site), "attr_pic");
#if !defined(Py_GIL_DISABLED)
                const bool fast_inline = (site->fast_i16_tp != nullptr && site->entries[0].kind == 1u);
                const bool fast_swar = (!fast_inline && site->entries[0].kind == 3u && site->entries[0].swar_shape != nullptr);
                if (fast_inline) {
                    const uint16_t l_slow = mp.new_label();
                    const uint16_t fv = emit_inline_pic_guard(obj_v, site, l_slow);
                    emit_inline_incref(fv, false);
                    mov(dst, fv);
                    finish_cold_obj(inst.dst, dst, l_slow, [&] {
                        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_pic_getattr), "v16_rt_pic_getattr", {obj_v, sp, imm(0)}, cur_line, true);
                    });
                    return true;
                }
                if (fast_swar && (inst.sub_op == 1u || inst.sub_op == 2u)) {
                    const auto* shape = static_cast<const swar::SwarShapeDescriptor*>(site->entries[0].swar_shape);
                    const uint16_t sidx = site->entries[0].slot_idx;
                    emit_swar_slot_guard(obj_v, site->entries[0].tp, site->entries[0].tp_ver, shape->shape_id, sidx,
                                         (inst.sub_op == 2u) ? abi::SwarTag::Float64 : abi::SwarTag::Int64, bail_target(lbl_bail_type));
                    const int32_t soff = abi::PYOBJECT_SIZE + 16 + static_cast<int32_t>(sidx) * 8;
                    if (inst.sub_op == 2u) movf(dst, mp.ld_f64(obj_v, soff, cur_line));
                    else mov(dst, mp.ld_i64(obj_v, soff, cur_line));
                    return true;
                }
                if (fast_swar) {
                    const auto* shape = static_cast<const swar::SwarShapeDescriptor*>(site->entries[0].swar_shape);
                    const uint16_t sidx = site->entries[0].slot_idx;
                    const uint16_t l_slow = mp.new_label(), l_chk_int = mp.new_label(), l_box_i64 = mp.new_label(), l_done = mp.new_label();
                    const uint16_t ob_tp = mp.ld_i64(obj_v, abi::PYOBJECT_TYPE_OFF, cur_line);
                    mp.br_cmp(CondCode::Ne, ob_tp, cp_u64(reinterpret_cast<uint64_t>(site->entries[0].tp), "swar_tp"), l_slow, cur_line);
                    mp.br_cmp(CondCode::Ne, ld_u32(ob_tp, abi::PYTYPE_VERSION_TAG_OFF), imm(static_cast<int64_t>(site->entries[0].tp_ver)), l_slow, cur_line);
                    mp.br_cmp(CondCode::Ne, ld_u32(obj_v, abi::PYOBJECT_SIZE + 4), imm(static_cast<int64_t>(shape->shape_id)), l_slow, cur_line);
                    mp.emit({.op = MachOp::BranchNonZero, .lhs = mp.ld_i64(obj_v, abi::MANAGED_DICT_OFF, cur_line), .target_label = l_slow, .py_line = cur_line});
                    const uint16_t tags = mp.ld_i64(obj_v, abi::PYOBJECT_SIZE + 8, cur_line);
                    const uint16_t tag = mp.and_imm((sidx > 0u) ? mp.sh_imm(ShiftKind::ShrU, tags, static_cast<int32_t>(sidx * 2u), cur_line) : tags, 3, cur_line);
                    const uint16_t raw = mp.ld_i64(obj_v, abi::PYOBJECT_SIZE + 16 + static_cast<int32_t>(sidx) * 8, cur_line);
                    mp.br_cmp_imm(CondCode::Ne, tag, static_cast<int32_t>(abi::SwarTag::PyObj), l_chk_int, cur_line);
                    emit_inline_incref(raw, false);
                    mov(dst, raw);
                    mp.jmp(l_done, cur_line);
                    mp.mark(l_chk_int, cur_line);
                    mp.br_cmp_imm(CondCode::Ne, tag, static_cast<int32_t>(abi::SwarTag::Int64), l_slow, cur_line);
                    const uint16_t sh = mp.add_imm(raw, static_cast<int32_t>(-rt::SMALL_INT_MIN), cur_line);
                    mp.br_cmp_imm(CondCode::Ugt, sh, static_cast<int32_t>(rt::SMALL_INT_MAX - rt::SMALL_INT_MIN), l_box_i64, cur_line);
                    const uint16_t tbl = cp_u64(reinterpret_cast<uint64_t>(rt::fast_small_int_table()), "small_int_tbl");
                    mov(dst, mp.ld_i64(mp.bin_i64(MachOp::AddI64, tbl, mp.sh_imm(ShiftKind::Shl, sh, 3, cur_line), cur_line), 0, cur_line));
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_box_i64, cur_line);
                    const uint16_t bi = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {raw}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = bi, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mov(dst, bi);
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_slow, cur_line);
                    const uint16_t ov = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_pic_getattr), "v16_rt_pic_getattr", {obj_v, sp, imm(0)}, cur_line, true);
                    mp.emit({.op = MachOp::BranchZero, .lhs = ov, .target_label = lbl_callee_exc, .py_line = cur_line});
                    mov(dst, ov);
                    mp.mark(l_done, cur_line);
                    commit_owned_def(inst.dst, dst);
                    return true;
                }
#endif
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_pic_getattr), "v16_rt_pic_getattr", {obj_v, sp, imm(0)});
                return true;
            }
            case MidOp::StoreAttrPic: {
                const auto& am = g.attr_sites[static_cast<size_t>(inst.imm)];
                if (inst.sub_op == 3u) {
                    rt_ok(reinterpret_cast<void*>(&v16_rt_generic_setattr), "v16_rt_generic_setattr",
                          {r(inst.a), const_pyobj(am.name, "aname"), r(inst.b)});
                    return true;
                }
                AttrPicSite* site = alloc_attr_pic(am, true);
                const uint16_t sp = cp_u64(reinterpret_cast<uint64_t>(site), "attr_pic"), obj_v = r(inst.a);
                auto emit_slow_store = [&](bool cold) noexcept {
                    if (inst.sub_op == 1u) rt_ok(reinterpret_cast<void*>(&v16_rt_pic_setattr_i64), "v16_rt_pic_setattr_i64", {obj_v, sp, r(inst.b)}, cold);
                    else if (inst.sub_op == 2u) rt_ok(reinterpret_cast<void*>(&v16_rt_pic_setattr_f64), "v16_rt_pic_setattr_f64", {obj_v, sp, f64_bits(r(inst.b))}, cold);
                    else rt_ok(reinterpret_cast<void*>(&v16_rt_pic_setattr), "v16_rt_pic_setattr", {obj_v, sp, r(inst.b)}, cold);
                };
#if !defined(Py_GIL_DISABLED)
                const bool fast_inline = (site->fast_i16_tp != nullptr && site->entries[0].kind == 1u && site->entries[0].can_store != 0u);
                if (fast_inline && (inst.sub_op == 0u || inst.sub_op == 2u)) {
                    const uint16_t l_slow = mp.new_label(), l_done = mp.new_label();
                    const uint16_t old_v = emit_inline_pic_guard(obj_v, site, l_slow);
                    if (inst.sub_op == 0u) {
                        store_obj_slot(obj_v, site->fast_i16_off, r(inst.b), old_v, false);
                    } else {
                        mp.br_cmp_imm(CondCode::Ne, ld_u32(old_v, abi::PYOBJECT_REFCNT_OFF), 1, l_slow, cur_line);
                        mp.br_cmp(CondCode::Ne, mp.ld_i64(old_v, abi::PYOBJECT_TYPE_OFF, cur_line),
                                  cp_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), l_slow, cur_line);
                        mp.st_f64(old_v, abi::PYFLOAT_FVAL_OFF, r(inst.b), cur_line);
                    }
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_slow, cur_line);
                    emit_slow_store(true);
                    mp.mark(l_done, cur_line);
                    return true;
                }
                if (inst.sub_op <= 2u && site->entries[0].kind == 3u && site->entries[0].swar_shape != nullptr && site->entries[0].can_store != 0u) {
                    const auto* shape = static_cast<const swar::SwarShapeDescriptor*>(site->entries[0].swar_shape);
                    const uint16_t sidx = site->entries[0].slot_idx, l_slow = mp.new_label(), l_done = mp.new_label();
                    const abi::SwarTag want = (inst.sub_op == 0u) ? abi::SwarTag::PyObj : ((inst.sub_op == 1u) ? abi::SwarTag::Int64 : abi::SwarTag::Float64);
                    emit_swar_slot_guard(obj_v, site->entries[0].tp, site->entries[0].tp_ver, shape->shape_id, sidx, want, l_slow);
                    const int32_t poff = abi::PYOBJECT_SIZE + 16 + static_cast<int32_t>(sidx) * 8;
                    if (inst.sub_op == 0u) store_obj_slot(obj_v, poff, r(inst.b), mp.ld_i64(obj_v, poff, cur_line), false);
                    else if (inst.sub_op == 1u) mp.st_i64(obj_v, poff, r(inst.b), cur_line);
                    else mp.st_f64(obj_v, poff, r(inst.b), cur_line);
                    mp.jmp(l_done, cur_line);
                    mp.mark_cold(l_slow, cur_line);
                    emit_slow_store(true);
                    mp.mark(l_done, cur_line);
                    return true;
                }
#endif
                emit_slow_store(false);
                return true;
            }
            case MidOp::LoadSlot: {
                const uint16_t v = mp.ld_i64(r(inst.a), inst.imm, cur_line);
                if (inst.sub_op == 2u) movf(dst, mp.ld_f64(v, abi::PYFLOAT_FVAL_OFF, cur_line));
                else if (inst.sub_op == 3u) mov(dst, emit_unbox_i64(mp, v, ok_slot, bail_target(lbl_bail_type), cur_line));
                else if (cur_post_se && inst.b > 0u && static_cast<size_t>(inst.b - 1u) < g.name_table.size()) {
                    const uint16_t l_null = mp.new_label(), l_ok = mp.new_label();
                    mp.emit({.op = MachOp::BranchZero, .lhs = v, .target_label = l_null, .py_line = cur_line});
                    mov(dst, v);
                    mp.jmp(l_ok, cur_line);
                    mp.mark_cold(l_null, cur_line);
                    (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_raise_slot_unbound),
                                      "v16_rt_raise_slot_unbound", {r(inst.a), const_pyobj(g.name_table[inst.b - 1u], "sname")}, cur_line, true);
                    mp.jmp(lbl_callee_exc, cur_line);
                    mp.mark(l_ok, cur_line);
                } else {
                    mp.emit({.op = MachOp::BranchZero, .lhs = v, .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                    mov(dst, v);
                }
                return true;
            }
            case MidOp::StoreSlot: {
                if (inst.sub_op == 2u) {
#if !defined(Py_GIL_DISABLED)
                    emit_float_inplace_store(mp.ld_i64(r(inst.a), inst.imm, cur_line), r(inst.b), true,
                                             reinterpret_cast<void*>(&v16_rt_slot_store_f64_slow), "v16_rt_slot_store_f64_slow", r(inst.a), imm(inst.imm));
#else
                    rt_ok(reinterpret_cast<void*>(&v16_rt_slot_store_f64_slow), "v16_rt_slot_store_f64_slow", {r(inst.a), imm(inst.imm), f64_bits(r(inst.b))});
#endif
                    return true;
                }
                if (inst.sub_op == 3u) {
                    rt_ok(reinterpret_cast<void*>(&v16_rt_slot_store_i64_slow), "v16_rt_slot_store_i64_slow", {r(inst.a), imm(inst.imm), r(inst.b)});
                    return true;
                }
                store_obj_slot(r(inst.a), inst.imm, r(inst.b), mp.ld_i64(r(inst.a), inst.imm, cur_line), true);
                return true;
            }
            case MidOp::LoadSubscr: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_subscr), "v16_rt_subscr", {r(inst.a), r(inst.b)}); return true;
            case MidOp::StoreSubscr: rt_ok(reinterpret_cast<void*>(&v16_rt_store_subscr), "v16_rt_store_subscr", {r(inst.a), r(inst.b), r(inst.c)}); return true;
            case MidOp::LoadListElem: {
                const bool is_tuple = (inst.sub_op == 1u || inst.sub_op == 3u);
                const uint16_t idx = (inst.imm == 1) ? r(inst.b) : check_bounds(r(inst.b), mp.ld_i64(r(inst.a), abi::PYVAR_SIZE_OFF, cur_line), inst.imm);
                const uint16_t items = is_tuple ? mp.add_imm(r(inst.a), abi::PYTUPLE_ITEM_OFF, cur_line) : mp.ld_i64(r(inst.a), abi::PYLIST_ITEM_OFF, cur_line);
                const uint16_t ptr = mp.bin_i64(MachOp::AddI64, items, mp.sh_imm(ShiftKind::Shl, idx, 3, cur_line), cur_line);
                if (inst.sub_op == 2u) mp.emit({.op = MachOp::LoadF64, .dst = dst, .lhs = mp.ld_i64(ptr, 0, cur_line), .imm32 = abi::PYFLOAT_FVAL_OFF, .py_line = cur_line});
                else if (inst.sub_op == 3u) mov(dst, emit_unbox_i64(mp, mp.ld_i64(ptr, 0, cur_line), ok_slot, raise_target(RaiseKind::Ovf), cur_line));
                else mp.emit({.op = MachOp::LoadI64, .dst = dst, .lhs = ptr, .imm32 = 0, .py_line = cur_line});
                return true;
            }
            case MidOp::StoreListElem: {
                const uint16_t idx = (inst.imm == 1) ? r(inst.b) : check_bounds(r(inst.b), mp.ld_i64(r(inst.a), abi::PYVAR_SIZE_OFF, cur_line), inst.imm);
                const uint16_t ptr = mp.bin_i64(MachOp::AddI64, mp.ld_i64(r(inst.a), abi::PYLIST_ITEM_OFF, cur_line), mp.sh_imm(ShiftKind::Shl, idx, 3, cur_line), cur_line);
                const uint16_t old_v = mp.ld_i64(ptr, 0, cur_line);
                if (inst.sub_op == 2u) {
#if !defined(Py_GIL_DISABLED)
                    emit_float_inplace_store(old_v, r(inst.c), false,
                                             reinterpret_cast<void*>(&v16_rt_list_store_f64_slow), "v16_rt_list_store_f64_slow", r(inst.a), idx);
#else
                    rt_ok(reinterpret_cast<void*>(&v16_rt_list_store_f64_slow), "v16_rt_list_store_f64_slow", {r(inst.a), idx, f64_bits(r(inst.c))});
#endif
                    return true;
                }
                store_obj_slot(ptr, 0, r(inst.c), old_v, true);
                return true;
            }
            case MidOp::LoadBytesElem: {
                const uint16_t idx = (inst.imm == 0) ? check_bounds(r(inst.b), mp.ld_i64(r(inst.a), abi::PYVAR_SIZE_OFF, cur_line), 0) : r(inst.b);
                const uint16_t base = (inst.sub_op == 1u) ? mp.ld_i64(r(inst.a), abi::PYBYTEARRAY_START_OFF, cur_line) : mp.add_imm(r(inst.a), abi::PYBYTES_SVAL_OFF, cur_line);
                mp.emit({.op = MachOp::LoadU8, .dst = dst, .lhs = mp.bin_i64(MachOp::AddI64, base, idx, cur_line), .imm32 = 0, .py_line = cur_line});
                return true;
            }
            case MidOp::AcquireSpan: {
                const uint16_t sp = span_slot_ptr(inst.dst);
                rt_guard(reinterpret_cast<void*>(&v16_acquire_external_span), "v16_acquire_external_span", {r(inst.a), imm(inst.imm), imm(-1), sp});
                mp.br_cmp_imm(CondCode::Ne, ld_u8(sp, static_cast<int32_t>(offsetof(ExternalSpanView, dtype))), static_cast<int32_t>(inst.sub_op), bail_target(lbl_bail_type), cur_line);
                mp.br_cmp_imm(CondCode::Ne, mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, byte_stride)), cur_line),
                              static_cast<int32_t>(span_dtype_elem_bytes(static_cast<SpanDType>(inst.sub_op))), bail_target(lbl_bail_type), cur_line);
                const uint16_t vbits = mp.bin_i64(MachOp::OrI64,
                    mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, validity_bits)), cur_line),
                    mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, parent_validity_bits)), cur_line), cur_line);
                mp.emit({.op = MachOp::BranchNonZero, .lhs = vbits, .target_label = bail_target(lbl_bail_type), .py_line = cur_line});
                mov(dst, sp);
                return true;
            }
            case MidOp::LoadSpanElem:
            case MidOp::StoreSpanElem: {
                const uint16_t sp = span_slot_ptr(inst.a);
                const uint16_t data = mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, data)), cur_line);
                const uint16_t idx = (inst.imm == 0) ? check_bounds(r(inst.b), mp.ld_i64(sp, static_cast<int32_t>(offsetof(ExternalSpanView, len)), cur_line), 0) : r(inst.b);
                const auto dt = static_cast<SpanDType>(inst.sub_op);
                const int32_t sh = (dt == SpanDType::U8) ? 0 : (dt == SpanDType::I16) ? 1 : (dt == SpanDType::I32) ? 2 : 3;
                const uint16_t p = mp.bin_i64(MachOp::AddI64, data, (sh > 0) ? mp.sh_imm(ShiftKind::Shl, idx, sh, cur_line) : idx, cur_line);
                const bool is_ld = (inst.op == MidOp::LoadSpanElem);
                if (dt == SpanDType::I16) { if (is_ld) mov(dst, ld_i16(p)); else st_i16(p, r(inst.c)); }
                else if (dt == SpanDType::U8 || dt == SpanDType::I32 || dt == SpanDType::I64 || dt == SpanDType::F64) {
                    const MachOp mop = is_ld
                        ? (dt == SpanDType::U8 ? MachOp::LoadU8 : dt == SpanDType::I32 ? MachOp::LoadS32 : dt == SpanDType::I64 ? MachOp::LoadI64 : MachOp::LoadF64)
                        : (dt == SpanDType::U8 ? MachOp::StoreU8 : dt == SpanDType::I32 ? MachOp::StoreI32 : dt == SpanDType::I64 ? MachOp::StoreI64 : MachOp::StoreF64);
                    mp.emit({.op = mop, .dst = is_ld ? dst : kInvalidVReg, .lhs = p, .rhs = is_ld ? kInvalidVReg : r(inst.c), .imm32 = 0, .py_line = cur_line});
                }
                return true;
            }

            // 2-Phase OOM-safe Stadler PEA HeapifyOp (`CommitAlloc`)
            case MidOp::CommitAlloc: {
                const auto& sc = g.virtual_schemas[static_cast<size_t>(inst.imm)];
                const uint16_t np = mp.slot_addr(mp.alloc_slot(static_cast<uint32_t>(std::max<uint8_t>(sc.num_fields, 1u)) * 8u, 8u), 0, cur_line);
                const uint16_t fp = pack_vc_args(inst.a, sc.num_fields);
                for (uint8_t k = 0; k < sc.num_fields; ++k) mp.st_i64(np, static_cast<int32_t>(k * 8u), const_pyobj(sc.field_names[k], "fname"), cur_line);
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_heapify_obj), "v16_rt_heapify_obj",
                       {const_pyobj(reinterpret_cast<PyObject*>(sc.cls), sc.cls->tp_name), np, fp, imm(sc.num_fields)});
                return true;
            }

            // Unboxed Local Dict (`stria::ordered_map`)
            case MidOp::AllocLocalDict: {
                const int lidx = val_ldict_idx[inst.dst];
                if (lidx >= 0) {
                    const uint16_t la = mp.slot_addr(ldict_arr, 0, cur_line);
                    const uint16_t old_dp = mp.ld_i64(la, lidx * 8, cur_line);
                    const uint16_t sk_old = mp.new_label();
                    mp.emit({.op = MachOp::BranchZero, .lhs = old_dp, .target_label = sk_old, .py_line = cur_line});
                    mp.st_i64(la, lidx * 8, imm(0), cur_line);
                    (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_ldict_destroy),
                                      "v16_rt_ldict_destroy", {old_dp}, cur_line, true);
                    mp.mark(sk_old, cur_line);
                }
                const uint16_t dp = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_ldict_new), "v16_rt_ldict_new", {imm(inst.sub_op)}, cur_line);
                mp.emit({.op = MachOp::BranchZero, .lhs = dp, .target_label = lbl_callee_exc, .py_line = cur_line});
                mov(dst, dp);
                if (lidx >= 0) mp.st_i64(mp.slot_addr(ldict_arr, 0, cur_line), lidx * 8, dp, cur_line);
                return true;
            }
            case MidOp::LocalDictGet:
            case MidOp::LocalDictSet:
            case MidOp::LocalDictPop:
            case MidOp::LocalDictContains:
            case MidOp::LocalDictDel: {
                struct LDictOps { void* get; void* set; void* del; void* pop; void* has; bool pair; bool obj; };
                static const LDictOps K_LD_OPS[5] = {
                    {},
                    {reinterpret_cast<void*>(&v16_rt_ldict_i64_get), reinterpret_cast<void*>(&v16_rt_ldict_i64_set), reinterpret_cast<void*>(&v16_rt_ldict_i64_del), reinterpret_cast<void*>(&v16_rt_ldict_i64_pop), reinterpret_cast<void*>(&v16_rt_ldict_i64_contains), false, false},
                    {reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_get), reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_set), reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_del), reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_pop), reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_contains), true, false},
                    {reinterpret_cast<void*>(&v16_rt_ldict_pair_obj_get), reinterpret_cast<void*>(&v16_rt_ldict_pair_obj_set), reinterpret_cast<void*>(&v16_rt_ldict_pair_obj_del), nullptr, reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_contains), true, true},
                    {reinterpret_cast<void*>(&v16_rt_ldict_i64_obj_get), reinterpret_cast<void*>(&v16_rt_ldict_i64_obj_set), reinterpret_cast<void*>(&v16_rt_ldict_i64_obj_del), nullptr, reinterpret_cast<void*>(&v16_rt_ldict_i64_contains), false, true},
                };
                if (inst.sub_op < 1u || inst.sub_op > 4u) return false;
                const auto& lo = K_LD_OPS[inst.sub_op];
                const uint16_t k0 = r(g.op_args[inst.b]), k1 = lo.pair ? r(g.op_args[inst.b + 1u]) : kInvalidVReg;
                const uint32_t vn = inst.b + (lo.pair ? 2u : 1u);
                if (inst.op == MidOp::LocalDictSet) {
                    if (lo.pair) rt_ok(lo.set, "ldict_set", {r(inst.a), k0, k1, r(g.op_args[vn])});
                    else rt_ok(lo.set, "ldict_set", {r(inst.a), k0, r(g.op_args[vn])});
                } else if (inst.op == MidOp::LocalDictDel) {
                    if (lo.pair) rt_ok(lo.del, "ldict_del", {r(inst.a), k0, k1});
                    else rt_ok(lo.del, "ldict_del", {r(inst.a), k0});
                } else if (inst.op == MidOp::LocalDictContains) {
                    uint16_t rv = lo.pair ? emit_c_call(mp, MachOp::CallConstPtrI64, lo.has, "ldict_in", {r(inst.a), k0, k1}, cur_line)
                                          : emit_c_call(mp, MachOp::CallConstPtrI64, lo.has, "ldict_in", {r(inst.a), k0}, cur_line);
                    mov(dst, (inst.imm != 0) ? mp.bin_i64(MachOp::XorI64, rv, imm(1), cur_line) : rv);
                } else {
                    const uint16_t okp = mp.slot_addr(ok_slot, 0, cur_line);
                    const bool is_pop = (inst.op == MidOp::LocalDictPop);
                    const uint16_t def_v = (!is_pop && inst.imm != 0) ? imm(0) : r(g.op_args[vn]);
                    void* fn = is_pop ? lo.pop : lo.get;
                    uint16_t rv = kInvalidVReg;
                    if (!is_pop && lo.obj) rv = lo.pair ? emit_c_call(mp, MachOp::CallConstPtrI64, fn, "ldict_get", {r(inst.a), k0, k1, def_v}, cur_line)
                                                        : emit_c_call(mp, MachOp::CallConstPtrI64, fn, "ldict_get", {r(inst.a), k0, def_v}, cur_line);
                    else rv = lo.pair ? emit_c_call(mp, MachOp::CallConstPtrI64, fn, "ldict_gp", {r(inst.a), k0, k1, def_v, okp}, cur_line)
                                      : emit_c_call(mp, MachOp::CallConstPtrI64, fn, "ldict_gp", {r(inst.a), k0, def_v, okp}, cur_line);
                    if (!is_pop && lo.obj) mp.emit({.op = MachOp::BranchZero, .lhs = rv, .target_label = lbl_callee_exc, .py_line = cur_line});
                    else if (is_pop ? (inst.imm == 0) : (inst.imm != 0))
                        mp.emit({.op = MachOp::BranchZero, .lhs = mp.ld_i64(okp, 0, cur_line), .target_label = raise_target(RaiseKind::KeyErr), .py_line = cur_line});
                    mov(dst, rv);
                    if (!is_pop) commit_owned_def(inst.dst, dst);
                }
                return true;
            }
            case MidOp::LocalDictLen: mov(dst, emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_ldict_len), "ldict_len", {r(inst.a)}, cur_line)); return true;
            case MidOp::LocalDictIterInit: {
                const uint16_t ip = iter_slot_ptr(inst.dst);
                (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_ldict_iter_init), "ldict_it_init", {r(inst.a), ip}, cur_line);
                mov(dst, ip);
                return true;
            }
            case MidOp::LocalDictIterNext: {
                const auto ldk = static_cast<LocalDictKind>(inst.sub_op);
                void* fn_p = (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::PairI64ToObj)
                    ? reinterpret_cast<void*>(&v16_rt_ldict_pair_i64_next) : reinterpret_cast<void*>(&v16_rt_ldict_i64_next);
                rt_neg_exc(dst, fn_p, "ldict_it_next", {r(inst.a), r(inst.b)});
                return true;
            }
            case MidOp::LocalDictIterField: {
                const int32_t off = (inst.imm == 0) ? static_cast<int32_t>(offsetof(V16LocalDictIterState, k0))
                                  : (inst.imm == 1) ? static_cast<int32_t>(offsetof(V16LocalDictIterState, k1))
                                                    : static_cast<int32_t>(offsetof(V16LocalDictIterState, val_raw));
                mp.emit({.op = MachOp::LoadI64, .dst = dst, .lhs = r(inst.a), .imm32 = off, .py_line = cur_line});
                return true;
            }
            case MidOp::LocalDictMaterialize: rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_ldict_materialize), "ldict_mat", {r(inst.a)}); return true;

            // Calls & Polymorphic Dispatch
            case MidOp::CallNativeC:
                if (inst.sub_op == 1u || inst.sub_op == 2u) {
                    mov(dst, emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_watched_dict_get_i64), "v16_rt_watched_dict_get_i64",
                                         {const_pyobj(g.const_py_pool[static_cast<size_t>(inst.imm)], "wdict"), r(g.op_args[inst.a]), r(g.op_args[inst.a + 1u])}, cur_line));
                } else if (inst.sub_op == 3u || inst.sub_op == 4u) {
                    const uint16_t okp = mp.slot_addr(ok_slot, 0, cur_line);
                    const uint16_t rv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_watched_dict_subscr_i64), "v16_rt_watched_dict_subscr_i64",
                                                    {const_pyobj(g.const_py_pool[static_cast<size_t>(inst.imm)], "wdict"), r(g.op_args[inst.a]), okp}, cur_line);
                    mp.emit({.op = MachOp::BranchZero, .lhs = mp.ld_i64(okp, 0, cur_line), .target_label = lbl_callee_exc, .py_line = cur_line});
                    mov(dst, rv);
                } else if (inst.sub_op == 5u) {
                    rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_list_repeat_one), "v16_rt_list_repeat_one", {r(g.op_args[inst.a]), r(g.op_args[inst.a + 1u])});
                } else if (inst.sub_op == 8u) {
                    rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_list_repeat_one_py), "v16_rt_list_repeat_one_py", {r(g.op_args[inst.a]), r(g.op_args[inst.a + 1u])});
                } else if (inst.sub_op == 6u) {
                    rt_neg_exc(dst, reinterpret_cast<void*>(&v16_rt_str_eq_ascii1), "v16_rt_str_eq_ascii1", {r(g.op_args[inst.a]), imm(inst.imm)});
                } else if (inst.sub_op == 7u) {
                    rt_neg_exc(dst, reinterpret_cast<void*>(&v16_rt_str_in_ascii7), "v16_rt_str_in_ascii7",
                               {r(g.op_args[inst.a]), cp_u64(static_cast<uint64_t>(g.const_i64_pool[static_cast<size_t>(inst.imm)]), "ascii7")});
                } else {
                    rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_vectorcall), "v16_rt_vectorcall",
                           {const_pyobj(g.const_py_pool[static_cast<size_t>(inst.imm)], "cfunc"), pack_vc_args(inst.a, inst.b), imm(inst.b), imm(0)});
                }
                return true;
            case MidOp::CallVectorcall: {
                PyObject* kw_obj = (inst.imm >= 0) ? g.const_py_pool[static_cast<size_t>(inst.imm)] : nullptr;
                const int64_t nkw = (kw_obj && PyTuple_Check(kw_obj)) ? PyTuple_GET_SIZE(kw_obj) : 0;
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_vectorcall), "v16_rt_vectorcall",
                       {r(inst.a), pack_vc_args(inst.b, inst.c), imm(static_cast<int64_t>(inst.c) - nkw), kw_obj ? const_pyobj(kw_obj, "kw") : imm(0)});
                return true;
            }
            case MidOp::CallMethodPic:
            case MidOp::CallTablePoly: {
                const uint16_t msite_idx = (inst.op == MidOp::CallTablePoly) ? g.poly_tables[static_cast<size_t>(inst.imm)].meth_site_idx : static_cast<uint16_t>(inst.imm);
                const auto& mm = g.meth_sites[msite_idx];
                MethPicSite* site = alloc_meth_pic(mm);
                const int64_t nkw = (mm.kwnames && PyTuple_Check(mm.kwnames)) ? PyTuple_GET_SIZE(mm.kwnames) : 0;
                const uint16_t ap = pack_vc_args(inst.a, inst.b);
#if !defined(Py_GIL_DISABLED)
                if (inst.op == MidOp::CallTablePoly && !mm.kwnames && inst.b == g.num_params && inst.b >= 1u) {
                    const auto& pt = g.poly_tables[static_cast<size_t>(inst.imm)];
                    if (pt.funcs[0] == g.root_fn && pt.types[0] != nullptr && pt.tp_vers[0] != 0u) {
                        const uint16_t self_v = r(g.op_args[inst.a]), l_slow = mp.new_label();
                        const uint16_t tp_v = mp.ld_i64(self_v, abi::PYOBJECT_TYPE_OFF, cur_line);
                        mp.br_cmp(CondCode::Ne, tp_v, cp_u64(reinterpret_cast<uint64_t>(pt.types[0]), "self_tp"), l_slow, cur_line);
                        mp.br_cmp(CondCode::Ne, ld_u32(tp_v, abi::PYTYPE_VERSION_TAG_OFF), imm(static_cast<int64_t>(pt.tp_vers[0])), l_slow, cur_line);
                        if (emit_inline_method_unshad(self_v, pt.types[0], mm.name, l_slow)) {
                            const uint16_t rv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_call_self_native),
                                                            "v16_rt_call_self_native", {cp_u64(reinterpret_cast<uint64_t>(&unit), "self_unit"), v_ctx, ap, imm(inst.b)}, cur_line);
                            mp.emit({.op = MachOp::BranchZero, .lhs = rv, .target_label = lbl_callee_exc, .py_line = cur_line});
                            mov(dst, rv);
                            finish_cold_obj(inst.dst, dst, l_slow, [&] {
                                return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_pic_vcmethod),
                                                   "v16_rt_pic_vcmethod", {cp_u64(reinterpret_cast<uint64_t>(site), "meth_pic"), ap, imm(inst.b), imm(0)}, cur_line, true);
                            });
                            return true;
                        }
                        mp.mark(l_slow, cur_line);
                    }
                }
#endif
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_pic_vcmethod), "v16_rt_pic_vcmethod",
                       {cp_u64(reinterpret_cast<uint64_t>(site), "meth_pic"), ap,
                        imm(static_cast<int64_t>(inst.b) - nkw), mm.kwnames ? const_pyobj(mm.kwnames, "kw") : imm(0)});
                return true;
            }
            case MidOp::CallSelfDirect:
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_call_self_native), "v16_rt_call_self_native",
                       {cp_u64(reinterpret_cast<uint64_t>(&unit), "self_unit"), v_ctx, pack_vc_args(inst.a, inst.b), imm(inst.b)});
                return true;
            case MidOp::LoadSuperAttr:
                rt_obj(inst.dst, dst, reinterpret_cast<void*>(&v16_rt_super_attr), "v16_rt_super_attr",
                       {r(inst.a), r(inst.b), r(inst.c), const_pyobj(g.name_table[static_cast<size_t>(inst.imm)], "sattr")});
                return true;
            case MidOp::PyListSort:
                rt_ok(reinterpret_cast<void*>(&v16_rt_list_sort), "v16_rt_list_sort", {r(inst.a), r(inst.b), r(inst.c)});
                return true;

            case MidOp::VecLoopKernel: emit_vec_loop_kernel(inst); return true;
            case MidOp::EvalFuelCheck: return true;

            // Late Refcount Ops (`mid_refcount.cpp` — ZERO TlsRefPool!)
            case MidOp::IncRef:
                if (inst.a < unbox_ret_src.size() && unbox_ret_src[inst.a] != INVALID_VAL) return true;
                emit_inline_incref(r(inst.a), (g.vals[inst.a].flags & val_flags::VF_NULLABLE) != 0u, g.vals[inst.a].rep == RepKind::TaggedVal);
                if (inst.imm != 0) commit_owned_def(inst.a, r(inst.a));
                return true;
            case MidOp::DecRef:
            case MidOp::DecRefNoReenter:
                if (inst.a < unbox_ret_src.size() && unbox_ret_src[inst.a] != INVALID_VAL) return true;
                if (inst.imm != 0 && inst.a < val_pyslot.size() && val_pyslot[inst.a] >= 0)
                    clear_pyslot(val_pyslot[inst.a], g.vals[inst.a].rep == RepKind::TaggedVal);
                else emit_inline_decref(r(inst.a), (g.vals[inst.a].flags & val_flags::VF_NULLABLE) != 0u, g.vals[inst.a].rep == RepKind::TaggedVal);
                return true;

            // Terminators
            case MidOp::Jump: emit_edge_moves(b, blk.succ0, 0u); mp.jmp(blk_lbl[blk.succ0], cur_line); return true;
            case MidOp::BranchIf:
            case MidOp::BranchCmpI64:
            case MidOp::BranchCmpF64: {
                const uint16_t lt = mp.new_label();
                if (inst.op == MidOp::BranchIf) mp.emit({.op = MachOp::BranchNonZero, .lhs = r(inst.a), .target_label = lt, .py_line = cur_line});
                else if (inst.op == MidOp::BranchCmpI64) mp.br_cmp(static_cast<CondCode>(inst.sub_op), r(inst.a), r(inst.b), lt, cur_line);
                else mp.br_fcmp(static_cast<CondCode>(inst.sub_op), r(inst.a), r(inst.b), lt, cur_line);
                emit_branch_edges(b, blk, lt);
                return true;
            }
            case MidOp::Return:
                if (inner_1arg_mode != 0u && inst.a < unbox_ret_src.size() && unbox_ret_src[inst.a] != INVALID_VAL) {
                    if (inner_1arg_mode == 2u) movf(v_ret_obj, r(unbox_ret_src[inst.a]));
                    else mov(v_ret_obj, r(unbox_ret_src[inst.a]));
                    mp.jmp(lbl_func_ret, cur_line);
                    return true;
                }
                if (inst.imm == 1 && inst.a < val_pyslot.size() && val_pyslot[inst.a] >= 0) {
                    const uint16_t sa = mp.slot_addr(pyslot_arr, static_cast<uint32_t>(val_pyslot[inst.a]), cur_line);
                    mov(v_ret_obj, mp.ld_i64(sa, 0, cur_line));
                    mp.st_i64(sa, 0, imm(0), cur_line);
                } else mov(v_ret_obj, r(inst.a));
                mp.jmp(lbl_func_ret, cur_line);
                return true;
            case MidOp::Raise:
                (void)emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_raise_exc), "v16_rt_raise_exc",
                                  {(inst.a != INVALID_VAL) ? r(inst.a) : imm(0)}, cur_line, true);
                mp.jmp(lbl_callee_exc, cur_line);
                return true;
            default: return false;
        }
    }
};

// Emit fast Dual-Entry Unboxed Self-Recursion bundle (`OuterGuard` [0] + `InnerUnboxed` [1])!
bool try_emit_unboxed_self_rec(const MidGraph& g, MachProgram& outer_mp, MachProgram& inner_mp,
                               CompiledPyUnit& unit, RetKind rk, bool pyobj_ret) noexcept {
    const uint32_t line = g.root_co ? static_cast<uint32_t>(g.root_co->co_firstlineno) : 1u;
    const uint16_t np = g.num_params;
    inner_mp.num_params = static_cast<uint8_t>(np + 2u);
    inner_mp.ret_kind = rk;

    ArenaVec<uint16_t> val_vr(*g.arena), blbl(*g.arena);
    ArenaVec<int32_t> val_ps(*g.arena);
    ArenaVec<ValId> unbox_src(*g.arena);
    if (!val_vr.resize(g.vals.size(), kInvalidVReg) || !blbl.resize(g.blocks.size(), 0u) ||
        !val_ps.resize(g.vals.size(), -1) || !unbox_src.resize(g.vals.size(), INVALID_VAL)) return false;

    uint16_t p_vr[4]{};
    for (uint16_t i = 0; i < np; ++i) p_vr[i] = inner_mp.new_vreg(unit.param_types[i] == ValType::Float64);
    const uint16_t v_depth = inner_mp.new_vreg(false), v_bail = inner_mp.new_vreg(false);
    FrameSlot tup_slot{}, ps_arr{};
    int n_ps = 0;
    if (pyobj_ret) { tup_slot = inner_mp.alloc_slot(8u * 8u, 8u); ps_arr = inner_mp.begin_slot_array(); }
    for (ValId v = 1u; v < g.vals.size(); ++v) {
        if (g.vals[v].rep == RepKind::Void) continue;
        val_vr[v] = inner_mp.new_vreg(g.vals[v].rep == RepKind::Float64);
        if (pyobj_ret && g.vals[v].rep == RepKind::PyObj && g.vals[v].own == OwnKind::Owned) {
            val_ps[v] = static_cast<int32_t>(inner_mp.push_slot_array(ps_arr));
            n_ps = static_cast<int>(ps_arr.count_qwords());
        }
    }
    for (BlockId b = 0u; b < g.blocks.size(); ++b) blbl[b] = inner_mp.new_label();
    const uint16_t lbl_ovf = inner_mp.new_label(), lbl_rec = inner_mp.new_label(), lbl_exc = inner_mp.new_label();

    if (n_ps > 0) {
        const uint16_t z = inner_mp.imm_i64(0, line), sa = inner_mp.slot_addr(ps_arr, 0, line);
        for (int s = 0; s < n_ps; ++s) inner_mp.st_i64(sa, s * 8, z, line);
    }
    auto set_ps = [&](ValId v, uint16_t reg) noexcept {
        if (v < val_ps.size() && val_ps[v] >= 0) inner_mp.st_i64(inner_mp.slot_addr(ps_arr, 0, line), val_ps[v] * 8, reg, line);
    };
    auto rec_obj = [&](ValId dst_id, uint16_t dst_vr, MachOp op, void* fn, const char* sym, std::initializer_list<uint16_t> args) noexcept {
        const uint16_t rv = emit_c_call(inner_mp, op, fn, sym, args, line);
        inner_mp.emit({.op = MachOp::BranchZero, .lhs = rv, .target_label = lbl_exc, .py_line = line});
        inner_mp.emit({.op = MachOp::MovReg, .dst = dst_vr, .lhs = rv, .py_line = line});
        set_ps(dst_id, dst_vr);
    };
    auto rec_clear_ps = [&](bool cold) noexcept {
        if (n_ps > 0) (void)emit_c_call(inner_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_clear_pyslots),
                                        "v16_rt_clear_pyslots", {inner_mp.slot_addr(ps_arr, 0, line), inner_mp.imm_i64(n_ps, line)}, line, cold);
    };
    inner_mp.br_cmp_imm(CondCode::Le, v_depth, 0, lbl_rec, line);
    const uint16_t next_depth = inner_mp.add_imm(v_depth, -1, line);

    for (BlockId b = 0u; b < g.blocks.size(); ++b) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op == MidOp::BoxI64 || inst.op == MidOp::BoxF64) unbox_src[inst.dst] = inst.a;
        }
    }
    ArenaVec<BlockId> rpo(*g.arena);
    compute_rpo_order(g, rpo);

    for (BlockId b : rpo) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        inner_mp.mark(blbl[b], line);
        for (const auto& inst : g.block_insts(b)) {
            const uint16_t d = (inst.dst != INVALID_VAL) ? val_vr[inst.dst] : kInvalidVReg;
            auto vr = [&](ValId v) noexcept -> uint16_t { return val_vr[v]; };
            MachOp bin_mop{};
            bool bin_ovf = false;
            if (map_simple_binop(inst.op, bin_mop, bin_ovf)) {
                inner_mp.emit({.op = bin_mop, .dst = d, .lhs = vr(inst.a), .rhs = vr(inst.b),
                               .target_label = bin_ovf ? lbl_ovf : uint16_t{0}, .py_line = line});
                continue;
            }
            switch (inst.op) {
                case MidOp::Param: case MidOp::EvalFuelCheck: case MidOp::IncRef: break;
                case MidOp::UnboxI64:
                case MidOp::UnboxF64: {
                    bool matched = false;
                    for (uint16_t i = 0; i < np; ++i) {
                        if (g.param_vals[i] == inst.a &&
                            ((inst.op == MidOp::UnboxF64) == (unit.param_types[i] == ValType::Float64))) {
                            inner_mp.emit({.op = (inst.op == MidOp::UnboxF64) ? MachOp::MovF64 : MachOp::MovReg, .dst = d, .lhs = p_vr[i], .py_line = line});
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !pyobj_ret) {
                        for (const auto& i2 : g.block_insts(b)) {
                            if (i2.op == MidOp::CallSelfDirect && i2.dst == inst.a &&
                                ((inst.op == MidOp::UnboxF64) == (rk == RetKind::F64))) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    if (!matched) return false;
                    break;
                }
                case MidOp::ConstI64: inner_mp.emit({.op = MachOp::MovReg, .dst = d, .lhs = inner_mp.imm_i64(g.const_i64_pool[static_cast<size_t>(inst.imm)], line), .py_line = line}); break;
                case MidOp::ConstF64: inner_mp.emit({.op = MachOp::MovF64, .dst = d, .lhs = inner_mp.imm_f64(g.const_f64_pool[static_cast<size_t>(inst.imm)], line), .py_line = line}); break;
                case MidOp::ConstBool: inner_mp.emit({.op = MachOp::MovImm64, .dst = d, .imm64 = inst.imm ? 1 : 0, .py_line = line}); break;
                case MidOp::ConstPyObj:
                    if (pyobj_ret) {
                        PyObject* o = g.const_py_pool[static_cast<size_t>(inst.imm)];
                        inner_mp.emit({.op = MachOp::MovReg, .dst = d, .lhs = inner_mp.ld_cp(inner_mp.add_const_u64(reinterpret_cast<uint64_t>(o), "cpy"), line), .py_line = line});
                    }
                    break;
                case MidOp::Copy:
                    if (d != kInvalidVReg) inner_mp.emit({.op = (g.vals[inst.dst].rep == RepKind::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = d, .lhs = vr(inst.a), .py_line = line});
                    break;
                case MidOp::CmpI64: inner_mp.emit({.op = MachOp::CmpI64, .cond = static_cast<CondCode>(inst.sub_op), .dst = d, .lhs = vr(inst.a), .rhs = vr(inst.b), .py_line = line}); break;
                case MidOp::CmpF64: inner_mp.emit({.op = MachOp::CmpF64, .cond = static_cast<CondCode>(inst.sub_op), .dst = d, .lhs = vr(inst.a), .rhs = vr(inst.b), .py_line = line}); break;
                case MidOp::BoxI64:
                case MidOp::BoxF64:
                    if (pyobj_ret) {
                        const bool is_f = (inst.op == MidOp::BoxF64);
                        rec_obj(inst.dst, d, is_f ? MachOp::CallConstPtrBoxF64 : MachOp::CallConstPtrI64,
                                is_f ? reinterpret_cast<void*>(&PyFloat_FromDouble) : reinterpret_cast<void*>(&v16_rt_box_i64), "box", {vr(inst.a)});
                    }
                    break;
                case MidOp::PyBuildTuple: {
                    if (!pyobj_ret || inst.b > 8u) return false;
                    const uint16_t ap = inner_mp.slot_addr(tup_slot, 0, line);
                    for (uint16_t i = 0; i < inst.b; ++i) inner_mp.st_i64(ap, static_cast<int32_t>(i * 8u), vr(g.op_args[inst.a + i]), line);
                    rec_obj(inst.dst, d, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_build_tuple), "v16_rt_build_tuple", {ap, inner_mp.imm_i64(inst.b, line)});
                    break;
                }
                case MidOp::GuardI64Range:
                    inner_mp.br_cmp_imm(CondCode::Lt, vr(inst.a), -inst.imm, lbl_ovf, line);
                    inner_mp.br_cmp_imm(CondCode::Gt, vr(inst.a), inst.imm, lbl_ovf, line);
                    break;
                case MidOp::DecRef:
                case MidOp::DecRefNoReenter:
                    if (pyobj_ret) {
                        set_ps(inst.a, inner_mp.imm_i64(0, line));
                        (void)emit_c_call(inner_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_decref), "v16_rt_decref", {vr(inst.a)}, line);
                    }
                    break;
                case MidOp::CallSelfDirect: {
                    if (inst.b != np) return false;
                    uint16_t cargs[6]{};
                    for (uint16_t i = 0; i < np; ++i) {
                        const ValId av = g.op_args[inst.a + i];
                        const ValId sv = (av < unbox_src.size() && unbox_src[av] != INVALID_VAL) ? unbox_src[av] : av;
                        if (sv == INVALID_VAL || sv >= g.vals.size()) return false;
                        const RepKind srep = g.vals[sv].rep;
                        const bool want_f = (unit.param_types[i] == ValType::Float64);
                        if (want_f ? (srep != RepKind::Float64) : (srep != RepKind::Int64 && srep != RepKind::Bool)) return false;
                        cargs[i] = vr(sv);
                    }
                    cargs[np] = next_depth; cargs[np + 1u] = v_bail;
                    const uint16_t raw_res = inner_mp.new_vreg(rk == RetKind::F64);
                    inner_mp.emit_call_bundle(1u, CallConv::NativeC, rk, raw_res, kInvalidVReg, {cargs, static_cast<size_t>(np + 2u)}, line);
                    inner_mp.emit({.op = MachOp::BranchNonZero, .lhs = inner_mp.ld_i64(v_bail, 0, line), .target_label = lbl_exc, .py_line = line});
                    inner_mp.emit({.op = (rk == RetKind::F64) ? MachOp::MovF64 : MachOp::MovReg, .dst = val_vr[inst.dst], .lhs = raw_res, .py_line = line});
                    if (pyobj_ret) set_ps(inst.dst, val_vr[inst.dst]);
                    else {
                        for (const auto& i2 : g.block_insts(b)) {
                            if ((i2.op == MidOp::UnboxI64 || i2.op == MidOp::UnboxF64) && i2.a == inst.dst)
                                inner_mp.emit({.op = (rk == RetKind::F64) ? MachOp::MovF64 : MachOp::MovReg, .dst = val_vr[i2.dst], .lhs = raw_res, .py_line = line});
                        }
                    }
                    break;
                }
                case MidOp::Jump: inner_mp.jmp(blbl[blk.succ0], line); break;
                case MidOp::BranchIf:
                    inner_mp.emit({.op = MachOp::BranchNonZero, .lhs = vr(inst.a), .target_label = blbl[blk.succ0], .py_line = line});
                    inner_mp.jmp(blbl[blk.succ1], line);
                    break;
                case MidOp::BranchCmpI64:
                    inner_mp.br_cmp(static_cast<CondCode>(inst.sub_op), vr(inst.a), vr(inst.b), blbl[blk.succ0], line);
                    inner_mp.jmp(blbl[blk.succ1], line);
                    break;
                case MidOp::Return:
                    if (pyobj_ret) {
                        set_ps(inst.a, inner_mp.imm_i64(0, line));
                        rec_clear_ps(false);
                        inner_mp.emit({.op = MachOp::RetI64, .lhs = vr(inst.a), .py_line = line});
                    } else {
                        const ValId sv = (inst.a < unbox_src.size() && unbox_src[inst.a] != INVALID_VAL) ? unbox_src[inst.a] : inst.a;
                        if (sv == INVALID_VAL || sv >= g.vals.size()) return false;
                        const RepKind srep = g.vals[sv].rep;
                        if ((rk == RetKind::F64) ? (srep != RepKind::Float64) : (srep != RepKind::Int64 && srep != RepKind::Bool)) return false;
                        inner_mp.emit({.op = (rk == RetKind::F64) ? MachOp::RetF64 : MachOp::RetI64, .lhs = vr(sv), .py_line = line});
                    }
                    break;
                default: return false;
            }
        }
    }

    inner_mp.mark_cold(lbl_ovf, line);
    inner_mp.st_i64(v_bail, 0, inner_mp.imm_i64((static_cast<int64_t>(line) << 8) | static_cast<int64_t>(BailoutReason::Int64Overflow), line), line);
    inner_mp.jmp(lbl_exc, line);

    inner_mp.mark_cold(lbl_rec, line);
    (void)emit_c_call(inner_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_raise_rec_error), "v16_rt_raise_rec_error", {}, line, true);
    inner_mp.st_i64(v_bail, 0, inner_mp.imm_i64(-1, line), line);

    inner_mp.mark_cold(lbl_exc, line);
    if (n_ps > 0) {
        const uint16_t se = emit_c_call(inner_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_exc_save), "v16_rt_exc_save", {}, line, true);
        rec_clear_ps(true);
        (void)emit_c_call(inner_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_exc_restore), "v16_rt_exc_restore", {se}, line, true);
    }
    inner_mp.emit({.op = (rk == RetKind::F64) ? MachOp::RetF64 : MachOp::RetI64,
                   .lhs = (rk == RetKind::F64) ? inner_mp.imm_f64(0.0, line) : inner_mp.imm_i64(0, line), .py_line = line});

    outer_mp.num_params = 4;
    const uint16_t oa = outer_mp.new_vreg(false);
    (void)outer_mp.new_vreg(false); (void)outer_mp.new_vreg(false);
    const uint16_t obail = outer_mp.new_vreg(false);
    const FrameSlot ok_s = outer_mp.alloc_slot(8, 8);
    const uint16_t ebail = outer_mp.new_label(), eexc = outer_mp.new_label();
    outer_mp.st_i64(obail, 0, outer_mp.imm_i64(0, line), line);
    uint16_t oargs[6]{};
    for (uint16_t i = 0; i < np; ++i) {
        const uint16_t raw = outer_mp.ld_i64(oa, static_cast<int32_t>(i * 8u), line);
        oargs[i] = (unit.param_types[i] == ValType::Float64) ? emit_unbox_f64(outer_mp, raw, ok_s, ebail, line, true) : emit_unbox_i64(outer_mp, raw, ok_s, ebail, line);
    }
    oargs[np] = outer_mp.imm_i64(REC_DEPTH_LIMIT, line); oargs[np + 1u] = obail;
    const uint16_t ores = outer_mp.new_vreg(rk == RetKind::F64);
    outer_mp.emit_call_bundle(1u, CallConv::NativeC, rk, ores, kInvalidVReg, {oargs, static_cast<size_t>(np + 2u)}, line);
    const uint16_t bf = outer_mp.ld_i64(obail, 0, line);
    outer_mp.br_cmp_imm(CondCode::Lt, bf, 0, eexc, line);
    outer_mp.br_cmp_imm(CondCode::Gt, bf, 0, ebail, line);
    if (pyobj_ret) outer_mp.emit({.op = MachOp::RetI64, .lhs = ores, .py_line = line});
    else {
        const uint16_t boxed = (rk == RetKind::F64)
            ? emit_c_call(outer_mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {ores}, line)
            : emit_c_call(outer_mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {ores}, line);
        outer_mp.emit({.op = MachOp::RetI64, .lhs = boxed, .py_line = line});
    }

    outer_mp.mark_cold(eexc, line);
    outer_mp.st_i64(obail, 0, outer_mp.imm_i64(0, line), line);
    outer_mp.emit({.op = MachOp::RetI64, .lhs = outer_mp.imm_i64(0, line), .py_line = line});

    outer_mp.mark_cold(ebail, line);
    const int64_t tcode = (static_cast<int64_t>(line) << 8) | static_cast<int64_t>(BailoutReason::TypeGuardMismatch);
    const uint16_t cur_b = outer_mp.ld_i64(obail, 0, line), is_z = outer_mp.new_vreg(false), fin_b = outer_mp.new_vreg(false);
    outer_mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = is_z, .lhs = cur_b, .rhs = outer_mp.imm_i64(0, line), .py_line = line});
    outer_mp.emit({.op = MachOp::SelectI64, .dst = fin_b, .lhs = outer_mp.imm_i64(tcode, line), .rhs = cur_b, .fn_vreg = is_z, .py_line = line});
    outer_mp.st_i64(obail, 0, fin_b, line);
    outer_mp.emit({.op = MachOp::RetI64, .lhs = outer_mp.imm_i64(0, line), .py_line = line});

    unit.has_inner_exec = true;
    record_intrinsic(&unit, line, "unboxed_self_recursion", "dual_entry_bundle");
    return !outer_mp.oom() && !inner_mp.oom();
}

} // namespace

bool lower_mid_to_mach(const MidGraph& g, MachProgram& mp, MachProgram* inner_mp, bool& out_has_inner) noexcept {
    out_has_inner = false;
    if (!g.unit || !g.arena || g.blocks.empty() || g.oom()) return false;

    RetKind rec_rk = RetKind::I64;
    bool rec_pyobj = false;
    if (inner_mp && detect_unboxed_self_rec_sig(g, rec_rk, rec_pyobj)) {
        MachProgram tmp_outer(*g.arena), tmp_inner(*g.arena);
        if (try_emit_unboxed_self_rec(g, tmp_outer, tmp_inner, *g.unit, rec_rk, rec_pyobj)) {
            mp = std::move(tmp_outer);
            *inner_mp = std::move(tmp_inner);
            out_has_inner = true;
            return true;
        }
    }

    MidLowerer lower(g, mp, *g.unit, g.policy.target_arch);
    if (!lower.lower_graph()) return false;

    if (inner_mp && g.num_params == 1u && g.any_observable_side_effect == 0u && !g.oom()) {
        const size_t nv = g.vals.size();
        ArenaVec<uint8_t> bkind(*g.arena);
        ArenaVec<uint32_t> ucnt(*g.arena);
        if (bkind.resize_zeroed(nv) && ucnt.resize_zeroed(nv)) {
            bool any_ret = false, ok_1arg = true;
            uint8_t mode = 0u;
            for (BlockId b = 0u; b < g.blocks.size() && ok_1arg; ++b) {
                const auto& blk = g.blocks[b];
                if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
                for (const auto& inst : g.block_insts(b)) {
                    if (inst.op == MidOp::CallSelfDirect) { ok_1arg = false; break; }
                    if (inst.op == MidOp::BoxI64 && inst.dst < nv) bkind[inst.dst] = 1u;
                    else if (inst.op == MidOp::BoxF64 && inst.dst < nv) bkind[inst.dst] = 2u;
                    if (inst.op != MidOp::IncRef && inst.op != MidOp::DecRef && inst.op != MidOp::DecRefNoReenter) {
                        for_each_inst_use(g, inst, [&](ValId u) noexcept { if (u < nv) ++ucnt[u]; });
                    }
                }
                const uint32_t nea = static_cast<uint32_t>(blk.edge0_argc) + blk.edge1_argc;
                for (uint32_t k = 0; k < nea && blk.edge_arg_off + k < g.edge_args.size(); ++k)
                    if (const ValId ev = g.edge_args[blk.edge_arg_off + k]; ev < nv) ++ucnt[ev];
            }
            for (BlockId b = 0u; b < g.blocks.size() && ok_1arg; ++b) {
                if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
                for (const auto& inst : g.block_insts(b)) {
                    if (inst.op != MidOp::Return) continue;
                    any_ret = true;
                    const uint8_t rk = (inst.a < nv) ? bkind[inst.a] : 0u;
                    if (rk == 0u || ucnt[inst.a] != 1u || (mode != 0u && mode != rk)) { ok_1arg = false; break; }
                    mode = rk;
                }
            }
            if (ok_1arg && any_ret && mode != 0u) {
                MachProgram tmp_inner(*g.arena);
                MidLowerer inner_lower(g, tmp_inner, *g.unit, g.policy.target_arch, mode);
                if (inner_lower.lower_graph() && !g.arena->oom()) {
                    *inner_mp = std::move(tmp_inner);
                    out_has_inner = true;
                    g.unit->unboxed_1arg_kind = mode;
                }
            }
        }
    }
    return true;
}

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj, PyObject* const* sample_args, Py_ssize_t nargs,
    uint64_t current_watcher_epoch, TargetArch target_arch, bool materialize_exec,
    bool allow_type_hints, bool require_profitable, const CompileProfileView* profile_view) {
    auto unit = std::make_shared<CompiledPyUnit>();
    static std::atomic<uint64_t> g_next_id{1};
    unit->unit_uid = g_next_id.fetch_add(1u, std::memory_order_relaxed);
    unit->code_id = static_cast<uint32_t>(unit->unit_uid);
    register_unit_pending_calls(unit->unit_uid);
    if (code_obj && code_obj->co_qualname && PyUnicode_Check(code_obj->co_qualname)) {
        if (const char* q = PyUnicode_AsUTF8(code_obj->co_qualname)) unit->qualname = q;
    }
    unit->expected_nargs = static_cast<int>(nargs);
    unit->target_arch = target_arch;
    unit->compile_watcher_epoch = current_watcher_epoch;
    unit->code_obj = reinterpret_cast<PyObject*>(code_obj);
    unit->compiled_globals = func_obj ? func_obj->func_globals : nullptr;
    unit->compiled_builtins = func_obj ? func_obj->func_builtins : nullptr;
    unit->param_types.fill(ValType::PyObj);

    const bool inspect_mode = !materialize_exec;
    if (inspect_mode) unit->inspect_data = std::make_unique<InspectPayload>();
    if (!func_obj || !code_obj || nargs < 0 || nargs > 16 || code_obj->co_nlocalsplus > static_cast<int>(MAX_LOCAL_SLOTS)) {
        unit->error = "UNSUPPORTED_SIGNATURE";
        return unit;
    }

    const uint64_t trusted_mask = profile_view ? profile_view->trusted_hint_mask : (allow_type_hints ? ~0ULL : 0ULL);
    const ParamHints hints = (allow_type_hints && trusted_mask != 0ULL) ? extract_param_hints(func_obj, code_obj, trusted_mask) : ParamHints{};

    bool allow_homog = true, allow_ldicts = true;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt > 0) unit->reset_for_retry();
        dct8::lexical_scope compile_scope;
        CompileArena arena(compile_scope);
        MidGraph g(arena);
        g.root_fn = func_obj;
        g.root_co = code_obj;
        g.unit = unit.get();
        g.policy.allow_fma = false;
        g.policy.allow_fp_reassoc = false;
        g.policy.allow_type_hints = allow_type_hints;
        g.policy.inspect_mode = inspect_mode;
        g.policy.materialize_exec = materialize_exec;
        g.policy.require_profitable = require_profitable;
        g.policy.allow_homog_lists = allow_homog;
        g.policy.allow_local_dicts = allow_ldicts;
        g.policy.trusted_hint_mask = trusted_mask;
        g.policy.param_poly_mask = profile_view ? profile_view->param_poly_mask : 0ULL;
        g.policy.target_arch = target_arch;

        if (!build_mid_ssa(g, hints, sample_args, nargs) || arena.oom()) {
            if (!arena.oom() && ((allow_homog && !g.policy.allow_homog_lists) || (allow_ldicts && !g.policy.allow_local_dicts))) {
                allow_homog = g.policy.allow_homog_lists;
                allow_ldicts = g.policy.allow_local_dicts;
                continue;
            }
            unit->error = arena.oom() ? "ARENA_OOM" : "UNSUPPORTED_BYTECODE";
            return unit;
        }
        run_mid_bbv_opt(g);
        run_mid_loop_ver(g);
        run_mid_sroa_tile(g);
        if (!make_post_entry_total(g) || arena.oom()) {
            if (!arena.oom() && allow_ldicts && !g.policy.allow_local_dicts) {
                allow_ldicts = false;
                continue;
            }
            unit->error = arena.oom() ? "ARENA_OOM" : "POST_SE_TOTALIZE_FAILED";
            return unit;
        }
        run_mid_refcount(g);
        if (arena.oom()) { unit->error = "ARENA_OOM"; return unit; }
        if (inspect_mode && unit->inspect_data) dump_mid_graph(g, *unit->inspect_data);

        MachProgram main_mp(arena), inner_mp(arena);
        bool has_inner = false;
        if (!lower_mid_to_mach(g, main_mp, &inner_mp, has_inner) || arena.oom()) {
            unit->error = arena.oom() ? "ARENA_OOM" : "POST_SE_BAIL_REJECTED";
            return unit;
        }
        if (require_profitable && !is_profitable_native_unit(*unit)) { unit->error = "UNPROFITABLE_GENERIC_IR"; return unit; }

        const CompileOptions copts{.simd_mode = default_simd_mode(target_arch), .allow_fma = g.policy.allow_fma, .allow_fp_reassoc = g.policy.allow_fp_reassoc};
        InspectArtifact main_insp;
        InspectArtifact* insp_ptr = inspect_mode ? &main_insp : nullptr;
        CompiledArtifact main_art = compile_mach_program(main_mp, target_arch, copts, insp_ptr);
        if (!main_art.ok() || arena.oom()) {
            unit->compile_ok = false;
            unit->error = main_art.error ? main_art.error : "ARENA_OOM";
            return unit;
        }
        if (require_profitable && main_art.hot_code_bytes > 32768u && unit->vec_kernels.empty() && unit->generic_fallback_ops > 0u) {
            unit->compile_ok = false;
            unit->error = "UNPROFITABLE_GENERIC_IR";
            return unit;
        }
        unit->compile_ok = true;
        unit->native_code_bytes = main_art.code_size();
        if (inspect_mode && unit->inspect_data) {
            unit->copy_inspect_const_pool(main_mp);
            unit->inspect_data->reg_alloc = std::move(main_insp.reg_alloc);
            unit->inspect_data->disasm = std::move(main_insp.disasm);
        }
        if (materialize_exec && target_arch == host_arch()) {
            CompiledArtifact inner_art;
            if (has_inner) inner_art = compile_mach_program(inner_mp, target_arch, copts, nullptr);
            if ((has_inner && !inner_art.ok()) || arena.oom() ||
                !materialize_unit_bundle(arena, *unit, main_art, has_inner ? &inner_art : nullptr, insp_ptr, nullptr)) {
                unit->compile_ok = false;
                unit->error = arena.oom() ? "ARENA_OOM" : ((has_inner && inner_art.error) ? inner_art.error : "MATERIALIZE_FAILED");
            }
        }
        return unit;
    }
    return unit;
}

} // namespace v16
