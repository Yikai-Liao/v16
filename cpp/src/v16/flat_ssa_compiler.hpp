// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>

#include "analysis.hpp"
#include "cpython_core_island.hpp"
#include "mixed_compiler.hpp"
#include "py_runtime.hpp"
#include "ssa_values.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/mach_ir.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"

namespace v16::detail {

struct MixedSsaCompiler : MixedSsaState {
    using MixedSsaState::MixedSsaState;

    struct Checkpoint {
        size_t insts_n, cp_n, ssa_n, dump_n, intr_n, miss_n, refs_n, sroa_n;
        size_t apic_n, mpic_n, wd_n, wdk_n, wf_n;
        uint16_t nv, nl;
        int nps;
        bool se;
    };
    struct JoinStackSlot {
        bool passthrough = false;
        BVal tmpl;
        LocalHome home;
    };

    void emit_u1(MachOp op, uint16_t d, uint16_t s) {
        mp.emit({.op = op, .dst = d, .lhs = s, .py_line = cur_line});
    }
    void emit_br(MachOp op, uint16_t v, uint16_t lbl) {
        mp.emit({.op = op, .lhs = v, .target_label = lbl, .py_line = cur_line});
    }
    uint16_t emit_cmp(MachOp op, CondCode cc, uint16_t a, uint16_t b) {
        uint16_t d = mp.new_vreg(false);
        mp.emit({.op = op, .cond = cc, .dst = d, .lhs = a, .rhs = b, .py_line = cur_line});
        return d;
    }
    template <typename ColdFn>
    uint16_t join_vreg(bool is_f, uint16_t fast_v, uint16_t slow_lbl, ColdFn&& cold_fn) {
        uint16_t out = mp.new_vreg(is_f), done = mp.new_label();
        emit_u1(is_f ? MachOp::MovF64 : MachOp::MovReg, out, fast_v);
        mp.jmp(done, cur_line);
        mp.mark(slow_lbl, cur_line);
        uint16_t cv = cold_fn();
        emit_u1(is_f ? MachOp::MovF64 : MachOp::MovReg, out, cv);
        mp.mark(done, cur_line);
        return out;
    }
    template <typename ColdFn>
    BVal join_boxed_obj(uint16_t fast_o, uint16_t slow_lbl, ColdFn&& cold_fn,
                        PyTypeObject* rtp = nullptr) {
        uint16_t out = join_vreg(false, fast_o, slow_lbl,
                                 [&] { return keep_in_nursery(cold_fn()); });
        return BVal::make_obj(out, nullptr, rtp);
    }
    template <typename ColdFn>
    BVal join_guarded(ValType vt, uint16_t fast_v, uint16_t slow_lbl, ColdFn&& cold_fn,
                      PyTypeObject* rtp = nullptr, I64Bound bd = I64Bound::Unknown) {
        const bool is_f = (vt == ValType::Float64);
        uint16_t out_v = mp.new_vreg(is_f), out_o = mp.new_vreg(false), done = mp.new_label();
        emit_u1(is_f ? MachOp::MovF64 : MachOp::MovReg, out_v, fast_v);
        mov_imm(out_o, 0);
        mp.jmp(done, cur_line);
        mp.mark(slow_lbl, cur_line);
        emit_unbox_or_keep_guarded(vt, cold_fn(), out_v, out_o);
        mp.mark(done, cur_line);
        return BVal::make_guarded(vt, out_v, out_o, rtp, bd);
    }
    static constexpr HomeKind scalar_home(ValType vt) noexcept {
        return (vt == ValType::Float64) ? HomeKind::Float64
             : (vt == ValType::Bool)    ? HomeKind::Bool : HomeKind::Int64;
    }
    static void init_borrowed_home(LocalHome& h, const BVal& ia) noexcept {
        h.kind = HomeKind::BorrowedObj;
        h.vreg = ia.vreg;
        h.known_const = ia.known_const;
        h.exact_tp = ia.exact_tp;
        h.sample_inst = ia.sample_inst;
        h.elem_vt = ia.elem_vt;
    }
    void note_unbox_bail_blocked(int slot) noexcept {
        emitted_forbidden_bail = true;
        if (slot >= 0 && slot < 64) retry_pyslot_mask |= (1ULL << slot);
        else retry_with_boxed_joins = true;
    }
    uint16_t select_i64(uint16_t t, uint16_t f, uint16_t cond) {
        uint16_t d = mp.new_vreg(false);
        mp.emit({.op = MachOp::SelectI64, .dst = d, .lhs = t, .rhs = f, .fn_vreg = cond,
                 .py_line = cur_line});
        return d;
    }
    void mov_i64(uint16_t d, uint16_t s) { emit_u1(MachOp::MovReg, d, s); }
    void mov_f64(uint16_t d, uint16_t s) { emit_u1(MachOp::MovF64, d, s); }
    void mov_imm(uint16_t d, int32_t v) {
        mp.emit({.op = MachOp::MovImm64, .dst = d, .imm64 = v, .py_line = cur_line});
    }
    void br_z(uint16_t v, uint16_t lbl) { emit_br(MachOp::BranchZero, v, lbl); }
    void br_nz(uint16_t v, uint16_t lbl) { emit_br(MachOp::BranchNonZero, v, lbl); }
    uint16_t cmp_i64(CondCode cc, uint16_t a, uint16_t b) {
        return emit_cmp(MachOp::CmpI64, cc, a, b);
    }
    uint16_t cmp_f64(CondCode cc, uint16_t a, uint16_t b) {
        return emit_cmp(MachOp::CmpF64, cc, a, b);
    }
    uint16_t bitcast_f64_i64(uint16_t fv) {
        uint16_t d = mp.new_vreg(false);
        emit_u1(MachOp::BitcastF64ToI64, d, fv);
        return d;
    }
    uint16_t ld_cp_ptr(const void* p, const char* sym) {
        return mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(p), sym), cur_line);
    }
    uint16_t emit_list_slot_ptr(uint16_t list_v, uint16_t idx_v) {
        uint16_t items = mp.ld_i64(list_v, abi::PYLIST_ITEM_OFF, cur_line);
        return mp.bin_i64(MachOp::AddI64, items,
                          mp.bin_i64(MachOp::ShlI64, idx_v, mp.imm_i64(3, cur_line), cur_line),
                          cur_line);
    }
    static BVal tuple_elem(const BVal& t, size_t i) noexcept {
        BVal r;
        r.kind = (t.agg_vt[i] == ValType::PyObj) ? BKind::PyObj : BKind::Scalar;
        r.vt = t.agg_vt[i]; r.vreg = t.agg_v[i]; r.exact_tp = t.agg_tp[i]; r.elem_vt = t.agg_evt[i];
        return r;
    }
    static BVal make_borrowed_obj(uint16_t v, PyTypeObject* tp = nullptr,
                                  ValType evt = ValType::Unknown, PyObject* s = nullptr) noexcept {
        return BVal::make_obj(v, nullptr, tp, evt, s, true);
    }

    uint16_t box_val(const BVal& v) { return box_val_impl(v, true); }
    uint16_t box_owned_ret(const BVal& v) { return box_val_impl(v, false); }

    uint16_t stage_qwords_to_vc(std::span<const uint16_t> words);
    uint16_t stage_vc_args(std::span<const BVal> args);
    void emit_cold_raise_void(void* fn_ptr, const char* sym, uint16_t err_lbl);
    uint16_t box_val_impl(const BVal& v, bool nursery);
    uint16_t to_f64(const BVal& v, int slot = -1);
    uint16_t to_f64_ic_safe(const BVal& v);
    uint16_t to_i64(const BVal& v, int slot = -1);
    uint16_t to_truthy_i64(const BVal& v);
    BVal load_const_val(PyObject* c);
    Checkpoint save_ckpt() const;
    void restore_ckpt(const Checkpoint& c);
    void store_to_home(const LocalHome& h, const BVal& v, int slot = -1);
    BVal load_from_home(const LocalHome& h);
    bool compile_frame(PyFunctionObject* fn, PyCodeObject* co, std::span<const BVal> init_args,
                       std::span<const LocalHome> root_homes,
                       const ArenaHashSet<std::string_view>& mut_attrs, int depth,
                       BVal& out_inline_ret, const BytecodeCfg* precomputed_cfg = nullptr);

    uint16_t emit_checked_seq_index(uint16_t seq_v, uint16_t idx_v, uint16_t slow_lbl);
    uint16_t emit_array_f64_ptr(uint16_t arr_v, uint16_t idx_v, uint16_t slow_lbl);
    uint16_t emit_try_unbox_1digit_i64(uint16_t py_v, uint16_t slow_lbl);
    void emit_unbox_or_keep_guarded(ValType vt, uint16_t sr, uint16_t out_v, uint16_t out_obj);
    uint16_t emit_guard_f64_operand(const BVal& v, uint16_t slow_lbl, bool cmp_exact = false);
    uint16_t emit_guard_i64_operand(const BVal& v, uint16_t slow_lbl);
    BVal finish_i64_unary_ovf(uint16_t fast_v, uint16_t ovf_lbl, PyObject* (*rt_fn)(PyObject*),
                              const char* sym, const BVal& orig);
    BVal eval_unary_num(const BVal& x, bool invert);
    BVal eval_binary_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op = 0, int depth = 0);
    BVal eval_compare_op(int oparg, BVal lhs, BVal rhs, uint8_t raw_op = 0);
    bool eval_store_subscr(const BVal& cont, const BVal& sub, const BVal& val, uint8_t raw_op,
                           int depth);

    void record_inlined_func(PyFunctionObject* inl_fn, const char* intr_kind = nullptr,
                             const char* intr_detail = nullptr,
                             PyTypeObject* keep_tp = nullptr);
    void emit_method_unshadowed_guard(uint16_t self_o, uint16_t otp, PyTypeObject* guard_cls,
                                      PyObject* mname, uint16_t slow_lbl);
    AttrPicSite* alloc_attr_pic(PyObject* attr_name, PyTypeObject* seed_tp = nullptr);
    MethPicSite* alloc_meth_pic(PyObject* meth_name, PyTypeObject* seed_tp = nullptr,
                                PyFunctionObject* seed_fn = nullptr, uint32_t seed_ver = 0);
    void emit_attr_store_guard(uint16_t py_o, PyTypeObject* tp, uint32_t exp_ver, bool is_slot,
                               uint16_t fail_lbl);
    BVal finalize_call_obj(uint16_t r, bool discard, int dest_ps = -1, PyTypeObject* rtp = nullptr);
    bool can_inline_callee(PyFunctionObject* fn, PyCodeObject* co, int depth) const noexcept;
    bool resolve_inline_args(PyFunctionObject* fn, PyCodeObject* co, ArenaVec<BVal>& args);
    bool run_inlined_callee(PyFunctionObject* fn, PyCodeObject* co, const BVal* prefix_self,
                            std::span<const BVal> args, int depth, BVal& out_ret);
    bool try_inline_dunder(PyTypeObject* dtp, const char* dnm, std::initializer_list<BVal> args,
                           int depth, BVal& out_ret, bool preserve_rs = false, bool bump = false);
    bool eval_load_attr_bc(const BVal& obj, PyObject* anm, bool is_meth, uint8_t raw_op,
                           const v16::core::CoreCodeUnit* cp, int depth, ArenaVec<BVal>& stk);
    BVal eval_load_attr(const BVal& obj, PyObject* attr_name, uint8_t raw_op,
                        const v16::core::CoreCodeUnit* cache_ptr);
    void eval_store_attr(const BVal& obj, PyObject* attr_name, const BVal& val, uint8_t raw_op,
                         const v16::core::CoreCodeUnit* cache_ptr);
    uint16_t emit_pic_vcmethod_call(uint16_t mpic_v, uint16_t self_o, std::span<const BVal> pargs,
                                    int64_t total_pos_args, uint16_t kw_o, bool cold);
    BVal eval_call(const BVal& fn_val, const BVal& self_val, std::span<const BVal> pos_args,
                   PyObject* kwnames, const ArenaHashSet<std::string_view>& mut_attrs, int depth,
                   bool discard_result = false, int dest_pyslot = -1);
};

static_assert(sizeof(MixedSsaCompiler) == sizeof(MixedSsaState));
static_assert(alignof(MixedSsaCompiler) == alignof(MixedSsaState));

} // namespace v16::detail
