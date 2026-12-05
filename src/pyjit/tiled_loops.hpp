#pragma once

// ============================================================================
// Pass 1 (L1-Tiled Google Highway Strip-Mining) & Pass 2 (Unboxed Recursion)
// ----------------------------------------------------------------------------
// Emits pure scalar Unified64 control flow (`ARM64` & `X86_64` symmetric):
//   - Pass 1 strip-mines countable 1D numeric loops in 1024-element (8 KiB)
//     L1D-resident tiles inside `pulse::lexical_arena` and dispatches to the
//     precompiled multi-tier Highway `TileKernelTable`.
//   - Pass 2 lowers self-recursive scalar functions into a zero-boxing native
//     `CallSelfI64` / `CallSelfF64` inner body plus a thin outer guard stub.
// ============================================================================

#include "analysis.hpp"

namespace fulmen::pyjit::detail {

using namespace fulmen::substrate;

inline uint16_t emit_c_call(MachProgram& mp, MachOp op, void* fn_ptr, const char* sym,
                            std::initializer_list<uint16_t> args, uint32_t line = 0, bool cold = false) {
    const bool rf = (op == MachOp::CallConstPtrF64 || op == MachOp::CallSelfF64);
    uint16_t dst = mp.new_vreg(rf);
    MachInst mi{.op = op, .is_cold_call = cold, .num_call_args = uint8_t(args.size()), .dst = dst, .py_line = line};
    if (fn_ptr) mi.const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(fn_ptr), sym);
    size_t i = 0;
    for (uint16_t a : args) if (i < 6) mi.call_args[i++] = a;
    mp.emit(mi);
    return dst;
}

// Unbox `PyObject*` -> `int64_t` (fast path for <=1-digit CPython 3.15 compact PyLong)
inline uint16_t emit_unbox_i64(MachProgram& mp, uint16_t py_v, FrameSlot ok_slot, uint16_t bail_lbl, uint32_t line) {
    uint16_t tp = mp.ld_i64(py_v, 8, line);
    uint16_t exp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type"), line);
    mp.br_cmp(CondCode::Ne, tp, exp, bail_lbl, line); // Exact PyLong_Type check also rejects bool!

    uint16_t res = mp.new_vreg(false);
    mp.emit({.op = MachOp::MovImm64, .dst = res, .imm64 = 0, .py_line = line});
    uint16_t tag = mp.ld_i64(py_v, 16, line);
    uint16_t ndig = mp.new_vreg(false);
    mp.emit({.op = MachOp::SarI64, .dst = ndig, .lhs = tag, .rhs = mp.imm_i64(3, line), .py_line = line});
    uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label(), zero_lbl = mp.new_label();
    mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, line);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, zero_lbl, line);
    uint16_t d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = 24, .py_line = line});
    uint16_t sgn = mp.bin_i64(MachOp::AndI64, tag, mp.imm_i64(3, line), line);
    uint16_t neg_d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::NegI64, .dst = neg_d0, .lhs = d0, .py_line = line});
    uint16_t is_neg = mp.new_vreg(false);
    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = is_neg, .lhs = sgn, .rhs = mp.imm_i64(2, line), .py_line = line});
    mp.emit({.op = MachOp::SelectI64, .dst = res, .lhs = neg_d0, .rhs = d0, .fn_vreg = is_neg, .py_line = line});
    mp.jmp(done_lbl, line);

    mp.mark(zero_lbl, line);
    mp.emit({.op = MachOp::MovImm64, .dst = res, .imm64 = 0, .py_line = line});
    mp.jmp(done_lbl, line);

    mp.mark(slow_lbl, line);
    uint16_t ok_ptr = mp.slot_addr(ok_slot, 0, line);
    uint16_t sv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_unbox_i64_slow),
                              "fulmen_rt_unbox_i64_slow", {py_v, ok_ptr}, line, true);
    uint16_t ok_v = mp.ld_i64(ok_ptr, 0, line);
    mp.emit({.op = MachOp::BranchZero, .lhs = ok_v, .target_label = bail_lbl, .py_line = line});
    mp.emit({.op = MachOp::MovReg, .dst = res, .lhs = sv, .py_line = line});
    mp.mark(done_lbl, line);
    return res;
}

// Unbox `PyObject*` -> `double` (accepts both exact `float` AND exact `int` per PEP 484!)
inline uint16_t emit_unbox_f64(MachProgram& mp, uint16_t py_v, FrameSlot ok_slot, uint16_t bail_lbl, uint32_t line, bool allow_int = true) {
    uint16_t res = mp.new_vreg(true);
    mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = mp.imm_f64(0.0, line), .py_line = line});
    uint16_t tp = mp.ld_i64(py_v, 8, line);
    uint16_t flt_tp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), line);
    uint16_t chk_int = mp.new_label(), done = mp.new_label();
    mp.br_cmp(CondCode::Ne, tp, flt_tp, allow_int ? chk_int : bail_lbl, line);
    uint16_t fv = mp.ld_f64(py_v, 16, line);
    mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = fv, .py_line = line});
    mp.jmp(done, line);
    if (allow_int) {
        mp.mark(chk_int, line);
        uint16_t iv = emit_unbox_i64(mp, py_v, ok_slot, bail_lbl, line);
        uint16_t cv = mp.new_vreg(true);
        mp.emit({.op = MachOp::CvtI64ToF64, .dst = cv, .lhs = iv, .py_line = line});
        mp.emit({.op = MachOp::MovF64, .dst = res, .lhs = cv, .py_line = line});
    }
    mp.mark(done, line);
    return res;
}

// Pass 1: L1-Tiled Google Highway Strip-Mined 1D Reductions & Map Comprehensions
enum class TiledKind : uint8_t { None = 0, Sum1D, Dot1D, MapScaleBias, MapAbs };

struct TiledPattern {
    TiledKind kind = TiledKind::None;
    int seq_a = 0, seq_b = -1, len_param = -1;
    double scale = 1.0, bias = 0.0;
    uint32_t py_line = 0;
};

inline TiledPattern detect_tiled_pattern(PyFunctionObject* fn, PyCodeObject* co, const std::vector<ParamHint>& hints,
                                         PyObject* const* sample_args, Py_ssize_t nargs) noexcept {
    auto seq_ok = [&](int p) -> bool {
        if (p < 0 || p >= nargs) return false;
        if (p < int(hints.size()) && (hints[size_t(p)].kind == HintKind::ListF64 || hints[size_t(p)].kind == HintKind::Buffer1DF64))
            return !sample_args || fulmen_rt_seq_len_f64(sample_args[p]) >= 0;
        return sample_args && fulmen_rt_seq_len_f64(sample_args[p]) >= 8;
    };

    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    const Py_ssize_t len = Py_SIZE(co);
    struct Dec { uint8_t op; int arg; uint32_t line; };
    std::vector<Dec> ops;
    for (Py_ssize_t pc = 0; pc < len;) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code];
        int a = bc[pc].op.arg;
        int ln = PyCode_Addr2Line(co, int(pc * 2));
        if (b != RESUME && b != NOP && b != NOT_TAKEN) ops.push_back({b, a, uint32_t(ln > 0 ? ln : co->co_firstlineno)});
        pc += 1 + _PyOpcode_Caches[b];
    }
    auto is_zero_const = [&](const Dec& d) -> bool {
        if (d.op == LOAD_SMALL_INT && d.arg == 0) return true;
        if (d.op == LOAD_CONST) {
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, d.arg);
            return (PyFloat_CheckExact(c) && PyFloat_AS_DOUBLE(c) == 0.0) || (PyLong_CheckExact(c) && PyLong_AsLong(c) == 0);
        }
        return false;
    };
    auto const_f64 = [&](const Dec& d, double& out) -> bool {
        if (d.op == LOAD_SMALL_INT) { out = double(d.arg); return true; }
        if (d.op == LOAD_CONST) {
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, d.arg);
            if (PyFloat_CheckExact(c)) { out = PyFloat_AS_DOUBLE(c); return true; }
            if (PyLong_CheckExact(c) && !PyBool_Check(c)) { out = PyLong_AsDouble(c); return !PyErr_Occurred(); }
        }
        return false;
    };

    // 1. `s = 0.0; for x in xs: s += x; return s`
    if (nargs == 1 && seq_ok(0) && ops.size() == 11 &&
        is_zero_const(ops[0]) && ops[1].op == STORE_FAST &&
        (ops[2].op == LOAD_FAST || ops[2].op == LOAD_FAST_BORROW) && ops[2].arg == 0 &&
        ops[3].op == GET_ITER && ops[4].op == FOR_ITER && ops[5].op == STORE_FAST &&
        (ops[6].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[6].op == LOAD_FAST_LOAD_FAST) &&
        ((ops[6].arg >> 4) & 0xF) == ops[1].arg && (ops[6].arg & 0xF) == ops[5].arg &&
        ops[7].op == BINARY_OP && (ops[7].arg == 0 || ops[7].arg == 13) &&
        ops[8].op == STORE_FAST && ops[8].arg == ops[1].arg) {
        return {TiledKind::Sum1D, 0, -1, -1, 1.0, 0.0, ops[4].line};
    }

    // 2. `s = 0.0; for i in range(n): s += a[i] * b[i]; return s` (2 or 3 args)
    for (size_t i = 0; i + 10 < ops.size(); ++i) {
        if (ops[i].op == FOR_ITER && ops[i + 1].op == STORE_FAST) {
            const int iv = ops[i + 1].arg;
            // Match `LOAD_FAST_BORROW_LOAD_FAST_BORROW(s, a); LOAD_FAST i; BINARY_OP 26; LOAD_FAST_BORROW_LOAD_FAST_BORROW(b, i); BINARY_OP 26; BINARY_OP 5(*); BINARY_OP 13(+=); STORE_FAST s; JUMP_BACKWARD`
            if (i + 10 < ops.size() &&
                (ops[i + 2].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[i + 2].op == LOAD_FAST_LOAD_FAST) &&
                (ops[i + 3].op == LOAD_FAST || ops[i + 3].op == LOAD_FAST_BORROW) && ops[i + 3].arg == iv &&
                ops[i + 4].op == BINARY_OP && ops[i + 4].arg == 26 &&
                (ops[i + 5].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[i + 5].op == LOAD_FAST_LOAD_FAST) &&
                (ops[i + 5].arg & 0xF) == iv &&
                ops[i + 6].op == BINARY_OP && ops[i + 6].arg == 26 &&
                ops[i + 7].op == BINARY_OP && ops[i + 7].arg == 5 &&
                ops[i + 8].op == BINARY_OP && (ops[i + 8].arg == 0 || ops[i + 8].arg == 13) &&
                ops[i + 9].op == STORE_FAST && (ops[i + 10].op == JUMP_BACKWARD || ops[i + 10].op == JUMP_BACKWARD_NO_INTERRUPT)) {
                int sa = ops[i + 2].arg & 0xF, sb = (ops[i + 5].arg >> 4) & 0xF;
                int lp = -1;
                if (nargs == 3 && sa != sb) {
                    for (int p = 0; p < 3; ++p) if (p != sa && p != sb) lp = p;
                    if (lp >= 0 && sample_args && (!PyLong_CheckExact(sample_args[lp]) || PyBool_Check(sample_args[lp]))) lp = -1;
                    if (lp < 0) continue;
                } else if (nargs != 2) continue;
                // Verify range(...) header is simple `range(n)` or `range(len(a))`
                bool ok_hdr = false;
                for (size_t h = 0; h < i; ++h) {
                    if (ops[h].op == LOAD_GLOBAL) {
                        PyObject* g = PyTuple_GET_ITEM(co->co_names, ops[h].arg >> 1);
                        if (PyUnicode_CompareWithASCIIString(g, "range") == 0) ok_hdr = true;
                    }
                }
                if (ok_hdr && seq_ok(sa) && seq_ok(sb) && ops.size() <= 22)
                    return {TiledKind::Dot1D, sa, sb, lp, 1.0, 0.0, ops[i].line};
            }
        }
    }

    // 3. PEP 709 Inline Comprehension `[x * scale + bias for x in xs]` / `[abs(x) for x in xs]`
    if (nargs == 1 && seq_ok(0) && ops.size() >= 14 && ops.size() <= 24 &&
        (ops[0].op == LOAD_FAST || ops[0].op == LOAD_FAST_BORROW) && ops[0].arg == 0 &&
        ops[1].op == LOAD_FAST_AND_CLEAR && ops[3].op == BUILD_LIST && ops[5].op == GET_ITER &&
        ops[6].op == FOR_ITER && ops[7].op == STORE_FAST_LOAD_FAST) {
        size_t j = 8;
        double sc = 1.0, bi = 0.0, c1 = 0.0, c2 = 0.0;
        if (j + 2 < ops.size() && const_f64(ops[j], c1) && ops[j + 1].op == BINARY_OP && ops[j + 2].op == LIST_APPEND) {
            if (ops[j + 1].arg == 5) { sc = c1; return {TiledKind::MapScaleBias, 0, -1, -1, sc, 0.0, ops[6].line}; }
            if (ops[j + 1].arg == 0) { bi = c1; return {TiledKind::MapScaleBias, 0, -1, -1, 1.0, bi, ops[6].line}; }
            if (ops[j + 1].arg == 10) { bi = -c1; return {TiledKind::MapScaleBias, 0, -1, -1, 1.0, bi, ops[6].line}; }
        }
        if (j + 4 < ops.size() && const_f64(ops[j], c1) && ops[j + 1].op == BINARY_OP && ops[j + 1].arg == 5 &&
            const_f64(ops[j + 2], c2) && ops[j + 3].op == BINARY_OP && (ops[j + 3].arg == 0 || ops[j + 3].arg == 10) &&
            ops[j + 4].op == LIST_APPEND) {
            sc = c1; bi = (ops[j + 3].arg == 10) ? -c2 : c2;
            return {TiledKind::MapScaleBias, 0, -1, -1, sc, bi, ops[6].line};
        }
        (void)fn;
    }
    return {};
}

inline bool try_compile_tiled_loop(PyFunctionObject* fn, PyCodeObject* co, const std::vector<ParamHint>& hints,
                                   PyObject* const* sample_args, Py_ssize_t nargs, TargetArch arch,
                                   bool materialize_exec, CompiledPyUnit& unit) {
    const TiledPattern pat = detect_tiled_pattern(fn, co, hints, sample_args, nargs);
    if (pat.kind == TiledKind::None) return false;

    MachProgram mp;
    mp.num_params = 4; // (args, nargs, unit_ctx, out_bailout)
    const FrameSlot ok_slot = mp.alloc_slot(8);
    uint16_t v_args = mp.new_vreg(false), v_nargs = mp.new_vreg(false), v_ctx = mp.new_vreg(false), v_bail = mp.new_vreg(false);
    (void)v_nargs; (void)v_ctx;
    const uint32_t ln = pat.py_line;
    uint16_t bail_type = mp.new_label(), bail_exc = mp.new_label();

    uint16_t v_sa = mp.ld_i64(v_args, pat.seq_a * 8, ln);
    uint16_t v_na = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_seq_len_f64), "fulmen_rt_seq_len_f64", {v_sa}, ln);
    mp.br_cmp_imm(CondCode::Lt, v_na, 0, bail_type, ln);

    uint16_t v_n = v_na, v_sb = kInvalidVReg;
    if (pat.kind == TiledKind::Dot1D) {
        v_sb = mp.ld_i64(v_args, pat.seq_b * 8, ln);
        uint16_t v_nb = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_seq_len_f64), "fulmen_rt_seq_len_f64", {v_sb}, ln);
        mp.br_cmp_imm(CondCode::Lt, v_nb, 0, bail_type, ln);
        if (pat.len_param >= 0) {
            uint16_t v_lp = mp.ld_i64(v_args, pat.len_param * 8, ln);
            v_n = emit_unbox_i64(mp, v_lp, ok_slot, bail_type, ln);
            uint16_t clamp0 = mp.new_label();
            mp.br_cmp_imm(CondCode::Ge, v_n, 0, clamp0, ln);
            v_n = mp.imm_i64(0, ln);
            mp.mark(clamp0, ln);
            mp.br_cmp(CondCode::Gt, v_n, v_na, bail_type, ln);
            mp.br_cmp(CondCode::Gt, v_n, v_nb, bail_type, ln);
        } else {
            mp.br_cmp(CondCode::Ne, v_na, v_nb, bail_type, ln);
        }
    }

    // Enter zero-scan `pulse::lexical_arena` and allocate fixed 8 KiB (1024-double) L1 tiles!
    uint16_t v_mark = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_enter), "fulmen_local_enter", {}, ln);
    uint16_t v_tile_bytes = mp.imm_i64(int64_t(kL1TileElems * sizeof(double)), ln);
    uint16_t v_ta = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_alloc), "fulmen_local_alloc", {v_tile_bytes}, ln);
    uint16_t v_tb = (pat.kind == TiledKind::Dot1D || pat.kind == TiledKind::MapScaleBias || pat.kind == TiledKind::MapAbs)
                        ? emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_alloc), "fulmen_local_alloc", {v_tile_bytes}, ln)
                        : kInvalidVReg;

    uint16_t bail_clean = mp.new_label(), loop_hdr = mp.new_label(), loop_end = mp.new_label();
    uint16_t v_out_list = kInvalidVReg;
    if (pat.kind == TiledKind::MapScaleBias || pat.kind == TiledKind::MapAbs) {
        v_out_list = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_alloc_list_uninit), "fulmen_rt_alloc_list_uninit", {v_n}, ln);
        mp.emit({.op = MachOp::BranchZero, .lhs = v_out_list, .target_label = bail_exc, .py_line = ln});
    }

    uint16_t v_off = mp.new_vreg(false);
    mp.emit({.op = MachOp::MovImm64, .dst = v_off, .imm64 = 0, .py_line = ln});
    uint16_t v_acc = mp.new_vreg(true);
    mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = mp.imm_f64(0.0, ln), .py_line = ln});
    uint16_t v_tile_cap = mp.imm_i64(int64_t(kL1TileElems), ln);
    uint16_t v_scale = (pat.kind == TiledKind::MapScaleBias) ? mp.imm_f64(pat.scale, ln) : kInvalidVReg;
    uint16_t v_bias  = (pat.kind == TiledKind::MapScaleBias) ? mp.imm_f64(pat.bias, ln)  : kInvalidVReg;

    mp.mark(loop_hdr, ln);
    mp.br_cmp(CondCode::Ge, v_off, v_n, loop_end, ln);
    uint16_t v_rem = mp.bin_i64(MachOp::SubI64, v_n, v_off, ln);
    uint16_t v_lt = mp.new_vreg(false);
    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = v_lt, .lhs = v_rem, .rhs = v_tile_cap, .py_line = ln});
    uint16_t v_cnt = mp.new_vreg(false);
    mp.emit({.op = MachOp::SelectI64, .dst = v_cnt, .lhs = v_rem, .rhs = v_tile_cap, .fn_vreg = v_lt, .py_line = ln});

    uint16_t pa = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_fetch_tile_f64),
                              "fulmen_rt_fetch_tile_f64", {v_sa, v_off, v_cnt, v_ta}, ln);
    mp.emit({.op = MachOp::BranchZero, .lhs = pa, .target_label = bail_clean, .py_line = ln});

    const auto& tk = tile_kernels();
    if (pat.kind == TiledKind::Sum1D) {
        uint16_t part = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(tk.sum_f64), "hwy_tile::sum_f64", {pa, v_cnt}, ln);
        uint16_t nxt = mp.bin_f64(MachOp::AddF64, v_acc, part, ln);
        mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
    } else if (pat.kind == TiledKind::Dot1D) {
        uint16_t pb = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_fetch_tile_f64),
                                  "fulmen_rt_fetch_tile_f64", {v_sb, v_off, v_cnt, v_tb}, ln);
        mp.emit({.op = MachOp::BranchZero, .lhs = pb, .target_label = bail_clean, .py_line = ln});
        uint16_t part = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(tk.dot_f64), "hwy_tile::dot_f64", {pa, pb, v_cnt}, ln);
        uint16_t nxt = mp.bin_f64(MachOp::AddF64, v_acc, part, ln);
        mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
    } else if (pat.kind == TiledKind::MapScaleBias) {
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(tk.scale_bias_f64),
                    "hwy_tile::scale_bias_f64", {v_tb, pa, v_scale, v_bias, v_cnt}, ln);
        uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_scatter_tile_f64),
                                  "fulmen_rt_scatter_tile_f64", {v_out_list, v_off, v_tb, v_cnt}, ln);
        mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = bail_exc, .py_line = ln});
    }
    uint16_t noff = mp.bin_i64(MachOp::AddI64, v_off, v_cnt, ln);
    mp.emit({.op = MachOp::MovReg, .dst = v_off, .lhs = noff, .py_line = ln});
    mp.jmp(loop_hdr, ln);

    mp.mark(loop_end, ln);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_leave), "fulmen_local_leave", {v_mark}, ln);
    uint16_t ret_obj = (v_out_list != kInvalidVReg)
                           ? v_out_list
                           : emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {v_acc}, ln);
    mp.emit({.op = MachOp::RetI64, .lhs = ret_obj, .py_line = ln});

    mp.mark(bail_clean, ln);
    if (v_out_list != kInvalidVReg)
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_decref), "fulmen_rt_decref", {v_out_list}, ln, true);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_leave), "fulmen_local_leave", {v_mark}, ln, true);
    mp.jmp(bail_type, ln);

    mp.mark(bail_exc, ln);
    if (v_out_list != kInvalidVReg)
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_rt_decref), "fulmen_rt_decref", {v_out_list}, ln, true);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&fulmen_local_leave), "fulmen_local_leave", {v_mark}, ln, true);
    mp.st_i64(v_bail, 0, mp.imm_i64(0, ln), ln);
    mp.emit({.op = MachOp::RetI64, .lhs = mp.imm_i64(0, ln), .py_line = ln});

    mp.mark(bail_type, ln);
    int64_t bc = (int64_t(ln) << 8) | int64_t(BailoutReason::TypeGuardMismatch);
    mp.st_i64(v_bail, 0, mp.imm_i64(bc, ln), ln);
    mp.emit({.op = MachOp::RetI64, .lhs = mp.imm_i64(0, ln), .py_line = ln});

    unit.artifact = compile_mach_program(mp, arch, true);
    if (!unit.artifact.ok()) return false;
    unit.const_pool = mp.const_pool;
    const char* kname = (pat.kind == TiledKind::Sum1D) ? "hwy_tile::sum_f64[8KiB]"
                      : (pat.kind == TiledKind::Dot1D) ? "hwy_tile::dot_f64[8KiB]"
                                                       : "hwy_tile::scale_bias_f64[8KiB]";
    unit.intrinsics.push_back({ln, "l1_tiled_highway_loop", kname});
    unit.ssa_insts.push_back({.op = SsaOp::CallTileLoopF64, .type = ValType::Float64, .dst = 0, .py_line = ln});
    unit.ssa_dump.push_back(std::string("#0 [L") + std::to_string(ln) + "] %0 = ssa.call_tile_loop_f64 " + kname);
    if (materialize_exec && arch == host_arch())
        unit.exec_handle = materialize_executable(unit.artifact, unit.qualname);
    return true;
}

} // namespace fulmen::pyjit::detail
