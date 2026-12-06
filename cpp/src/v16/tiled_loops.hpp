#pragma once

// ============================================================================
// Pass 1 (L1-Tiled Google Highway Strip-Mining) & Pass 2 (Unboxed Recursion)
// ----------------------------------------------------------------------------
// Emits pure scalar Unified64 control flow (`ARM64` & `X86_64` symmetric):
//   - Pass 1 strip-mines countable 1D numeric loops in 1024-element (8 KiB)
//     L1D-resident tiles inside `dct8::lexical_arena` and dispatches to the
//     precompiled multi-tier Highway `TileKernelTable`.
//   - Pass 2 lowers self-recursive scalar functions into a zero-boxing native
//     `CallSelfI64` / `CallSelfF64` inner body plus a thin outer guard stub.
// ============================================================================

#include "analysis.hpp"
#include "v16/direct_dispatch.hpp"

namespace v16::detail {

using namespace v16::substrate;

inline uint16_t emit_c_call(MachProgram& mp, MachOp op, void* fn_ptr, const char* sym,
                            std::initializer_list<uint16_t> args, uint32_t line = 0, bool cold = false) {
    const bool rf = (op == MachOp::CallConstPtrF64 || op == MachOp::CallSelfF64);
    uint16_t dst = mp.new_vreg(rf);
    MachInst mi{.op = op, .is_cold_call = cold, .num_call_args = uint8_t(args.size()), .dst = dst, .call_arg_off = mp.push_call_args(args), .py_line = line};
    if (fn_ptr) mi.const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(fn_ptr), sym);
    mp.emit(mi);
    return dst;
}

inline ExecutableCode materialize_single(const CompiledArtifact& art, std::string_view sym) noexcept {
    const CodeEntrySpec spec{&art, sym};
    return materialize(std::span<const CodeEntrySpec>{&spec, 1});
}

// Unbox `PyObject*` -> `int64_t` (fast path for <=1-digit CPython 3.15 compact PyLong)
inline uint16_t emit_unbox_i64(MachProgram& mp, uint16_t py_v, FrameSlot ok_slot, uint16_t bail_lbl, uint32_t line) {
    uint16_t tp = mp.ld_i64(py_v, abi::PYOBJECT_TYPE_OFF, line);
    uint16_t exp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type"), line);
    mp.br_cmp(CondCode::Ne, tp, exp, bail_lbl, line); // Exact PyLong_Type check also rejects bool!

    uint16_t res = mp.new_vreg(false);
    mp.emit({.op = MachOp::MovImm64, .dst = res, .imm64 = 0, .py_line = line});
    uint16_t tag = mp.ld_i64(py_v, abi::PYLONG_LV_TAG_OFF, line);
    uint16_t ndig = mp.new_vreg(false);
    mp.emit({.op = MachOp::SarI64, .dst = ndig, .lhs = tag, .rhs = mp.imm_i64(3, line), .py_line = line});
    uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label(), zero_lbl = mp.new_label();
    mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, line);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, zero_lbl, line);
    uint16_t d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF, .py_line = line});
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
    uint16_t sv = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_unbox_i64_slow),
                              "v16_rt_unbox_i64_slow", {py_v, ok_ptr}, line, true);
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
    uint16_t tp = mp.ld_i64(py_v, abi::PYOBJECT_TYPE_OFF, line);
    uint16_t flt_tp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type"), line);
    uint16_t chk_int = mp.new_label(), done = mp.new_label();
    mp.br_cmp(CondCode::Ne, tp, flt_tp, allow_int ? chk_int : bail_lbl, line);
    uint16_t fv = mp.ld_f64(py_v, abi::PYFLOAT_FVAL_OFF, line);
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
enum class TiledKind : uint8_t { None = 0, Sum1D, Dot1D, MapScaleBias };

struct TiledPattern {
    TiledKind kind = TiledKind::None;
    int seq_a = 0, seq_b = -1, len_param = -1;
    double scale = 1.0, bias = 0.0;
    uint32_t py_line = 0;
    uint8_t sb_flags = 0; // bit 0: apply scale, bit 1: apply bias
};

inline TiledPattern detect_tiled_pattern(CompileArena& arena, PyFunctionObject* fn, PyCodeObject* co, const ParamHints& hints,
                                         PyObject* const* sample_args, Py_ssize_t nargs) noexcept {
    auto seq_ok = [&](int p) -> bool {
        if (p < 0 || p >= nargs) return false;
        if (p < int(hints.size()) && (hints[size_t(p)].kind == HintKind::ListF64 || hints[size_t(p)].kind == HintKind::Buffer1DF64))
            return !sample_args || v16_rt_seq_len_f64(sample_args[p]) >= 0;
        return sample_args && v16_rt_seq_len_f64(sample_args[p]) >= 8;
    };
    auto line_at = [&](Py_ssize_t pc) -> uint32_t {
        const int rln = PyCode_Addr2Line(co, int(pc * 2));
        return uint32_t(rln > 0 ? rln : co->co_firstlineno);
    };

    struct Dec { uint8_t op; int arg; Py_ssize_t pc; };
    ArenaVec<Dec> ops(arena);
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        if (ins.base_op != RESUME && ins.base_op != NOP && ins.base_op != NOT_TAKEN) {
            if (!ops.push_back({ins.base_op, ins.arg, ins.pc})) return false;
        }
        return true;
    });
    if (arena.oom()) return {};
    auto is_ld_fast = [](const Dec& d, int slot) -> bool {
        return (d.op == LOAD_FAST || d.op == LOAD_FAST_BORROW) && d.arg == slot;
    };
    auto is_zero_const = [&](const Dec& d) -> bool {
        if (d.op == LOAD_CONST && d.arg < PyTuple_GET_SIZE(co->co_consts)) {
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, d.arg);
            // Require exact `+0.0` float accumulator: `0` (int) returns `int` on empty/int sequences!
            return PyFloat_CheckExact(c) && PyFloat_AS_DOUBLE(c) == 0.0 && !std::signbit(PyFloat_AS_DOUBLE(c));
        }
        return false;
    };
    auto const_f64 = [&](const Dec& d, double& out) -> bool {
        if (d.op == LOAD_SMALL_INT) { out = double(d.arg); return true; }
        if (d.op == LOAD_CONST && d.arg < PyTuple_GET_SIZE(co->co_consts)) {
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, d.arg);
            if (PyFloat_CheckExact(c)) { out = PyFloat_AS_DOUBLE(c); return true; }
            if (PyLong_CheckExact(c) && !PyBool_Check(c)) { out = PyLong_AsDouble(c); return !PyErr_Occurred(); }
        }
        return false;
    };
    auto is_global_named = [&](const Dec& d, const char* nm) -> bool {
        if (d.op != LOAD_GLOBAL || (d.arg >> 1) >= PyTuple_GET_SIZE(co->co_names)) return false;
        return PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(co->co_names, d.arg >> 1), nm) == 0;
    };

    // 1. Exact `s = 0.0; for x in xs: s += x; return s` (Python 3.15: 14 ops with END_FOR + POP_ITER)
    if (nargs == 1 && seq_ok(0) && ops.size() == 14 &&
        is_zero_const(ops[0]) && ops[1].op == STORE_FAST &&
        is_ld_fast(ops[2], 0) && ops[3].op == GET_ITER && ops[4].op == FOR_ITER && ops[5].op == STORE_FAST &&
        (ops[6].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[6].op == LOAD_FAST_LOAD_FAST) &&
        ((ops[6].arg >> 4) & 0xF) == ops[1].arg && (ops[6].arg & 0xF) == ops[5].arg &&
        ops[7].op == BINARY_OP && (ops[7].arg == 0 || ops[7].arg == 13) &&
        ops[8].op == STORE_FAST && ops[8].arg == ops[1].arg &&
        (ops[9].op == JUMP_BACKWARD || ops[9].op == JUMP_BACKWARD_NO_INTERRUPT) &&
        ops[10].op == END_FOR && ops[11].op == POP_ITER &&
        is_ld_fast(ops[12], ops[1].arg) && ops[13].op == RETURN_VALUE) {
        return {TiledKind::Sum1D, 0, -1, -1, 1.0, 0.0, line_at(ops[4].pc)};
    }

    // 2. Exact `s = 0.0; for i in range(n | len(a)): s += a[i] * b[i]; return s`
    if (ops.size() >= 18 && ops.size() <= 24 && is_zero_const(ops[0]) && ops[1].op == STORE_FAST) {
        const int acc_slot = ops[1].arg;
        // Find FOR_ITER
        size_t fi = 0;
        for (size_t k = 2; k < ops.size(); ++k) if (ops[k].op == FOR_ITER) { fi = k; break; }
        // Exact header check: either `range(lp); GET_ITER` (4 ops: 2..5, fi=6) or `range(len(sa)); GET_ITER` (6 ops: 2..7, fi=8)
        int hdr_lp = -1, hdr_len_seq = -1;
        bool hdr_ok = false;
        if (fi == 6 && is_global_named(ops[2], "range") && (ops[3].op == LOAD_FAST || ops[3].op == LOAD_FAST_BORROW) &&
            ops[4].op == CALL && ops[4].arg == 1 && ops[5].op == GET_ITER) {
            hdr_lp = ops[3].arg; hdr_ok = true;
        } else if (fi == 8 && is_global_named(ops[2], "range") && is_global_named(ops[3], "len") &&
                   (ops[4].op == LOAD_FAST || ops[4].op == LOAD_FAST_BORROW) &&
                   ops[5].op == CALL && ops[5].arg == 1 && ops[6].op == CALL && ops[6].arg == 1 && ops[7].op == GET_ITER) {
            hdr_len_seq = ops[4].arg; hdr_ok = true;
        }
        if (hdr_ok && fi + 15 == ops.size() && ops[fi + 1].op == STORE_FAST) {
            const int iv = ops[fi + 1].arg;
            if ((ops[fi + 2].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[fi + 2].op == LOAD_FAST_LOAD_FAST) &&
                ((ops[fi + 2].arg >> 4) & 0xF) == acc_slot &&
                is_ld_fast(ops[fi + 3], iv) && ops[fi + 4].op == BINARY_OP && ops[fi + 4].arg == 26 &&
                (ops[fi + 5].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || ops[fi + 5].op == LOAD_FAST_LOAD_FAST) &&
                (ops[fi + 5].arg & 0xF) == iv && ops[fi + 6].op == BINARY_OP && ops[fi + 6].arg == 26 &&
                ops[fi + 7].op == BINARY_OP && ops[fi + 7].arg == 5 &&
                ops[fi + 8].op == BINARY_OP && (ops[fi + 8].arg == 0 || ops[fi + 8].arg == 13) &&
                ops[fi + 9].op == STORE_FAST && ops[fi + 9].arg == acc_slot &&
                (ops[fi + 10].op == JUMP_BACKWARD || ops[fi + 10].op == JUMP_BACKWARD_NO_INTERRUPT) &&
                ops[fi + 11].op == END_FOR && ops[fi + 12].op == POP_ITER &&
                is_ld_fast(ops[fi + 13], acc_slot) && ops[fi + 14].op == RETURN_VALUE) {
                int sa = ops[fi + 2].arg & 0xF, sb = (ops[fi + 5].arg >> 4) & 0xF;
                if (nargs == 2 && hdr_len_seq == sa && seq_ok(sa) && seq_ok(sb))
                    return {TiledKind::Dot1D, sa, sb, -1, 1.0, 0.0, line_at(ops[fi].pc)};
                if (nargs == 3 && hdr_lp >= 0 && hdr_lp != sa && hdr_lp != sb && seq_ok(sa) && seq_ok(sb) &&
                    (!sample_args || (PyLong_CheckExact(sample_args[hdr_lp]) && !PyBool_Check(sample_args[hdr_lp]))))
                    return {TiledKind::Dot1D, sa, sb, hdr_lp, 1.0, 0.0, line_at(ops[fi].pc)};
            }
        }
    }

    // 3. Exact PEP 709 Inline Comprehension `return [x * scale + bias for x in xs]`
    if (nargs == 1 && seq_ok(0) && ops.size() >= 15 && ops.size() <= 22 &&
        is_ld_fast(ops[0], 0) && ops[1].op == LOAD_FAST_AND_CLEAR &&
        ops[3].op == BUILD_LIST && ops[3].arg == 0 && ops[5].op == GET_ITER &&
        ops[6].op == FOR_ITER && ops[7].op == STORE_FAST_LOAD_FAST &&
        ops.back().op == RETURN_VALUE) {
        // Tail after LIST_APPEND must be `[JUMP_BACKWARD, END_FOR, POP_ITER, SWAP, STORE_FAST, RETURN_VALUE]` (6 ops)
        const size_t n = ops.size();
        const bool tail_ok = (n >= 15 && (ops[n - 6].op == JUMP_BACKWARD || ops[n - 6].op == JUMP_BACKWARD_NO_INTERRUPT) &&
                              ops[n - 5].op == END_FOR && ops[n - 4].op == POP_ITER && ops[n - 1].op == RETURN_VALUE);
        size_t j = 8;
        double sc = 1.0, bi = 0.0, c1 = 0.0, c2 = 0.0;
        if (tail_ok && j + 3 == n - 6 && const_f64(ops[j], c1) && ops[j + 1].op == BINARY_OP && ops[j + 2].op == LIST_APPEND) {
            if (ops[j + 1].arg == 5) { sc = c1; return {TiledKind::MapScaleBias, 0, -1, -1, sc, 0.0, line_at(ops[6].pc), 1u}; }
            if (ops[j + 1].arg == 0) { bi = c1; return {TiledKind::MapScaleBias, 0, -1, -1, 1.0, bi, line_at(ops[6].pc), 2u}; }
            if (ops[j + 1].arg == 10) { bi = -c1; return {TiledKind::MapScaleBias, 0, -1, -1, 1.0, bi, line_at(ops[6].pc), 2u}; }
        }
        if (tail_ok && j + 5 == n - 6 && const_f64(ops[j], c1) && ops[j + 1].op == BINARY_OP && ops[j + 1].arg == 5 &&
            const_f64(ops[j + 2], c2) && ops[j + 3].op == BINARY_OP && (ops[j + 3].arg == 0 || ops[j + 3].arg == 10) &&
            ops[j + 4].op == LIST_APPEND) {
            sc = c1; bi = (ops[j + 3].arg == 10) ? -c2 : c2;
            return {TiledKind::MapScaleBias, 0, -1, -1, sc, bi, line_at(ops[6].pc), 3u};
        }
        (void)fn;
    }
    return {};
}

inline bool try_compile_tiled_loop(CompileArena& arena, PyFunctionObject* fn, PyCodeObject* co, const ParamHints& hints,
                                   PyObject* const* sample_args, Py_ssize_t nargs, TargetArch arch,
                                   bool materialize_exec, bool inspect_mode, CompiledPyUnit& unit,
                                   bool allow_fma = false, bool allow_fp_reassoc = false) {
    const TiledPattern pat = detect_tiled_pattern(arena, fn, co, hints, sample_args, nargs);
    if (pat.kind == TiledKind::None) return false;
    if (pat.kind == TiledKind::Dot1D && fn && fn->func_globals) {
        auto watch_builtin_unshadowed = [&](const char* bname) -> bool {
            PyObject* key = PyUnicode_InternFromString(bname);
            if (!key) { PyErr_Clear(); return false; }
            PyObject* g_val = nullptr;
            bool ok = WatcherGraph::instance().watched_dict_lookup(fn->func_globals, key, g_val);
            if (!ok || g_val != nullptr) {
                Py_XDECREF(g_val);
                Py_DECREF(key);
                return false;
            }
            unit.watched_dict_keys.push_back({fn->func_globals, key, nullptr});
            if (fn->func_builtins && PyDict_CheckExact(fn->func_builtins)) {
                PyObject* b_val = nullptr;
                ok = WatcherGraph::instance().watched_dict_lookup(fn->func_builtins, key, b_val);
                if (!ok || !b_val) {
                    Py_XDECREF(b_val);
                    Py_DECREF(key);
                    return false;
                }
                unit.watched_dict_keys.push_back({fn->func_builtins, key, b_val});
                Py_DECREF(b_val);
            }
            unit.owned_py_refs.push_back(key);
            return true;
        };
        if (!watch_builtin_unshadowed("range")) return false;
        if (pat.len_param < 0 && !watch_builtin_unshadowed("len")) return false;
    }

    MachProgram mp(arena);
    mp.num_params = 4; // (args, nargs, unit_ctx, out_bailout)
    const FrameSlot ok_slot = mp.alloc_slot(8);
    uint16_t v_args = mp.new_vreg(false), v_nargs = mp.new_vreg(false), v_ctx = mp.new_vreg(false), v_bail = mp.new_vreg(false);
    (void)v_nargs; (void)v_ctx;
    const uint32_t ln = pat.py_line;
    uint16_t bail_type = mp.new_label(), bail_exc = mp.new_label();

    uint16_t v_sa = mp.ld_i64(v_args, pat.seq_a * 8, ln);
    uint16_t v_na = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_seq_len_f64), "v16_rt_seq_len_f64", {v_sa}, ln);
    mp.br_cmp_imm(CondCode::Lt, v_na, 0, bail_type, ln);

    uint16_t v_n = v_na, v_sb = kInvalidVReg;
    if (pat.kind == TiledKind::Dot1D) {
        v_sb = mp.ld_i64(v_args, pat.seq_b * 8, ln);
        uint16_t v_nb = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_seq_len_f64), "v16_rt_seq_len_f64", {v_sb}, ln);
        mp.br_cmp_imm(CondCode::Lt, v_nb, 0, bail_type, ln);
        if (pat.len_param >= 0) {
            uint16_t v_lp = mp.ld_i64(v_args, pat.len_param * 8, ln);
            uint16_t v_n_raw = emit_unbox_i64(mp, v_lp, ok_slot, bail_type, ln);
            v_n = mp.new_vreg(false);
            mp.emit({.op = MachOp::MovReg, .dst = v_n, .lhs = v_n_raw, .py_line = ln});
            uint16_t clamp0 = mp.new_label();
            mp.br_cmp_imm(CondCode::Ge, v_n, 0, clamp0, ln);
            mp.emit({.op = MachOp::MovImm64, .dst = v_n, .imm64 = 0, .py_line = ln});
            mp.mark(clamp0, ln);
            mp.br_cmp(CondCode::Gt, v_n, v_na, bail_type, ln);
            mp.br_cmp(CondCode::Gt, v_n, v_nb, bail_type, ln);
        } else {
            mp.br_cmp(CondCode::Ne, v_na, v_nb, bail_type, ln);
        }
    }

    // Enter zero-scan `dct8::lexical_arena` and allocate fixed 8 KiB (1024-double) L1 tiles!
    uint16_t v_mark = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_enter), "v16_rt_arena_enter", {}, ln);
    uint16_t v_tile_bytes = mp.imm_i64(int64_t(kL1TileElems * sizeof(double)), ln);
    uint16_t v_ta = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_alloc), "v16_rt_arena_alloc", {v_tile_bytes}, ln);
    uint16_t v_tb = (pat.kind == TiledKind::Dot1D || pat.kind == TiledKind::MapScaleBias)
                        ? emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_alloc), "v16_rt_arena_alloc", {v_tile_bytes}, ln)
                        : kInvalidVReg;

    uint16_t bail_clean = mp.new_label(), loop_hdr = mp.new_label(), loop_end = mp.new_label();
    uint16_t v_out_list = kInvalidVReg;
    if (pat.kind == TiledKind::MapScaleBias) {
        v_out_list = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_alloc_list_uninit), "v16_rt_alloc_list_uninit", {v_n}, ln);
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

    uint16_t pa = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_fetch_tile_f64),
                              "v16_rt_fetch_tile_f64", {v_sa, v_off, v_cnt, v_ta}, ln);
    mp.emit({.op = MachOp::BranchZero, .lhs = pa, .target_label = bail_clean, .py_line = ln});

    const auto& tk = host_simd_witness().select_reduction_kernels(kL1TileElems);
    if (pat.kind == TiledKind::Sum1D) {
        if (allow_fp_reassoc) {
            uint16_t part = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(tk.sum_f64), "hwy_tile::sum_f64", {pa, v_cnt}, ln);
            uint16_t nxt = mp.bin_f64(MachOp::AddF64, v_acc, part, ln);
            mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
        } else {
            uint16_t nxt = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_sum_ieee_f64),
                                       "v16_rt_sum_ieee_f64", {v_acc, pa, v_cnt}, ln);
            mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
        }
    } else if (pat.kind == TiledKind::Dot1D) {
        uint16_t pb = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_fetch_tile_f64),
                                  "v16_rt_fetch_tile_f64", {v_sb, v_off, v_cnt, v_tb}, ln);
        mp.emit({.op = MachOp::BranchZero, .lhs = pb, .target_label = bail_clean, .py_line = ln});
        if (allow_fp_reassoc && allow_fma) {
            uint16_t part = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(tk.dot_f64), "hwy_tile::dot_f64", {pa, pb, v_cnt}, ln);
            uint16_t nxt = mp.bin_f64(MachOp::AddF64, v_acc, part, ln);
            mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
        } else {
            uint16_t nxt = emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(&v16_rt_dot_ieee_f64),
                                       "v16_rt_dot_ieee_f64", {v_acc, pa, pb, v_cnt}, ln);
            mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
        }
    } else if (pat.kind == TiledKind::MapScaleBias) {
        if (allow_fma && pat.sb_flags == 3u) {
            emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(tk.scale_bias_f64),
                        "hwy_tile::scale_bias_f64", {v_tb, pa, v_scale, v_bias, v_cnt}, ln);
        } else {
            emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_scale_bias_ieee_f64),
                        "v16_rt_scale_bias_ieee_f64",
                        {v_tb, pa, v_scale, v_bias, v_cnt, mp.imm_i64(pat.sb_flags, ln)}, ln);
        }
        uint16_t ok = emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_scatter_tile_f64),
                                  "v16_rt_scatter_tile_f64", {v_out_list, v_off, v_tb, v_cnt}, ln);
        mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = bail_exc, .py_line = ln});
    }
    uint16_t noff = mp.bin_i64(MachOp::AddI64, v_off, v_cnt, ln);
    mp.emit({.op = MachOp::MovReg, .dst = v_off, .lhs = noff, .py_line = ln});
    mp.jmp(loop_hdr, ln);

    mp.mark(loop_end, ln);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_leave), "v16_rt_arena_leave", {v_mark}, ln);
    uint16_t ret_obj = (v_out_list != kInvalidVReg)
                           ? v_out_list
                           : emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {v_acc}, ln);
    mp.emit({.op = MachOp::RetI64, .lhs = ret_obj, .py_line = ln});

    mp.mark(bail_clean, ln);
    if (v_out_list != kInvalidVReg)
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_decref), "v16_rt_decref", {v_out_list}, ln, true);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_leave), "v16_rt_arena_leave", {v_mark}, ln, true);
    mp.jmp(bail_type, ln);

    mp.mark(bail_exc, ln);
    if (v_out_list != kInvalidVReg)
        emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_decref), "v16_rt_decref", {v_out_list}, ln, true);
    emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_arena_leave), "v16_rt_arena_leave", {v_mark}, ln, true);
    mp.st_i64(v_bail, 0, mp.imm_i64(0, ln), ln);
    mp.emit({.op = MachOp::RetI64, .lhs = mp.imm_i64(0, ln), .py_line = ln});

    mp.mark(bail_type, ln);
    int64_t bc = (int64_t(ln) << 8) | int64_t(BailoutReason::TypeGuardMismatch);
    mp.st_i64(v_bail, 0, mp.imm_i64(bc, ln), ln);
    mp.emit({.op = MachOp::RetI64, .lhs = mp.imm_i64(0, ln), .py_line = ln});

    if (arena.oom()) return false;
    InspectArtifact inspect_art;
    InspectArtifact* inspect_ptr = inspect_mode ? &inspect_art : nullptr;
    CompiledArtifact art = compile_mach_program(mp, arch, inspect_ptr);
    if (!art.ok() || arena.oom()) return false;

    unit.target_arch = arch;
    unit.compile_ok = true;
    unit.native_code_bytes = art.code_size();
    const char* kname = (pat.kind == TiledKind::Sum1D)
                            ? (allow_fp_reassoc ? "hwy_tile::sum_f64[8KiB]" : "ieee_tile::sum_f64[8KiB]")
                      : (pat.kind == TiledKind::Dot1D)
                            ? ((allow_fp_reassoc && allow_fma) ? "hwy_tile::dot_f64[8KiB]" : "ieee_tile::dot_f64[8KiB]")
                            : (allow_fma ? "hwy_tile::scale_bias_f64[8KiB]" : "ieee_tile::scale_bias_f64[8KiB]");
    unit.intrinsics.push_back({ln, "l1_tiled_highway_loop", kname});
    if (inspect_mode && unit.inspect_data) {
        unit.copy_inspect_const_pool(mp);
        unit.inspect_data->reg_alloc = std::move(inspect_art.reg_alloc);
        unit.inspect_data->disasm = std::move(inspect_art.disasm);
        unit.inspect_data->ssa_insts.push_back({.op = SsaOp::CallTileLoopF64, .type = ValType::Float64, .dst = 0, .py_line = ln});
        unit.inspect_data->ssa_dump.push_back(std::string("#0 [L") + std::to_string(ln) + "] %0 = ssa.call_tile_loop_f64 " + kname);
    }
    if (materialize_exec && arch == host_arch()) {
        if (!materialize_unit_bundle(arena, unit, art, nullptr, inspect_ptr, nullptr)) {
            unit.reset_for_retry();
            return false;
        }
    }
    return true;
}

} // namespace v16::detail
