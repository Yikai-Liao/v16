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

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "analysis.hpp"
#include "cpython_core_island.hpp"
#include "external_span.hpp"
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
    uint16_t slow_lbl = mp.new_label(), done_lbl = mp.new_label();
    mp.br_cmp_imm(CondCode::Gt, ndig, 1, slow_lbl, line);
    mp.br_cmp_imm(CondCode::Eq, ndig, 0, done_lbl, line);
    uint16_t d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::LoadU32, .dst = d0, .lhs = py_v, .imm32 = abi::PYLONG_OB_DIGIT_OFF, .py_line = line});
    uint16_t sgn = mp.bin_i64(MachOp::AndI64, tag, mp.imm_i64(3, line), line);
    uint16_t neg_d0 = mp.new_vreg(false);
    mp.emit({.op = MachOp::NegI64, .dst = neg_d0, .lhs = d0, .py_line = line});
    uint16_t is_neg = mp.new_vreg(false);
    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = is_neg, .lhs = sgn, .rhs = mp.imm_i64(2, line), .py_line = line});
    mp.emit({.op = MachOp::SelectI64, .dst = res, .lhs = neg_d0, .rhs = d0, .fn_vreg = is_neg, .py_line = line});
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

inline void emit_bail_ret(MachProgram& mp, uint16_t v_bail, uint16_t code_v, uint32_t ln) {
    mp.st_i64(v_bail, 0, code_v, ln);
    mp.emit({.op = MachOp::RetI64, .lhs = mp.imm_i64(0, ln), .py_line = ln});
}

inline bool finalize_subpass_unit(
    CompileArena& arena, CompiledPyUnit& unit, TargetArch arch, bool materialize_exec,
    const MachProgram& inspect_mp, const CompiledArtifact& outer_art, const CompiledArtifact* inner_art,
    InspectArtifact* inspect_art, uint32_t ln, const char* intr_kind, const char* intr_kernel,
    SsaOp ssa_op, ValType ssa_vt, std::string_view ssa_text) {
    unit.target_arch = arch; unit.compile_ok = true;
    unit.native_code_bytes = (inner_art ? *inner_art : outer_art).code_size();
    unit.intrinsics.push_back({ln, intr_kind, intr_kernel});
    if (inspect_art && unit.inspect_data) {
        unit.copy_inspect_const_pool(inspect_mp);
        unit.inspect_data->reg_alloc = std::move(inspect_art->reg_alloc);
        unit.inspect_data->disasm = std::move(inspect_art->disasm);
        unit.inspect_data->ssa_insts.push_back({.op = ssa_op, .type = ssa_vt, .dst = 0, .py_line = ln});
        unit.inspect_data->ssa_dump.push_back(std::string("#0 [L") + std::to_string(ln) + "] %0 = " + std::string(ssa_text));
    }
    if (materialize_exec && arch == host_arch() &&
        !materialize_unit_bundle(arena, unit, outer_art, inner_art,
                                 inner_art ? nullptr : inspect_art, inner_art ? inspect_art : nullptr)) {
        unit.reset_for_retry(); return false;
    }
    return true;
}

inline int64_t acquire_tiled_f64_seq(PyObject* obj, int64_t mode, double** out_base) noexcept {
    *out_base = nullptr;
    if (!obj) return -1;
    if (mode == 0 && PyList_CheckExact(obj)) return static_cast<int64_t>(Py_SIZE(obj));
    const bool w = (mode == 1);
    const uint32_t req =
        SPAN_REQ_CONTIGUOUS_1D | SPAN_REQ_REJECT_NULLS | (w ? SPAN_REQ_WRITABLE : 0u);
    const ExternalSpanView* v = acquire_external_span(obj, req);
    if (!v || v->dtype != SpanDType::F64 || v->byte_stride != 8 || v->len < 0) return -1;
    if ((v->len > 0 && !v->data) || (w && !v->is_writable())) return -1;
    *out_base = static_cast<double*>(v->data);
    return v->len;
}

inline int64_t check_tiled_no_partial_alias(const double* dst, const double* src,
                                            int64_t n) noexcept {
    if (n <= 1 || !dst || !src || dst == src) return 1;
    const auto d0 = reinterpret_cast<uintptr_t>(dst), s0 = reinterpret_cast<uintptr_t>(src);
    const auto nb = static_cast<uintptr_t>(n) * sizeof(double);
    return (d0 + nb <= s0 || s0 + nb <= d0) ? 1 : 0;
}

inline void run_hwy_scale_bias_tile(double* dst, const double* src, double scale, double bias,
                                    int64_t cnt, double* scratch) noexcept {
    if (dst == src && cnt > 0) {
        std::memcpy(scratch, src, static_cast<size_t>(cnt) * sizeof(double));
        src = scratch;
    }
    host_simd_witness().select_reduction_kernels(kL1TileElems)
        .scale_bias_f64(dst, src, scale, bias, static_cast<size_t>(cnt));
}

inline PyObject* tiled_incref_or_none(PyObject* obj) noexcept {
    return Py_NewRef(obj ? obj : Py_None);
}

// Pass 1: L1-Tiled Google Highway Strip-Mined 1D Reductions & Map/Store Loops
enum class TiledKind : uint8_t { None = 0, Sum1D, Dot1D, MapScaleBias, StoreScaleBias };

struct TiledPattern {
    TiledKind kind = TiledKind::None;
    int seq_a = 0, seq_b = -1, len_param = -1, len_seq = -1, ret_param = -1;
    double scale = 1.0, bias = 0.0;
    uint32_t py_line = 0;
    uint8_t sb_flags = 0; // bit 0: apply scale, bit 1: apply bias
};

inline TiledPattern detect_tiled_pattern(
    CompileArena& arena, PyCodeObject* co, const ParamHints& hints,
    PyObject* const* sample_args, Py_ssize_t nargs) noexcept {
    auto probe_span_f64 = [&](PyObject* obj) -> bool {
        if (!obj || PyList_CheckExact(obj)) return false;
        SpanScopeGuard guard;
        double* base = nullptr;
        return acquire_tiled_f64_seq(obj, 2, &base) >= 0;
    };
    auto is_hinted = [&](int p, bool allow_list) -> bool {
        if (p < 0 || p >= int(hints.size())) return false;
        const auto& h = hints[size_t(p)];
        return (allow_list && h.kind == HintKind::ListF64) || h.kind == HintKind::Buffer1DF64 ||
               (h.cls && h.cls == core::array_type());
    };
    auto span_seq_ok = [&](int p) -> bool {
        return p >= 0 && p < nargs &&
               (sample_args ? probe_span_f64(sample_args[p]) : is_hinted(p, false));
    };
    auto seq_ok = [&](int p) -> bool {
        if (p < 0 || p >= nargs) return false;
        if (!sample_args) return is_hinted(p, true);
        PyObject* s = sample_args[p];
        return PyList_CheckExact(s)
                   ? (is_hinted(p, true) ? (Py_SIZE(s) >= 0) : (v16_rt_seq_len_f64(s) >= 8))
                   : probe_span_f64(s);
    };

    struct Dec { uint8_t op; int arg; uint32_t ln; };
    ArenaVec<Dec> ops(arena);
    rt::for_each_bytecode<true>(co, [&](const rt::DecodedBc& ins) {
        if (ins.base_op == RESUME || ins.base_op == NOP || ins.base_op == NOT_TAKEN) return true;
        return ops.push_back({ins.base_op, ins.arg, ins.py_line});
    });
    if (arena.oom()) return {};
    auto is_ld_fast = [](const Dec& d, int slot) -> bool {
        return (d.op == LOAD_FAST || d.op == LOAD_FAST_BORROW) && d.arg == slot;
    };
    auto is_zero_const = [&](const Dec& d) -> bool {
        if (d.op != LOAD_CONST || d.arg >= PyTuple_GET_SIZE(co->co_consts)) return false;
        PyObject* c = PyTuple_GET_ITEM(co->co_consts, d.arg);
        return PyFloat_CheckExact(c) && PyFloat_AS_DOUBLE(c) == 0.0 && !std::signbit(PyFloat_AS_DOUBLE(c));
    };
    auto const_f64 = [&](const Dec& d, double& out) -> bool {
        int64_t di = 0;
        return decode_bc_scalar_const(co, d.op, d.arg, true, di, out);
    };
    auto is_global_named = [&](const Dec& d, const char* nm) -> bool {
        if (d.op != LOAD_GLOBAL || (d.arg >> 1) >= PyTuple_GET_SIZE(co->co_names)) return false;
        return PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(co->co_names, d.arg >> 1), nm) == 0;
    };
    auto is_reduce_tail = [&](size_t idx, int acc) -> bool {
        return (ops[idx].op == JUMP_BACKWARD || ops[idx].op == JUMP_BACKWARD_NO_INTERRUPT) &&
               ops[idx + 1].op == END_FOR && ops[idx + 2].op == POP_ITER &&
               is_ld_fast(ops[idx + 3], acc) && ops[idx + 4].op == RETURN_VALUE;
    };

    auto is_pair_fast = [](const Dec& d) -> bool {
        return d.op == LOAD_FAST_BORROW_LOAD_FAST_BORROW || d.op == LOAD_FAST_LOAD_FAST;
    };
    auto match_range_hdr = [&](size_t s, size_t& fi, int& lp, int& lseq) -> bool {
        lp = lseq = -1;
        if (s + 4 < ops.size() && is_global_named(ops[s], "range") &&
            (ops[s + 1].op == LOAD_FAST || ops[s + 1].op == LOAD_FAST_BORROW) &&
            ops[s + 2].op == CALL && ops[s + 2].arg == 1 &&
            ops[s + 3].op == GET_ITER && ops[s + 4].op == FOR_ITER) {
            fi = s + 4; lp = ops[s + 1].arg; return true;
        }
        if (s + 6 < ops.size() && is_global_named(ops[s], "range") &&
            is_global_named(ops[s + 1], "len") &&
            (ops[s + 2].op == LOAD_FAST || ops[s + 2].op == LOAD_FAST_BORROW) &&
            ops[s + 3].op == CALL && ops[s + 3].arg == 1 &&
            ops[s + 4].op == CALL && ops[s + 4].arg == 1 &&
            ops[s + 5].op == GET_ITER && ops[s + 6].op == FOR_ITER) {
            fi = s + 6; lseq = ops[s + 2].arg; return true;
        }
        return false;
    };

    // 1. Exact `s = 0.0; for x in xs: s += x; return s`
    if (nargs == 1 && seq_ok(0) && ops.size() == 14 &&
        is_zero_const(ops[0]) && ops[1].op == STORE_FAST &&
        is_ld_fast(ops[2], 0) && ops[3].op == GET_ITER && ops[4].op == FOR_ITER &&
        ops[5].op == STORE_FAST && is_pair_fast(ops[6]) &&
        ((ops[6].arg >> 4) & 0xF) == ops[1].arg && (ops[6].arg & 0xF) == ops[5].arg &&
        ops[7].op == BINARY_OP && (ops[7].arg == 0 || ops[7].arg == 13) &&
        ops[8].op == STORE_FAST && ops[8].arg == ops[1].arg && is_reduce_tail(9, ops[1].arg)) {
        return {.kind = TiledKind::Sum1D, .py_line = ops[4].ln};
    }

    // 2. Exact `s = 0.0; for i in range(n | len(a)): s += a[i] * b[i]; return s`
    size_t fi = 0;
    int hdr_lp = -1, hdr_lseq = -1;
    if (ops.size() >= 18 && ops.size() <= 24 && is_zero_const(ops[0]) &&
        ops[1].op == STORE_FAST && match_range_hdr(2, fi, hdr_lp, hdr_lseq) &&
        fi + 15 == ops.size() && ops[fi + 1].op == STORE_FAST) {
        const int acc_slot = ops[1].arg, iv = ops[fi + 1].arg;
        if (is_pair_fast(ops[fi + 2]) && ((ops[fi + 2].arg >> 4) & 0xF) == acc_slot &&
            is_ld_fast(ops[fi + 3], iv) && ops[fi + 4].op == BINARY_OP && ops[fi + 4].arg == 26 &&
            is_pair_fast(ops[fi + 5]) && (ops[fi + 5].arg & 0xF) == iv &&
            ops[fi + 6].op == BINARY_OP && ops[fi + 6].arg == 26 &&
            ops[fi + 7].op == BINARY_OP && ops[fi + 7].arg == 5 &&
            ops[fi + 8].op == BINARY_OP && (ops[fi + 8].arg == 0 || ops[fi + 8].arg == 13) &&
            ops[fi + 9].op == STORE_FAST && ops[fi + 9].arg == acc_slot &&
            is_reduce_tail(fi + 10, acc_slot)) {
            int sa = ops[fi + 2].arg & 0xF, sb = (ops[fi + 5].arg >> 4) & 0xF;
            if (nargs == 2 && (hdr_lseq == sa || hdr_lseq == sb) && seq_ok(sa) && seq_ok(sb)) {
                return {.kind = TiledKind::Dot1D, .seq_a = sa, .seq_b = sb, .len_seq = hdr_lseq,
                        .py_line = ops[fi].ln};
            }
            if (nargs == 3 && hdr_lp >= 0 && hdr_lp != sa && hdr_lp != sb &&
                seq_ok(sa) && seq_ok(sb) &&
                (!sample_args ||
                 (PyLong_CheckExact(sample_args[hdr_lp]) && !PyBool_Check(sample_args[hdr_lp])))) {
                return {.kind = TiledKind::Dot1D, .seq_a = sa, .seq_b = sb, .len_param = hdr_lp,
                        .py_line = ops[fi].ln};
            }
        }
    }

    auto match_sb_ops = [&](size_t k, size_t& nxt, double& sc, double& bi, uint8_t& flg) -> bool {
        double c1 = 0.0, c2 = 0.0;
        if (k + 3 < ops.size() && const_f64(ops[k], c1) &&
            ops[k + 1].op == BINARY_OP && ops[k + 1].arg == 5 &&
            const_f64(ops[k + 2], c2) && ops[k + 3].op == BINARY_OP &&
            (ops[k + 3].arg == 0 || ops[k + 3].arg == 10)) {
            sc = c1; bi = (ops[k + 3].arg == 10) ? -c2 : c2; flg = 3u; nxt = k + 4; return true;
        }
        if (k + 1 < ops.size() && const_f64(ops[k], c1) && ops[k + 1].op == BINARY_OP) {
            if (ops[k + 1].arg == 5) { sc = c1; bi = 0.0; flg = 1u; nxt = k + 2; return true; }
            if (ops[k + 1].arg == 0 || ops[k + 1].arg == 10) {
                sc = 1.0; bi = (ops[k + 1].arg == 10) ? -c1 : c1; flg = 2u; nxt = k + 2;
                return true;
            }
        }
        return false;
    };

    // 3. Exact PEP 709 Inline Comprehension `return [x * scale + bias for x in xs]`
    if (nargs == 1 && seq_ok(0) && ops.size() >= 15 && ops.size() <= 26 &&
        is_ld_fast(ops[0], 0) && ops[1].op == LOAD_FAST_AND_CLEAR && ops[1].arg >= nargs &&
        ops[3].op == BUILD_LIST && ops[3].arg == 0 && ops[5].op == GET_ITER &&
        ops[6].op == FOR_ITER && ops[7].op == STORE_FAST_LOAD_FAST) {
        size_t nxt = 0;
        double sc = 1.0, bi = 0.0;
        uint8_t flg = 0;
        if (match_sb_ops(8, nxt, sc, bi, flg) && nxt + 7 <= ops.size() &&
            ops[nxt].op == LIST_APPEND &&
            (ops[nxt + 1].op == JUMP_BACKWARD || ops[nxt + 1].op == JUMP_BACKWARD_NO_INTERRUPT) &&
            ops[nxt + 2].op == END_FOR && ops[nxt + 3].op == POP_ITER &&
            ops[nxt + 6].op == RETURN_VALUE &&
            (nxt + 7 == ops.size() ||
             (nxt + 12 == ops.size() && ops.back().op == RERAISE))) {
            return {.kind = TiledKind::MapScaleBias, .scale = sc, .bias = bi,
                    .py_line = ops[6].ln, .sb_flags = flg};
        }
    }

    // 4. Writable F64 buffer: `dst[i] = src[i] * scale + bias` or `dst[i] *= scale`
    if (ops.size() >= 16 && ops.size() <= 26 && match_range_hdr(0, fi, hdr_lp, hdr_lseq) &&
        fi + 1 < ops.size() && ops[fi + 1].op == STORE_FAST && ops[fi + 1].arg >= nargs) {
        const int iv = ops[fi + 1].arg;
        int src_s = -1, dst_s = -1, ret_p = -1;
        size_t tail = 0, nxt = 0;
        double sc = 1.0, bi = 0.0, c1 = 0.0;
        uint8_t flg = 0;
        bool body_ok = false;
        if (fi + 3 < ops.size() && is_pair_fast(ops[fi + 2]) && (ops[fi + 2].arg & 0xF) == iv &&
            ops[fi + 3].op == BINARY_OP && ops[fi + 3].arg == 26 &&
            match_sb_ops(fi + 4, nxt, sc, bi, flg) && nxt + 1 < ops.size() &&
            is_pair_fast(ops[nxt]) && (ops[nxt].arg & 0xF) == iv &&
            ops[nxt + 1].op == STORE_SUBSCR) {
            src_s = (ops[fi + 2].arg >> 4) & 0xF; dst_s = (ops[nxt].arg >> 4) & 0xF;
            tail = nxt + 2; body_ok = true;
        } else if (fi + 10 < ops.size() && is_pair_fast(ops[fi + 2]) &&
                   (ops[fi + 2].arg & 0xF) == iv &&
                   ops[fi + 3].op == COPY && ops[fi + 3].arg == 2 &&
                   ops[fi + 4].op == COPY && ops[fi + 4].arg == 2 &&
                   ops[fi + 5].op == BINARY_OP && ops[fi + 5].arg == 26 &&
                   const_f64(ops[fi + 6], c1) && ops[fi + 7].op == BINARY_OP &&
                   (ops[fi + 7].arg == 18 || ops[fi + 7].arg == 13 || ops[fi + 7].arg == 23) &&
                   ops[fi + 8].op == SWAP && ops[fi + 8].arg == 3 &&
                   ops[fi + 9].op == SWAP && ops[fi + 9].arg == 2 &&
                   ops[fi + 10].op == STORE_SUBSCR) {
            src_s = dst_s = (ops[fi + 2].arg >> 4) & 0xF;
            if (ops[fi + 7].arg == 18) { sc = c1; flg = 1u; }
            else { bi = (ops[fi + 7].arg == 23) ? -c1 : c1; flg = 2u; }
            tail = fi + 11; body_ok = true;
        }
        const Dec* rld = (body_ok && tail + 5 == ops.size() &&
                          (ops[tail].op == JUMP_BACKWARD ||
                           ops[tail].op == JUMP_BACKWARD_NO_INTERRUPT) &&
                          ops[tail + 1].op == END_FOR && ops[tail + 2].op == POP_ITER &&
                          ops[tail + 4].op == RETURN_VALUE)
                             ? &ops[tail + 3]
                             : nullptr;
        const bool ret_none = rld &&
            ((rld->op == LOAD_COMMON_CONSTANT && rt::get_common_const(rld->arg) == Py_None) ||
             (rld->op == LOAD_CONST && rld->arg < PyTuple_GET_SIZE(co->co_consts) &&
              PyTuple_GET_ITEM(co->co_consts, rld->arg) == Py_None));
        const bool ret_fast = rld && !ret_none &&
            (rld->op == LOAD_FAST || rld->op == LOAD_FAST_BORROW) && rld->arg < nargs;
        if (ret_fast) ret_p = rld->arg;
        const int exp_n = (src_s == dst_s ? 1 : 2) + (hdr_lp >= 0 ? 1 : 0);
        const bool lp_ok = hdr_lp >= 0
            ? (hdr_lp != src_s && hdr_lp != dst_s &&
               (!sample_args || (PyLong_CheckExact(sample_args[hdr_lp]) &&
                                 !PyBool_Check(sample_args[hdr_lp]))))
            : (hdr_lseq == dst_s || hdr_lseq == src_s);
        if ((ret_none || ret_fast) && nargs == exp_n && lp_ok &&
            span_seq_ok(src_s) && span_seq_ok(dst_s)) {
            return {.kind = TiledKind::StoreScaleBias, .seq_a = src_s, .seq_b = dst_s,
                    .len_param = hdr_lp, .len_seq = hdr_lseq, .ret_param = ret_p,
                    .scale = sc, .bias = bi, .py_line = ops[fi].ln, .sb_flags = flg};
        }
    }
    return {};
}

inline bool try_compile_tiled_loop(CompileArena& arena, PyFunctionObject* fn, PyCodeObject* co, const ParamHints& hints,
                                   PyObject* const* sample_args, Py_ssize_t nargs, TargetArch arch,
                                   bool materialize_exec, bool inspect_mode, CompiledPyUnit& unit,
                                   bool allow_fma = false, bool allow_fp_reassoc = false) {
    const TiledPattern pat = detect_tiled_pattern(arena, co, hints, sample_args, nargs);
    if (pat.kind == TiledKind::None) return false;
    const bool is_store = (pat.kind == TiledKind::StoreScaleBias);
    if ((pat.kind == TiledKind::Dot1D || is_store) && fn && fn->func_globals) {
        auto watch_builtin_unshadowed = [&](const char* bname) -> bool {
            PyObject* key = PyUnicode_InternFromString(bname);
            if (!key) { PyErr_Clear(); return false; }
            const bool ok = watch_dict_expect(fn->func_globals, key, nullptr, unit) &&
                            (!fn->func_builtins || !PyDict_CheckExact(fn->func_builtins) ||
                             watch_dict_expect(fn->func_builtins, key, nullptr, unit, true));
            if (!ok) { Py_DECREF(key); return false; }
            unit.owned_py_refs.push_back(key);
            return true;
        };
        if (!watch_builtin_unshadowed("range")) return false;
        if (pat.len_param < 0 && !watch_builtin_unshadowed("len")) return false;
    }

    MachProgram mp(arena);
    mp.num_params = 4; // (args, nargs, unit_ctx, out_bailout)
    const FrameSlot ok_slot = mp.alloc_slot(8), base_slot = mp.alloc_slot(16);
    uint16_t v_args = mp.new_vreg(false), v_nargs = mp.new_vreg(false);
    uint16_t v_ctx = mp.new_vreg(false), v_bail = mp.new_vreg(false);
    (void)v_nargs; (void)v_ctx;
    const uint32_t ln = pat.py_line;
    uint16_t bail_type = mp.new_label(), bail_exc = mp.new_label();
    auto call_i64 = [&](auto* fn_p, const char* sym, std::initializer_list<uint16_t> a,
                        bool cold = false) {
        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(fn_p), sym, a, ln,
                           cold);
    };
    auto call_f64 = [&](auto* fn_p, const char* sym, std::initializer_list<uint16_t> a) {
        return emit_c_call(mp, MachOp::CallConstPtrF64, reinterpret_cast<void*>(fn_p), sym, a, ln);
    };

    uint16_t v_span_mark = call_i64(&v16::span_nursery_depth, "v16::span_nursery_depth", {});
    const bool same_store_seq = is_store && (pat.seq_a == pat.seq_b);
    uint16_t v_sa = mp.ld_i64(v_args, pat.seq_a * 8, ln);
    uint16_t v_base_a_addr = mp.slot_addr(base_slot, 0, ln);
    uint16_t v_mode_a = mp.imm_i64(same_store_seq ? 1 : (is_store ? 2 : 0), ln);
    uint16_t v_na = call_i64(&acquire_tiled_f64_seq, "acquire_tiled_f64_seq",
                             {v_sa, v_mode_a, v_base_a_addr});
    mp.br_cmp_imm(CondCode::Lt, v_na, 0, bail_type, ln);
    uint16_t v_base_a = mp.ld_i64(v_base_a_addr, 0, ln);

    uint16_t v_n = v_na, v_sb = kInvalidVReg, v_base_b = kInvalidVReg;
    if (pat.kind == TiledKind::Dot1D || is_store) {
        uint16_t v_nb = v_na;
        if (same_store_seq) {
            v_sb = v_sa; v_base_b = v_base_a;
        } else {
            v_sb = mp.ld_i64(v_args, pat.seq_b * 8, ln);
            uint16_t v_base_b_addr = mp.slot_addr(base_slot, 1, ln);
            v_nb = call_i64(&acquire_tiled_f64_seq, "acquire_tiled_f64_seq",
                            {v_sb, mp.imm_i64(is_store ? 1 : 0, ln), v_base_b_addr});
            mp.br_cmp_imm(CondCode::Lt, v_nb, 0, bail_type, ln);
            v_base_b = mp.ld_i64(v_base_b_addr, 0, ln);
        }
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
        } else if (!same_store_seq) {
            v_n = (pat.len_seq == pat.seq_b) ? v_nb : v_na;
            mp.br_cmp(CondCode::Gt, v_n, (pat.len_seq == pat.seq_b) ? v_na : v_nb, bail_type, ln);
        }
        if (is_store && !same_store_seq) {
            uint16_t ok_a = call_i64(&check_tiled_no_partial_alias, "check_tiled_no_partial_alias",
                                     {v_base_b, v_base_a, v_n});
            mp.emit({.op = MachOp::BranchZero, .lhs = ok_a, .target_label = bail_type,
                     .py_line = ln});
        }
    }

    // Enter zero-scan `dct8::lexical_arena` and allocate fixed 8 KiB (1024-double) L1 tiles!
    uint16_t v_mark = call_i64(&v16_rt_arena_enter, "v16_rt_arena_enter", {});
    uint16_t v_tile_bytes = mp.imm_i64(int64_t(kL1TileElems * sizeof(double)), ln);
    uint16_t v_ta = call_i64(&v16_rt_arena_alloc, "v16_rt_arena_alloc", {v_tile_bytes});
    uint16_t v_tb = (pat.kind == TiledKind::Dot1D || pat.kind == TiledKind::MapScaleBias)
                        ? call_i64(&v16_rt_arena_alloc, "v16_rt_arena_alloc", {v_tile_bytes})
                        : kInvalidVReg;

    uint16_t bail_clean = mp.new_label(), loop_hdr = mp.new_label(), loop_end = mp.new_label();
    uint16_t v_out_list = kInvalidVReg;
    if (pat.kind == TiledKind::MapScaleBias) {
        v_out_list = call_i64(&v16_rt_alloc_list_uninit, "v16_rt_alloc_list_uninit", {v_n});
        mp.emit({.op = MachOp::BranchZero, .lhs = v_out_list, .target_label = bail_exc,
                 .py_line = ln});
    }

    const bool has_sb = (pat.kind == TiledKind::MapScaleBias || is_store);
    uint16_t v_off = mp.new_vreg(false), v_acc = mp.new_vreg(true);
    mp.emit({.op = MachOp::MovImm64, .dst = v_off, .imm64 = 0, .py_line = ln});
    mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = mp.imm_f64(0.0, ln), .py_line = ln});
    uint16_t v_tile_cap = mp.imm_i64(int64_t(kL1TileElems), ln), v_sh3 = mp.imm_i64(3, ln);
    uint16_t v_scale = has_sb ? mp.imm_f64(pat.scale, ln) : kInvalidVReg;
    uint16_t v_bias = has_sb ? mp.imm_f64(pat.bias, ln) : kInvalidVReg;

    mp.mark(loop_hdr, ln);
    mp.br_cmp(CondCode::Ge, v_off, v_n, loop_end, ln);
    uint16_t v_rem = mp.bin_i64(MachOp::SubI64, v_n, v_off, ln);
    uint16_t v_lt = mp.new_vreg(false), v_cnt = mp.new_vreg(false);
    mp.emit({.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = v_lt, .lhs = v_rem,
             .rhs = v_tile_cap, .py_line = ln});
    mp.emit({.op = MachOp::SelectI64, .dst = v_cnt, .lhs = v_rem, .rhs = v_tile_cap,
             .fn_vreg = v_lt, .py_line = ln});
    uint16_t v_byte_off = mp.bin_i64(MachOp::ShlI64, v_off, v_sh3, ln);

    auto emit_tile_ptr = [&](uint16_t v_seq, uint16_t v_base, uint16_t v_tile) -> uint16_t {
        uint16_t ptr = mp.new_vreg(false), fl = mp.new_label(), rl = mp.new_label();
        mp.emit({.op = MachOp::BranchZero, .lhs = v_base, .target_label = fl, .py_line = ln});
        mp.emit({.op = MachOp::MovReg, .dst = ptr,
                 .lhs = mp.bin_i64(MachOp::AddI64, v_base, v_byte_off, ln), .py_line = ln});
        mp.jmp(rl, ln);
        mp.mark(fl, ln);
        uint16_t fp = call_i64(&v16_rt_fetch_tile_f64, "v16_rt_fetch_tile_f64",
                               {v_seq, v_off, v_cnt, v_tile});
        mp.emit({.op = MachOp::BranchZero, .lhs = fp, .target_label = bail_clean, .py_line = ln});
        mp.emit({.op = MachOp::MovReg, .dst = ptr, .lhs = fp, .py_line = ln});
        mp.mark(rl, ln);
        return ptr;
    };

    uint16_t pa = is_store ? mp.bin_i64(MachOp::AddI64, v_base_a, v_byte_off, ln)
                           : emit_tile_ptr(v_sa, v_base_a, v_ta);
    const auto& tk = host_simd_witness().select_reduction_kernels(kL1TileElems);
    if (pat.kind == TiledKind::Sum1D) {
        uint16_t nxt = allow_fp_reassoc
            ? mp.bin_f64(MachOp::AddF64, v_acc,
                         call_f64(tk.sum_f64, "hwy_tile::sum_f64", {pa, v_cnt}), ln)
            : call_f64(&v16_rt_sum_ieee_f64, "v16_rt_sum_ieee_f64", {v_acc, pa, v_cnt});
        mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
    } else if (pat.kind == TiledKind::Dot1D) {
        uint16_t pb = emit_tile_ptr(v_sb, v_base_b, v_tb);
        uint16_t nxt = (allow_fp_reassoc && allow_fma)
            ? mp.bin_f64(MachOp::AddF64, v_acc,
                         call_f64(tk.dot_f64, "hwy_tile::dot_f64", {pa, pb, v_cnt}), ln)
            : call_f64(&v16_rt_dot_ieee_f64, "v16_rt_dot_ieee_f64", {v_acc, pa, pb, v_cnt});
        mp.emit({.op = MachOp::MovF64, .dst = v_acc, .lhs = nxt, .py_line = ln});
    } else if (has_sb) {
        uint16_t pdst = is_store ? mp.bin_i64(MachOp::AddI64, v_base_b, v_byte_off, ln) : v_tb;
        if (allow_fma && pat.sb_flags == 3u) {
            call_i64(&run_hwy_scale_bias_tile, "run_hwy_scale_bias_tile",
                     {pdst, pa, v_scale, v_bias, v_cnt, v_ta});
        } else {
            call_i64(&v16_rt_scale_bias_ieee_f64, "v16_rt_scale_bias_ieee_f64",
                     {pdst, pa, v_scale, v_bias, v_cnt, mp.imm_i64(pat.sb_flags, ln)});
        }
        if (!is_store) {
            uint16_t ok = call_i64(&v16_rt_scatter_tile_f64, "v16_rt_scatter_tile_f64",
                                   {v_out_list, v_off, v_tb, v_cnt});
            mp.emit({.op = MachOp::BranchZero, .lhs = ok, .target_label = bail_exc, .py_line = ln});
        }
    }
    mp.emit({.op = MachOp::MovReg, .dst = v_off,
             .lhs = mp.bin_i64(MachOp::AddI64, v_off, v_cnt, ln), .py_line = ln});
    mp.jmp(loop_hdr, ln);

    mp.mark(loop_end, ln);
    call_i64(&v16_rt_arena_leave, "v16_rt_arena_leave", {v_mark});
    call_i64(&v16::span_nursery_leave, "v16::span_nursery_leave", {v_span_mark});
    uint16_t ret_obj = (v_out_list != kInvalidVReg) ? v_out_list
        : is_store ? call_i64(&tiled_incref_or_none, "tiled_incref_or_none",
                              {(pat.ret_param >= 0) ? mp.ld_i64(v_args, pat.ret_param * 8, ln)
                                                    : mp.imm_i64(0, ln)})
        : emit_c_call(mp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble),
                      "PyFloat_FromDouble", {v_acc}, ln);
    mp.emit({.op = MachOp::RetI64, .lhs = ret_obj, .py_line = ln});

    auto emit_cleanup = [&]() {
        if (v_out_list != kInvalidVReg) {
            call_i64(&v16_rt_decref, "v16_rt_decref", {v_out_list}, true);
        }
        call_i64(&v16_rt_arena_leave, "v16_rt_arena_leave", {v_mark}, true);
        call_i64(&v16::span_nursery_leave, "v16::span_nursery_leave", {v_span_mark}, true);
    };
    mp.mark(bail_clean, ln); emit_cleanup(); mp.jmp(bail_type, ln);
    mp.mark(bail_exc, ln); emit_cleanup(); emit_bail_ret(mp, v_bail, mp.imm_i64(0, ln), ln);
    mp.mark(bail_type, ln);
    call_i64(&v16::span_nursery_leave, "v16::span_nursery_leave", {v_span_mark}, true);
    const int64_t tcode =
        (static_cast<int64_t>(ln) << 8) | static_cast<int64_t>(BailoutReason::TypeGuardMismatch);
    emit_bail_ret(mp, v_bail, mp.imm_i64(tcode, ln), ln);

    if (arena.oom()) return false;
    InspectArtifact inspect_art;
    InspectArtifact* inspect_ptr = inspect_mode ? &inspect_art : nullptr;
    CompiledArtifact art = compile_mach_program(mp, arch, inspect_ptr);
    if (!art.ok() || arena.oom()) return false;

    const char* kname = (pat.kind == TiledKind::Sum1D)
                            ? (allow_fp_reassoc ? "hwy_tile::sum_f64[8KiB]" : "ieee_tile::sum_f64[8KiB]")
                      : (pat.kind == TiledKind::Dot1D)
                            ? ((allow_fp_reassoc && allow_fma) ? "hwy_tile::dot_f64[8KiB]" : "ieee_tile::dot_f64[8KiB]")
                            : (allow_fma ? "hwy_tile::scale_bias_f64[8KiB]" : "ieee_tile::scale_bias_f64[8KiB]");
    return finalize_subpass_unit(arena, unit, arch, materialize_exec, mp, art, nullptr, inspect_ptr,
                                 ln, "l1_tiled_highway_loop", kname,
                                 SsaOp::CallTileLoopF64, ValType::Float64, std::string("ssa.call_tile_loop_f64 ") + kname);
}

} // namespace v16::detail
