#pragma once

// ============================================================================
// Pass 2: Dual-Entry Unboxed Self-Recursion (`CallSelfI64` / `CallSelfF64`)
// ----------------------------------------------------------------------------
// Lowers self-recursive scalar Python functions (`1..4` Int64 or Float64 args)
// into a native PC-relative recursive `inner_exec` body (zero PyObject boxing,
// zero refcount writes) paired with a thin Python vectorcall guard wrapper.
// ============================================================================

#include "tiled_loops.hpp"

namespace v16::detail {

inline bool try_compile_unboxed_recursion(
    CompileArena& arena,
    PyFunctionObject* fn, PyCodeObject* co, const ParamHints& hints,
    PyObject* const* sample_args, Py_ssize_t nargs, TargetArch arch,
    bool materialize_exec, bool inspect_mode, CompiledPyUnit& unit) {
    if (nargs < 1 || nargs > 8 || co->co_nfreevars > 0) return false;

    bool all_i64 = true, all_f64 = true, used_hint = false;
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        HintKind hk = (i < Py_ssize_t(hints.size())) ? hints[size_t(i)].kind : HintKind::None;
        PyObject* sa = sample_args ? sample_args[i] : nullptr;
        bool i_ok = false, f_ok = false;
        if (hk == HintKind::Int64 && (!sa || (PyLong_CheckExact(sa) && !PyBool_Check(sa)))) { i_ok = true; used_hint = true; }
        else if (hk == HintKind::Float64 && (!sa || PyFloat_CheckExact(sa) || (PyLong_CheckExact(sa) && !PyBool_Check(sa)))) { f_ok = true; used_hint = true; }
        else if (sa && PyLong_CheckExact(sa) && !PyBool_Check(sa)) i_ok = true;
        else if (sa && PyFloat_CheckExact(sa)) f_ok = true;
        all_i64 &= i_ok;
        all_f64 &= f_ok;
    }
    if (!all_i64 && !all_f64) return false;
    const bool is_f64 = all_f64 && !all_i64;
    if (!is_f64) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i)
            if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) return false;
    }

    MachProgram imp(arena);
    imp.num_params = uint8_t(nargs + 1); // scalar params + `int64_t* err_out`
    ArenaVec<uint16_t> loc_v(arena);
    if (!loc_v.resize(size_t(co->co_nlocalsplus), kInvalidVReg)) return false;
    for (Py_ssize_t i = 0; i < nargs; ++i) loc_v[size_t(i)] = imp.new_vreg(is_f64);
    uint16_t v_err = imp.new_vreg(false);
    for (int i = int(nargs); i < co->co_nlocalsplus; ++i) {
        loc_v[size_t(i)] = imp.new_vreg(is_f64);
        if (is_f64) imp.emit({.op = MachOp::MovF64, .dst = loc_v[size_t(i)], .lhs = imp.imm_f64(0.0)});
        else        imp.emit({.op = MachOp::MovImm64, .dst = loc_v[size_t(i)], .imm64 = 0});
    }
    const int max_stk = std::max<int>(co->co_stacksize + 4, 8);
    ArenaVec<uint16_t> stk_v(arena);
    ArenaVec<uint8_t> stk_is_fn(arena);
    if (!stk_v.resize(size_t(max_stk), kInvalidVReg) || !stk_is_fn.resize_zeroed(size_t(max_stk))) return false;
    for (int i = 0; i < max_stk; ++i) {
        stk_v[size_t(i)] = imp.new_vreg(is_f64);
        if (is_f64) imp.emit({.op = MachOp::MovF64, .dst = stk_v[size_t(i)], .lhs = imp.imm_f64(0.0)});
        else        imp.emit({.op = MachOp::MovImm64, .dst = stk_v[size_t(i)], .imm64 = 0});
    }

    const uint32_t fln = uint32_t(co->co_firstlineno);
    uint16_t depth_fail = imp.new_label(), ovf_lbl = imp.new_label(), div0_lbl = imp.new_label(), prop_err = imp.new_label();
    uint16_t ok_d = emit_c_call(imp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_rec_enter), "v16_rt_rec_enter", {}, fln);
    imp.emit({.op = MachOp::BranchZero, .lhs = ok_d, .target_label = depth_fail, .py_line = fln});

    const Py_ssize_t code_len = Py_SIZE(co);
    ArenaVec<uint16_t> pc_lbl(arena);
    ArenaVec<int32_t> pc_sp(arena);
    if (!pc_lbl.resize(size_t(code_len + 1), uint16_t(0xFFFF)) || !pc_sp.resize(size_t(code_len + 1), int32_t(-1))) {
        return false;
    }
    bool label_ok = rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        const Py_ssize_t npc = ins.npc;
        Py_ssize_t tpc = -1;
        if (b == JUMP_FORWARD || b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE) tpc = npc + a;
        else if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) tpc = npc - a;
        if (tpc >= 0) {
            if (tpc > code_len) return false;
            if (pc_lbl[size_t(tpc)] == 0xFFFF) pc_lbl[size_t(tpc)] = imp.new_label();
        }
        return true;
    });
    if (!label_ok || arena.oom()) return false;

    int sp = 0;
    bool dead = false;
    auto push_val = [&](uint16_t v, uint32_t ln, bool fn_marker = false) -> bool {
        if (sp < 0 || sp >= max_stk) return false;
        stk_is_fn[size_t(sp)] = fn_marker ? 1u : 0u;
        if (!fn_marker) {
            if (is_f64) imp.emit({.op = MachOp::MovF64, .dst = stk_v[size_t(sp)], .lhs = v, .py_line = ln});
            else        imp.emit({.op = MachOp::MovReg, .dst = stk_v[size_t(sp)], .lhs = v, .py_line = ln});
        }
        ++sp;
        return true;
    };
    auto pop_val = [&]() -> uint16_t { return (sp > 0) ? stk_v[size_t(--sp)] : kInvalidVReg; };

    const bool body_ok = rt::for_each_bytecode<true>(co, [&](const rt::DecodedBc& ins) -> bool {
        const Py_ssize_t pc = ins.pc;
        const Py_ssize_t npc = ins.npc;
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        const uint32_t ln = ins.py_line;

        if (pc_lbl[size_t(pc)] != 0xFFFF) {
            imp.mark(pc_lbl[size_t(pc)], ln);
            if (dead) {
                if (pc_sp[size_t(pc)] < 0) return false;
                sp = pc_sp[size_t(pc)];
                dead = false;
            } else {
                pc_sp[size_t(pc)] = sp;
            }
        }
        if (dead) return true;

        switch (b) {
            case RESUME: case NOP: case NOT_TAKEN: break;
            case POP_TOP: if (sp <= 0) return false; --sp; break;
            case COPY: if (sp < a || a <= 0) return false; if (!push_val(stk_v[size_t(sp - a)], ln)) return false; break;
            case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                if (!push_val(loc_v[size_t(a)], ln)) return false;
                break;
            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                if (!push_val(loc_v[size_t((a >> 4) & 0xF)], ln) || !push_val(loc_v[size_t(a & 0xF)], ln)) return false;
                break;
            case STORE_FAST: {
                uint16_t v = pop_val(); if (v == kInvalidVReg) return false;
                if (is_f64) imp.emit({.op = MachOp::MovF64, .dst = loc_v[size_t(a)], .lhs = v, .py_line = ln});
                else        imp.emit({.op = MachOp::MovReg, .dst = loc_v[size_t(a)], .lhs = v, .py_line = ln});
                break;
            }
            case STORE_FAST_LOAD_FAST: {
                uint16_t v = pop_val(); if (v == kInvalidVReg) return false;
                int st = (a >> 4) & 0xF, ld = a & 0xF;
                if (is_f64) imp.emit({.op = MachOp::MovF64, .dst = loc_v[size_t(st)], .lhs = v, .py_line = ln});
                else        imp.emit({.op = MachOp::MovReg, .dst = loc_v[size_t(st)], .lhs = v, .py_line = ln});
                if (!push_val(loc_v[size_t(ld)], ln)) return false;
                break;
            }
            case LOAD_SMALL_INT:
                if (!push_val(is_f64 ? imp.imm_f64(double(a), ln) : imp.imm_i64(a, ln), ln)) return false;
                break;
            case LOAD_CONST: {
                PyObject* c = PyTuple_GET_ITEM(co->co_consts, a);
                if (is_f64) {
                    if (PyFloat_CheckExact(c)) { if (!push_val(imp.imm_f64(PyFloat_AS_DOUBLE(c), ln), ln)) return false; }
                    else if (PyLong_CheckExact(c) && !PyBool_Check(c)) { if (!push_val(imp.imm_f64(PyLong_AsDouble(c), ln), ln)) return false; }
                    else return false;
                } else {
                    if (!PyLong_CheckExact(c) || PyBool_Check(c)) return false;
                    int ov = 0; long long iv = PyLong_AsLongLongAndOverflow(c, &ov);
                    if (ov) return false;
                    if (!push_val(imp.imm_i64(int64_t(iv), ln), ln)) return false;
                }
                break;
            }
            case UNARY_NEGATIVE: {
                uint16_t x = pop_val(); if (x == kInvalidVReg) return false;
                if (is_f64) {
                    uint16_t d = imp.new_vreg(true);
                    imp.emit({.op = MachOp::NegF64, .dst = d, .lhs = x, .py_line = ln});
                    if (!push_val(d, ln)) return false;
                } else {
                    uint16_t d = imp.new_vreg(false);
                    imp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = imp.imm_i64(0, ln), .rhs = x, .target_label = ovf_lbl, .py_line = ln});
                    if (!push_val(d, ln)) return false;
                }
                break;
            }
            case BINARY_OP: {
                uint16_t r = pop_val(), l = pop_val();
                if (l == kInvalidVReg || r == kInvalidVReg) return false;
                int bop = (a >= 13 && a <= 25) ? (a - 13) : a;
                uint16_t d = imp.new_vreg(is_f64);
                if (is_f64) {
                    MachOp mop = (bop == 0) ? MachOp::AddF64 : (bop == 10) ? MachOp::SubF64 : (bop == 5) ? MachOp::MulF64 : (bop == 11) ? MachOp::DivF64 : MachOp::MovImm64;
                    if (mop == MachOp::MovImm64) return false;
                    if (bop == 11) imp.br_fcmp(CondCode::Eq, r, imp.imm_f64(0.0, ln), div0_lbl, ln);
                    imp.emit({.op = mop, .dst = d, .lhs = l, .rhs = r, .py_line = ln});
                } else {
                    if (bop == 0) imp.emit({.op = MachOp::AddI64Ovf, .dst = d, .lhs = l, .rhs = r, .target_label = ovf_lbl, .py_line = ln});
                    else if (bop == 10) imp.emit({.op = MachOp::SubI64Ovf, .dst = d, .lhs = l, .rhs = r, .target_label = ovf_lbl, .py_line = ln});
                    else if (bop == 5) imp.emit({.op = MachOp::MulI64Ovf, .dst = d, .lhs = l, .rhs = r, .target_label = ovf_lbl, .py_line = ln});
                    else if (bop == 2 || bop == 6) {
                        imp.emit({.op = MachOp::BranchZero, .lhs = r, .target_label = div0_lbl, .py_line = ln});
                        if (bop == 2) {
                            uint16_t nm1 = imp.new_label(), nc = imp.new_vreg(false);
                            imp.br_cmp_imm(CondCode::Ne, r, -1, nm1, ln);
                            imp.emit({.op = MachOp::SubI64Ovf, .dst = nc, .lhs = imp.imm_i64(0, ln), .rhs = l, .target_label = ovf_lbl, .py_line = ln});
                            imp.mark(nm1, ln);
                        }
                        void* fp = (bop == 2) ? reinterpret_cast<void*>(&v16_rt_floordiv_i64) : reinterpret_cast<void*>(&v16_rt_mod_i64);
                        d = emit_c_call(imp, MachOp::CallConstPtrI64, fp, (bop == 2) ? "v16_rt_floordiv_i64" : "v16_rt_mod_i64", {l, r}, ln);
                    } else if (bop == 1) d = imp.bin_i64(MachOp::AndI64, l, r, ln);
                    else if (bop == 7) d = imp.bin_i64(MachOp::OrI64, l, r, ln);
                    else if (bop == 12) d = imp.bin_i64(MachOp::XorI64, l, r, ln);
                    else if (bop == 3) {
                        imp.br_cmp_imm(CondCode::Lt, r, 0, ovf_lbl, ln);
                        imp.br_cmp_imm(CondCode::Ge, r, 63, ovf_lbl, ln);
                        d = imp.bin_i64(MachOp::ShlI64, l, r, ln);
                        imp.br_cmp(CondCode::Ne, imp.bin_i64(MachOp::SarI64, d, r, ln), l, ovf_lbl, ln);
                    } else if (bop == 9) {
                        imp.br_cmp_imm(CondCode::Lt, r, 0, ovf_lbl, ln);
                        uint16_t cap = imp.new_label(), sh = imp.new_vreg(false);
                        imp.emit({.op = MachOp::MovReg, .dst = sh, .lhs = r, .py_line = ln});
                        imp.br_cmp_imm(CondCode::Lt, sh, 63, cap, ln);
                        imp.emit({.op = MachOp::MovImm64, .dst = sh, .imm64 = 63, .py_line = ln});
                        imp.mark(cap, ln);
                        d = imp.bin_i64(MachOp::SarI64, l, sh, ln);
                    } else return false;
                }
                if (!push_val(d, ln)) return false;
                break;
            }
            case COMPARE_OP: {
                if (is_f64) return false; // Keep compare stack integer-typed in unified scalar slots
                uint16_t r = pop_val(), l = pop_val();
                if (l == kInvalidVReg || r == kInvalidVReg) return false;
                static constexpr CondCode kCc[6] = {CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
                int idx = (a >> 5) & 7;
                if (idx > 5) return false;
                uint16_t d = imp.new_vreg(false);
                imp.emit({.op = MachOp::CmpI64, .cond = kCc[idx], .dst = d, .lhs = l, .rhs = r, .py_line = ln});
                if (!push_val(d, ln)) return false;
                break;
            }
            case TO_BOOL:
                if (is_f64 || sp <= 0) return false;
                break;
            case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: {
                if (is_f64) return false;
                uint16_t c = pop_val(); if (c == kInvalidVReg) return false;
                Py_ssize_t tpc = npc + a;
                if (tpc < 0 || tpc > code_len) return false;
                pc_sp[size_t(tpc)] = sp;
                imp.emit({.op = (b == POP_JUMP_IF_TRUE) ? MachOp::BranchNonZero : MachOp::BranchZero, .lhs = c, .target_label = pc_lbl[size_t(tpc)], .py_line = ln});
                break;
            }
            case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT: {
                Py_ssize_t tpc = (b == JUMP_FORWARD) ? (npc + a) : (npc - a);
                if (tpc < 0 || tpc > code_len) return false;
                pc_sp[size_t(tpc)] = sp;
                imp.jmp(pc_lbl[size_t(tpc)], ln);
                dead = true;
                break;
            }
            case LOAD_GLOBAL: {
                PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                PyObject* g = nullptr;
                const bool w_ok =
                    WatcherGraph::instance().watched_dict_lookup(fn->func_globals, nm, g);
                const bool match = w_ok && (g == reinterpret_cast<PyObject*>(fn));
                Py_XDECREF(g);
                if (!match) return false;
                unit.watched_dict_keys.push_back(
                    {fn->func_globals, nm, reinterpret_cast<PyObject*>(fn)});
                if (!push_val(imp.imm_i64(0, ln), ln, true)) return false;
                if ((a & 1) && !push_val(imp.imm_i64(0, ln), ln, true)) return false;
                break;
            }
            case PUSH_NULL:
                if (!push_val(imp.imm_i64(0, ln), ln, true)) return false;
                break;
            case CALL: {
                if (a != int(nargs) || sp < a + 2) return false;
                std::array<uint16_t, 10> cargs;
                cargs.fill(kInvalidVReg);
                for (int k = a - 1; k >= 0; --k) cargs[size_t(k)] = pop_val();
                if (!stk_is_fn[size_t(sp - 1)] && !stk_is_fn[size_t(sp - 2)]) return false;
                sp -= 2;
                cargs[size_t(a)] = v_err;
                uint16_t rd = imp.new_vreg(is_f64);
                const uint16_t arg_off = imp.push_call_args(std::span<const uint16_t>{cargs.data(), size_t(a + 1)});
                MachInst mi{.op = is_f64 ? MachOp::CallSelfF64 : MachOp::CallSelfI64, .num_call_args = uint8_t(a + 1), .dst = rd, .call_arg_off = arg_off, .py_line = ln};
                imp.emit(mi);
                uint16_t ev = imp.ld_i64(v_err, 0, ln);
                imp.emit({.op = MachOp::BranchNonZero, .lhs = ev, .target_label = prop_err, .py_line = ln});
                if (!push_val(rd, ln)) return false;
                break;
            }
            case RETURN_VALUE: {
                uint16_t rv = pop_val(); if (rv == kInvalidVReg) return false;
                emit_c_call(imp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_rec_leave), "v16_rt_rec_leave", {}, ln);
                imp.emit({.op = is_f64 ? MachOp::RetF64 : MachOp::RetI64, .lhs = rv, .py_line = ln});
                dead = true;
                break;
            }
            default:
                return false;
        }
        return !arena.oom();
    });
    if (!body_ok || arena.oom()) return false;

    auto emit_err_ret = [&](uint16_t lbl, BailoutReason r, bool leave_rec) {
        imp.mark(lbl, fln);
        if (leave_rec) emit_c_call(imp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_rec_leave), "v16_rt_rec_leave", {}, fln, true);
        if (r != BailoutReason::None) imp.st_i64(v_err, 0, imp.imm_i64((int64_t(fln) << 8) | int64_t(r), fln), fln);
        imp.emit({.op = is_f64 ? MachOp::RetF64 : MachOp::RetI64, .lhs = is_f64 ? imp.imm_f64(0.0, fln) : imp.imm_i64(0, fln), .py_line = fln});
    };
    emit_err_ret(depth_fail, BailoutReason::BoundsOrRangeFallback, false);
    emit_err_ret(ovf_lbl, BailoutReason::Int64Overflow, true);
    emit_err_ret(div0_lbl, BailoutReason::ZeroDivision, true);
    emit_err_ret(prop_err, BailoutReason::None, true);

    InspectArtifact inner_inspect;
    InspectArtifact* inspect_ptr = inspect_mode ? &inner_inspect : nullptr;
    CompiledArtifact inner_art = compile_mach_program(imp, arch, inspect_ptr);
    if (!inner_art.ok() || arena.oom()) return false;

    // Outer Python entry guard wrapper -> calls co-located `InnerUnboxed` (bundle entry 2)
    MachProgram omp(arena);
    omp.num_params = 4;
    const FrameSlot ok_slot = omp.alloc_slot(8);
    const FrameSlot err_slot = omp.alloc_slot(8);
    uint16_t v_args = omp.new_vreg(false), v_na = omp.new_vreg(false), v_ctx = omp.new_vreg(false), v_bail = omp.new_vreg(false);
    (void)v_na; (void)v_ctx;
    uint16_t bail_type = omp.new_label(), bail_inner = omp.new_label();
    std::array<uint16_t, 10> call_a;
    call_a.fill(kInvalidVReg);
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        uint16_t pa = omp.ld_i64(v_args, int32_t(i * 8), fln);
        call_a[size_t(i)] = is_f64 ? emit_unbox_f64(omp, pa, ok_slot, bail_type, fln, true)
                                   : emit_unbox_i64(omp, pa, ok_slot, bail_type, fln);
    }
    uint16_t err_ptr = omp.slot_addr(err_slot, 0, fln);
    omp.st_i64(err_ptr, 0, omp.imm_i64(0, fln), fln);
    call_a[size_t(nargs)] = err_ptr;

    uint16_t res_v = omp.new_vreg(is_f64);
    omp.emit_call_bundle(1, is_f64 ? RetKind::F64 : RetKind::I64, res_v,
                         std::span<const uint16_t>{call_a.data(), static_cast<size_t>(nargs + 1)},
                         fln);
    uint16_t err_v = omp.ld_i64(err_ptr, 0, fln);
    omp.emit({.op = MachOp::BranchNonZero, .lhs = err_v, .target_label = bail_inner, .py_line = fln});

    uint16_t boxed = is_f64
        ? emit_c_call(omp, MachOp::CallConstPtrBoxF64, reinterpret_cast<void*>(&PyFloat_FromDouble), "PyFloat_FromDouble", {res_v}, fln)
        : emit_c_call(omp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(&v16_rt_box_i64), "v16_rt_box_i64", {res_v}, fln);
    omp.emit({.op = MachOp::RetI64, .lhs = boxed, .py_line = fln});

    omp.mark(bail_inner, fln);
    omp.st_i64(v_bail, 0, err_v, fln);
    omp.emit({.op = MachOp::RetI64, .lhs = omp.imm_i64(0, fln), .py_line = fln});

    omp.mark(bail_type, fln);
    omp.st_i64(v_bail, 0, omp.imm_i64((int64_t(fln) << 8) | int64_t(BailoutReason::TypeGuardMismatch), fln), fln);
    omp.emit({.op = MachOp::RetI64, .lhs = omp.imm_i64(0, fln), .py_line = fln});

    CompiledArtifact outer_art = compile_mach_program(omp, arch, nullptr);
    if (!outer_art.ok() || arena.oom()) return false;

    // Expose `inner_art` disasm + reg_alloc for `v16.inspect` / `compile_dry_run` transparency!
    unit.target_arch = arch;
    unit.compile_ok = true;
    unit.native_code_bytes = inner_art.code_size();
    unit.used_type_hints = used_hint;
    unit.intrinsics.push_back({fln, "unboxed_self_recursion", is_f64 ? "CallSelfF64" : "CallSelfI64"});
    if (inspect_mode && unit.inspect_data) {
        unit.copy_inspect_const_pool(imp);
        unit.inspect_data->reg_alloc = std::move(inner_inspect.reg_alloc);
        unit.inspect_data->disasm = std::move(inner_inspect.disasm);
        unit.inspect_data->ssa_insts.push_back({.op = SsaOp::CallSelfUnboxed, .type = is_f64 ? ValType::Float64 : ValType::Int64, .dst = 0, .py_line = fln});
        unit.inspect_data->ssa_dump.push_back(std::string("#0 [L") + std::to_string(fln) + "] %0 = ssa.call_self_unboxed");
    }
    if (materialize_exec && arch == host_arch()) {
        if (!materialize_unit_bundle(arena, unit, outer_art, &inner_art, nullptr, inspect_ptr)) {
            unit.reset_for_retry();
            return false;
        }
    }
    return true;
}

} // namespace v16::detail
