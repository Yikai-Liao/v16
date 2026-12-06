#define PY_SSIZE_T_CLEAN

#include "pyjit/direct_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>

#include "pyjit/flat_ssa.hpp"
#include "pyjit/runtime_stats.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/mach_ir.hpp"

namespace v16::pyjit {

void store_fn_vectorcall(PyFunctionObject* fn, vectorcallfunc vc, uint32_t func_ver) noexcept {
    if (!fn || !vc) return;
#if defined(Py_GIL_DISABLED)
    static_assert(std::atomic_ref<vectorcallfunc>::is_always_lock_free,
                  "vectorcallfunc must support lock-free atomic_ref on 3.15t");
    static_assert(std::atomic_ref<uint32_t>::is_always_lock_free,
                  "func_version must support lock-free atomic_ref on 3.15t");
    std::atomic_ref<uint32_t>(fn->func_version).store(func_ver, std::memory_order_release);
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(vc, std::memory_order_release);
#else
    PyFunction_SetVectorcall(fn, vc);
    fn->func_version = func_ver;
#endif
}

vectorcallfunc load_fn_vectorcall(PyFunctionObject* fn) noexcept {
    if (!fn) return nullptr;
#if defined(Py_GIL_DISABLED)
    return std::atomic_ref<vectorcallfunc>(fn->vectorcall).load(std::memory_order_acquire);
#else
    return fn->vectorcall;
#endif
}

bool function_has_annotations(PyFunctionObject* fn) noexcept {
    if (!fn) return false;
    bool has_annotate = false;
    PyObject* ann = nullptr;
    Py_BEGIN_CRITICAL_SECTION(fn);
    has_annotate = (fn->func_annotate != nullptr);
    if (!has_annotate && fn->func_annotations && PyDict_Check(fn->func_annotations)) {
        ann = Py_NewRef(fn->func_annotations);
    }
    Py_END_CRITICAL_SECTION();
    if (has_annotate) return true;
    if (!ann) return false;
    const bool non_empty = PyDict_Size(ann) > 0;
    Py_DECREF(ann);
    return non_empty;
}

bool is_code_jit_eligible(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept {
    out_has_loop = false;
    if (!co || co->co_argcount > 16 || co->co_kwonlyargcount != 0 || co->co_ncellvars > 0) {
        return false;
    }
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) {
        return false;
    }
    if (co->co_filename && PyUnicode_Check(co->co_filename)) {
        const char* fnm = PyUnicode_AsUTF8(co->co_filename);
        if (fnm && std::strncmp(fnm, "<frozen", 7) == 0) return false;
    }
    if (co->co_name && PyUnicode_Check(co->co_name)) {
        const char* cnm = PyUnicode_AsUTF8(co->co_name);
        if (cnm && std::strcmp(cnm, "__annotate__") == 0) return false;
    }
    return can_jit_bytecode(co, out_has_loop, explicit_jit);
}

const PyObject* const* resolve_vectorcall_args(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
    Py_ssize_t nargs, PyObject* kwnames, PyObject* buf[16], Py_ssize_t& out_n) noexcept {
    if (kwnames) return nullptr;
    const Py_ssize_t exp = co->co_argcount;
    if (nargs == exp) {
        out_n = exp;
        return args;
    }
    if (nargs > exp || exp > 16 || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) {
        return nullptr;
    }
    const Py_ssize_t ndef = PyTuple_GET_SIZE(fn->func_defaults);
    const Py_ssize_t min_a = exp - ndef;
    if (nargs < min_a) return nullptr;
    for (Py_ssize_t i = 0; i < nargs; ++i) buf[i] = args[i];
    for (Py_ssize_t i = nargs; i < exp; ++i) buf[i] = PyTuple_GET_ITEM(fn->func_defaults, i - min_a);
    out_n = exp;
    return buf;
}

bool materialize_unit_bundle(
    v16::substrate::CompileArena& arena,
    CompiledPyUnit& unit,
    const v16::substrate::CompiledArtifact& fast_art,
    const v16::substrate::CompiledArtifact* inner_art,
    const v16::substrate::InspectArtifact* fast_inspect,
    const v16::substrate::InspectArtifact* inner_inspect) noexcept {
    using namespace v16::substrate;
    if (!fast_art.ok() || (inner_art && !inner_art->ok()) || arena.oom()) return false;

    MachProgram mp(arena);
    mp.num_params = 4;
    const uint16_t v_callable = mp.new_vreg(false); // p0: PyObject* callable
    const uint16_t v_args = mp.new_vreg(false);     // p1: PyObject* const* args
    const uint16_t v_nargsf = mp.new_vreg(false);   // p2: size_t nargsf
    const uint16_t v_kwnames = mp.new_vreg(false);  // p3: PyObject* kwnames

    const FrameSlot bcode_slot = mp.alloc_slot(8);
    const uint16_t lbl_slow_dispatch = mp.new_label();
    const uint16_t lbl_slow_return = mp.new_label();

    // 1. On 3.15t, enter QSBR active epoch BEFORE loading valid_flag so retiring threads
    //    cannot unmap this unit while we are checking or executing it.
#if defined(Py_GIL_DISABLED)
    mp.emit(MachInst{
        .op = MachOp::CallConstPtrI64,
        .num_call_args = 0,
        .dst = mp.new_vreg(false),
        .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_rt_ft_enter), "v16_rt_ft_enter"),
    });
#endif

    // 2. Push-invalidated valid_flag check (single byte load from HotUnitState+0)
    const uint16_t ci_hot = mp.add_const_u64(reinterpret_cast<uint64_t>(&unit.hot), "unit_hot");
    const uint16_t v_hot0 = mp.ld_cp(ci_hot);
    const uint16_t v_vf = mp.new_vreg(false);
    mp.emit(MachInst{.op = MachOp::LoadU8, .dst = v_vf, .lhs = v_hot0, .imm32 = 0});
    mp.emit(MachInst{.op = MachOp::BranchZero, .lhs = v_vf, .target_label = lbl_slow_dispatch});

    // 3. Fast keyword & arity guard
    mp.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = v_kwnames, .target_label = lbl_slow_dispatch});
    const uint64_t nargs_mask = ~static_cast<uint64_t>(PY_VECTORCALL_ARGUMENTS_OFFSET);
    const uint16_t v_mask = mp.ld_cp(mp.add_const_u64(nargs_mask, "nargs_mask"));
    const uint16_t v_nargs = mp.bin_i64(MachOp::AndI64, v_nargsf, v_mask);
    mp.br_cmp_imm(CondCode::Ne, v_nargs, int32_t(unit.expected_nargs), lbl_slow_dispatch);

    // 4. GIL-mode re-entrancy call guard (zero atomic overhead)
#if !defined(Py_GIL_DISABLED)
    const uint16_t ci_depth = mp.add_const_u64(reinterpret_cast<uint64_t>(gil_jit_depth_ptr()), "gil_jit_depth");
    const uint16_t v_dp0 = mp.ld_cp(ci_depth);
    mp.st_i64(v_dp0, 0, mp.add_imm(mp.ld_i64(v_dp0, 0), 1));
#endif

    // 5. Zero bailout slot and directly invoke co-located `FastEntry` (bundle entry 1)
    const uint16_t v_bcode_ptr = mp.slot_addr(bcode_slot);
    mp.st_i64(v_bcode_ptr, 0, mp.imm_i64(0));
    const uint16_t v_res = mp.new_vreg(false);
    const uint16_t self_args[4] = {v_args, v_nargs, v_callable, v_bcode_ptr};
    mp.emit_call_bundle(1, CallConv::NativeC, RetKind::I64, v_res, kInvalidVReg, self_args);
    mp.emit(MachInst{.op = MachOp::BranchZero, .lhs = v_res, .target_label = lbl_slow_return});

    // 6. Fast return: update hot call counter + leave active-call guard + return result
#if !defined(Py_GIL_DISABLED)
    const uint16_t v_hot1 = mp.ld_cp(ci_hot);
    constexpr int32_t kFastCallsOff = static_cast<int32_t>(offsetof(HotUnitState, fast_calls_gil));
    mp.st_i64(v_hot1, kFastCallsOff, mp.add_imm(mp.ld_i64(v_hot1, kFastCallsOff), 1));
    const uint16_t v_dp1 = mp.ld_cp(ci_depth);
    mp.st_i64(v_dp1, 0, mp.add_imm(mp.ld_i64(v_dp1, 0), -1));
#else
    {
        const uint16_t v_u1 = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&unit), "unit_ptr"));
        const uint16_t leave_args_off = mp.push_call_args({v_u1});
        mp.emit(MachInst{
            .op = MachOp::CallConstPtrI64,
            .num_call_args = 1,
            .dst = mp.new_vreg(false),
            .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_rt_ft_leave_ok), "v16_rt_ft_leave_ok"),
            .call_arg_off = leave_args_off,
        });
    }
#endif
    mp.emit(MachInst{.op = MachOp::RetI64, .lhs = v_res});

    // 7. Cold path: bailout or exception returned nullptr from `FastEntry`
    mp.mark_cold(lbl_slow_return);
    const uint16_t v_bcode = mp.ld_i64(mp.slot_addr(bcode_slot), 0);
    const uint16_t v_u_ret = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&unit), "unit_ptr"));
    const uint16_t v_sret = mp.new_vreg(false);
    const uint16_t sret_args_off = mp.push_call_args({v_callable, v_args, v_u_ret, v_bcode});
    mp.emit(MachInst{
        .op = MachOp::CallConstPtrI64,
        .is_cold_call = 1,
        .num_call_args = 4,
        .dst = v_sret,
        .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_vc_slow_return), "v16_vc_slow_return"),
        .call_arg_off = sret_args_off,
    });
#if !defined(Py_GIL_DISABLED)
    const uint16_t v_dp2 = mp.ld_cp(ci_depth);
    mp.st_i64(v_dp2, 0, mp.add_imm(mp.ld_i64(v_dp2, 0), -1));
#else
    mp.emit(MachInst{
        .op = MachOp::CallConstPtrI64,
        .is_cold_call = 1,
        .num_call_args = 0,
        .dst = mp.new_vreg(false),
        .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_rt_ft_leave_only), "v16_rt_ft_leave_only"),
    });
#endif
    mp.emit(MachInst{.op = MachOp::RetI64, .lhs = v_sret});

    // 8. Cold path: invalidated/disabled, kwargs, or default-arg arity mismatch
    mp.mark_cold(lbl_slow_dispatch);
    const uint16_t v_u_dsp = mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(&unit), "unit_ptr"));
    const uint16_t v_sdsp = mp.new_vreg(false);
    const uint16_t sdsp_args_off = mp.push_call_args({v_callable, v_args, v_nargsf, v_kwnames, v_u_dsp});
    mp.emit(MachInst{
        .op = MachOp::CallConstPtrI64,
        .is_cold_call = 1,
        .num_call_args = 5,
        .dst = v_sdsp,
        .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_vc_slow_dispatch), "v16_vc_slow_dispatch"),
        .call_arg_off = sdsp_args_off,
    });
#if defined(Py_GIL_DISABLED)
    mp.emit(MachInst{
        .op = MachOp::CallConstPtrI64,
        .is_cold_call = 1,
        .num_call_args = 0,
        .dst = mp.new_vreg(false),
        .const_idx = mp.add_const_u64(reinterpret_cast<uint64_t>(&v16_rt_ft_leave_only), "v16_rt_ft_leave_only"),
    });
#endif
    mp.emit(MachInst{.op = MachOp::RetI64, .lhs = v_sdsp});

    if (arena.oom()) return false;
    CompiledArtifact vc_art = compile_mach_program(mp, host_arch(), nullptr);
    if (!vc_art.ok() || arena.oom()) return false;

    char vc_sym_buf[256];
    const int vc_len = std::snprintf(vc_sym_buf, sizeof(vc_sym_buf), "%.*s.vc",
                                     int(std::min<size_t>(unit.qualname.size(), 240u)), unit.qualname.data());
    const std::string_view vc_sym(vc_sym_buf, vc_len > 0 ? std::min<size_t>(size_t(vc_len), sizeof(vc_sym_buf) - 1u) : 0u);

    CodeEntrySpec specs[3]{};
    specs[0] = CodeEntrySpec{&vc_art, vc_sym, nullptr};
    specs[1] = CodeEntrySpec{&fast_art, unit.qualname, fast_inspect};
    size_t nspecs = 2;
    char inner_sym_buf[256];
    if (inner_art) {
        const int in_len = std::snprintf(inner_sym_buf, sizeof(inner_sym_buf), "%.*s.inner",
                                         int(std::min<size_t>(unit.qualname.size(), 240u)), unit.qualname.data());
        const std::string_view inner_sym(
            inner_sym_buf, in_len > 0 ? std::min<size_t>(size_t(in_len), sizeof(inner_sym_buf) - 1u) : 0u);
        specs[2] = CodeEntrySpec{inner_art, inner_sym, inner_inspect};
        nspecs = 3;
    }

    unit.exec_handle = materialize(std::span<const CodeEntrySpec>(specs, nspecs));
    if (!unit.exec_handle.valid() || unit.exec_handle.entry_count() != nspecs) {
        unit.exec_handle.release();
        return false;
    }
    unit.vectorcall_entry = unit.exec_handle.entry_as<vectorcallfunc>(0);
    unit.self_native_fn = unit.exec_handle.entry_as<void*>(1);
    unit.vectorcall_code_bytes = vc_art.code_size();
    unit.has_inner_exec = (inner_art != nullptr);
    return unit.vectorcall_entry != nullptr && unit.self_native_fn != nullptr;
}

} // namespace v16::pyjit
