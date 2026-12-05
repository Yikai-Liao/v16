#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE
#include "pyjit/fast_sort.hpp"

#include <opcode_ids.h>
#include <internal/pycore_code.h>
#include <internal/pycore_opcode_metadata.h>

#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/hwy_kernels.hpp"
#include "substrate/mach_ir.hpp"

#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace fulmen::pyjit {

namespace {

using fulmen::substrate::CondCode;
using fulmen::substrate::ExecutableCodeHandle;
using fulmen::substrate::MachInst;
using fulmen::substrate::MachOp;
using fulmen::substrate::MachProgram;

using BatchExtractFn = int64_t (*)(PyObject* const* items, int64_t n, void* out_keys);

struct CachedKeyKernel {
    uint32_t ver = 0;
    bool is_float = true;
    MachProgram prog;
    fulmen::substrate::CompiledArtifact art;
    ExecutableCodeHandle exec;
};

std::mutex g_mu;
std::unordered_map<PyCodeObject*, std::shared_ptr<CachedKeyKernel>> g_cache;

struct SVal { uint16_t v = 0xFFFF; bool flt = false, obj = false; };

uint16_t unbox_num(MachProgram& p, uint16_t o, bool wf, uint16_t cf, uint16_t cl, uint16_t bail, uint32_t ln) {
    uint16_t ty = p.ld_i64(o, 8, ln);
    if (wf) { p.br_cmp(CondCode::Ne, ty, p.ld_cp(cf, ln), bail, ln); return p.ld_f64(o, 16, ln); }
    p.br_cmp(CondCode::Ne, ty, p.ld_cp(cl, ln), bail, ln);
    uint16_t tag = p.ld_i64(o, 16, ln);
    p.br_cmp(CondCode::Lt, tag, p.imm_i64(0, ln), bail, ln);
    p.br_cmp(CondCode::Ge, tag, p.imm_i64(16, ln), bail, ln);
    uint16_t dig = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::LoadU32, .dst = dig, .lhs = o, .imm32 = 24, .py_line = ln});
    return p.bin_i64(MachOp::MulI64, p.bin_i64(MachOp::SubI64, p.imm_i64(1, ln), p.bin_i64(MachOp::AndI64, tag, p.imm_i64(3, ln), ln), ln), dig, ln);
}

std::shared_ptr<CachedKeyKernel> compile_key_kernel(PyFunctionObject* fn, PyObject* sample) {
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    if (co->co_argcount != 1 || co->co_kwonlyargcount != 0 || (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE))) return nullptr;
    if (fn->func_closure && PyTuple_GET_SIZE(fn->func_closure) > 0) return nullptr;

    PyObject* pr = PyObject_CallOneArg(reinterpret_cast<PyObject*>(fn), sample);
    if (!pr) { PyErr_Clear(); return nullptr; }
    for (int w = 0; w < 8; ++w) { PyObject* r2 = PyObject_CallOneArg(reinterpret_cast<PyObject*>(fn), sample); if (!r2) { Py_DECREF(pr); PyErr_Clear(); return nullptr; } Py_DECREF(r2); }
    const bool out_f = PyFloat_CheckExact(pr), out_i = PyLong_CheckExact(pr);
    Py_DECREF(pr);
    if (!out_f && !out_i) return nullptr;

    MachProgram p; p.num_int_params = 3;
    uint16_t v_it = p.new_vreg(false), v_n = p.new_vreg(false), v_out = p.new_vreg(false);
    uint16_t cf = p.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat"), cl = p.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong");
    uint16_t cs = p.add_const_u64(reinterpret_cast<uint64_t>(Py_TYPE(sample)), Py_TYPE(sample)->tp_name);
    uint16_t l_lp = p.new_label(), l_dn = p.new_label(), l_bl = p.new_label();
    uint16_t v_i = p.imm_i64(0), v_s8 = p.imm_i64(8), v_1 = p.imm_i64(1);
    uint32_t ln = uint32_t(co->co_firstlineno);

    p.mark(l_lp); p.br_cmp(CondCode::Ge, v_i, v_n, l_dn);
    uint16_t boff = p.bin_i64(MachOp::MulI64, v_i, v_s8), item = p.ld_i64(p.bin_i64(MachOp::AddI64, v_it, boff), 0);
    p.br_cmp(CondCode::Ne, p.ld_i64(item, 8), p.ld_cp(cs), l_bl);

    std::vector<SVal> loc(size_t(co->co_nlocalsplus));
    if (PyFloat_CheckExact(sample)) loc[0] = {p.ld_f64(item, 16), true, false};
    else if (PyLong_CheckExact(sample)) loc[0] = {unbox_num(p, item, false, cf, cl, l_bl, ln), false, false};
    else loc[0] = {item, false, true};

    auto ens = [&](SVal s, bool wf) -> SVal { return s.obj ? SVal{unbox_num(p, s.v, wf, cf, cl, l_bl, ln), wf, false} : s; };
    auto tof = [&](SVal s) -> uint16_t {
        if (s.obj) return unbox_num(p, s.v, true, cf, cl, l_bl, ln);
        if (s.flt) return s.v;
        uint16_t fv = p.new_vreg(true); p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fv, .lhs = s.v, .py_line = ln}); return fv;
    };

    std::vector<SVal> st; _Py_CODEUNIT* bc = _PyCode_CODE(co); bool ok_ret = false; SVal rv{};
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t raw = bc[pc].op.code, bop = _PyOpcode_Deopt[raw]; int arg = bc[pc].op.arg;
        Py_ssize_t npc = pc + 1 + _PyOpcode_Caches[bop];
        if (bop == RESUME || bop == NOP || bop == NOT_TAKEN || bop == PUSH_NULL) { pc = npc; continue; }
        if (bop == LOAD_FAST || bop == LOAD_FAST_BORROW) { st.push_back(loc[size_t(arg)]); pc = npc; continue; }
        if (bop == LOAD_FAST_LOAD_FAST || bop == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { st.push_back(loc[size_t((arg >> 4) & 0xF)]); st.push_back(loc[size_t(arg & 0xF)]); pc = npc; continue; }
        if (bop == STORE_FAST) { if (st.empty()) return nullptr; loc[size_t(arg)] = st.back(); st.pop_back(); pc = npc; continue; }
        if (bop == LOAD_SMALL_INT) { st.push_back({p.imm_i64(arg, ln), false, false}); pc = npc; continue; }
        if (bop == LOAD_CONST) {
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, arg);
            if (PyFloat_CheckExact(c)) st.push_back({p.imm_f64(PyFloat_AS_DOUBLE(c), ln), true, false});
            else if (PyLong_CheckExact(c)) { int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(c, &ovf); if (ovf) return nullptr; st.push_back({p.imm_i64(v, ln), false, false}); }
            else return nullptr;
            pc = npc; continue;
        }
        if (raw == LOAD_ATTR_SLOT || raw == LOAD_ATTR_INSTANCE_VALUE) {
            if ((arg & 1) || st.empty() || !st.back().obj) return nullptr;
            SVal b = st.back(); st.pop_back();
            int32_t off = int32_t(reinterpret_cast<const _PyAttrCache*>(&bc[pc + 1])->index);
            if (raw == LOAD_ATTR_INSTANCE_VALUE) {
                uint16_t vv = p.new_vreg(false);
                p.emit(MachInst{.op = MachOp::LoadU8, .dst = vv, .lhs = b.v, .imm32 = int32_t(Py_TYPE(sample)->tp_basicsize + 3), .py_line = ln});
                p.emit(MachInst{.op = MachOp::BranchZero, .lhs = vv, .target_label = l_bl, .py_line = ln});
            }
            uint16_t vf = p.ld_i64(b.v, off, ln);
            p.emit(MachInst{.op = MachOp::BranchZero, .lhs = vf, .target_label = l_bl, .py_line = ln});
            st.push_back({vf, false, true}); pc = npc; continue;
        }
        if (raw == BINARY_OP_SUBSCR_TUPLE_INT || raw == BINARY_OP_SUBSCR_LIST_INT) {
            if (st.size() < 2) return nullptr;
            SVal idx = st.back(); st.pop_back(); SVal seq = st.back(); st.pop_back();
            if (!seq.obj || idx.flt || idx.obj) return nullptr;
            p.br_cmp(CondCode::Lt, idx.v, p.imm_i64(0), l_bl); p.br_cmp(CondCode::Ge, idx.v, p.ld_i64(seq.v, 16), l_bl);
            uint16_t off = p.bin_i64(MachOp::MulI64, idx.v, v_s8);
            st.push_back({raw == BINARY_OP_SUBSCR_TUPLE_INT ? p.ld_i64(p.bin_i64(MachOp::AddI64, seq.v, off), 32) : p.ld_i64(p.bin_i64(MachOp::AddI64, p.ld_i64(seq.v, 24), off), 0), false, true});
            pc = npc; continue;
        }
        if (bop == UNARY_NEGATIVE) {
            if (st.empty()) return nullptr;
            SVal a = ens(st.back(), out_f); st.pop_back();
            if (a.flt) { uint16_t d = p.new_vreg(true); p.emit(MachInst{.op = MachOp::NegF64, .dst = d, .lhs = a.v}); st.push_back({d, true, false}); }
            else { uint16_t d = p.new_vreg(false); p.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = d, .lhs = p.imm_i64(0), .rhs = a.v, .target_label = l_bl}); st.push_back({d, false, false}); }
            pc = npc; continue;
        }
        if (bop == BINARY_OP) {
            if (st.size() < 2) return nullptr;
            SVal b = st.back(); st.pop_back(); SVal a = st.back(); st.pop_back();
            if (arg == 11 || arg == 24 || a.flt || b.flt || (out_f && (a.obj || b.obj))) {
                uint16_t fa = tof(a), fb = tof(b); MachOp m = MachOp::Nop;
                if (arg == 0 || arg == 13) m = MachOp::AddF64;
                else if (arg == 10 || arg == 23) m = MachOp::SubF64;
                else if (arg == 5 || arg == 18) m = MachOp::MulF64;
                else if (arg == 11 || arg == 24) {
                    uint16_t z = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Eq, .dst = z, .lhs = fb, .rhs = p.imm_f64(0.0)});
                    p.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = z, .target_label = l_bl}); m = MachOp::DivF64;
                } else return nullptr;
                st.push_back({p.bin_f64(m, fa, fb, ln), true, false});
            } else {
                SVal ia = ens(a, false), ib = ens(b, false); uint16_t d = p.new_vreg(false);
                if (arg == 0 || arg == 13) p.emit(MachInst{.op = MachOp::AddI64Ovf, .dst = d, .lhs = ia.v, .rhs = ib.v, .target_label = l_bl});
                else if (arg == 10 || arg == 23) p.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = d, .lhs = ia.v, .rhs = ib.v, .target_label = l_bl});
                else if (arg == 5 || arg == 18) p.emit(MachInst{.op = MachOp::MulI64Ovf, .dst = d, .lhs = ia.v, .rhs = ib.v, .target_label = l_bl});
                else if (arg == 1 || arg == 14) d = p.bin_i64(MachOp::AndI64, ia.v, ib.v);
                else if (arg == 7 || arg == 20) d = p.bin_i64(MachOp::OrI64, ia.v, ib.v);
                else if (arg == 12 || arg == 25) d = p.bin_i64(MachOp::XorI64, ia.v, ib.v);
                else return nullptr;
                st.push_back({d, false, false});
            }
            pc = npc; continue;
        }
        if (bop == RETURN_VALUE) { if (st.empty()) return nullptr; rv = st.back(); st.pop_back(); ok_ret = true; break; }
        return nullptr;
    }
    if (!ok_ret) return nullptr;

    uint16_t optr = p.bin_i64(MachOp::AddI64, v_out, boff);
    if (out_f) p.st_f64(optr, 0, tof(rv));
    else { SVal iv = ens(rv, false); if (iv.flt) return nullptr; p.st_i64(optr, 0, iv.v); }
    p.emit(MachInst{.op = MachOp::AddI64, .dst = v_i, .lhs = v_i, .rhs = v_1}); p.jmp(l_lp);
    p.mark(l_dn); p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_1});
    p.mark(l_bl); p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(0)});

    auto k = std::make_shared<CachedKeyKernel>();
    k->ver = fn->func_version; k->is_float = out_f; k->prog = std::move(p);
    k->art = fulmen::substrate::compile_mach_program(k->prog, fulmen::substrate::host_arch(), true);
    if (!k->art.ok()) return nullptr;
    k->exec = fulmen::substrate::materialize_executable(k->art, "sort_key_batch");
    return k->exec.valid() ? k : nullptr;
}

int cpython_sort(PyObject* lst, PyObject* key_fn, int rev) {
    PyObject* m = PyObject_GetAttrString(lst, "sort"); if (!m) return -1;
    PyObject* kw = PyDict_New();
    if (key_fn && key_fn != Py_None) PyDict_SetItemString(kw, "key", key_fn);
    if (rev) PyDict_SetItemString(kw, "reverse", Py_True);
    PyObject* t = PyTuple_New(0), *r = PyObject_Call(m, t, kw);
    Py_DECREF(t); Py_DECREF(kw); Py_DECREF(m);
    if (!r) return -1;
    Py_DECREF(r); return 0;
}

} // namespace

int jit_accelerated_list_sort(PyObject* list_obj, PyObject* key_fn, int reverse) {
    if (!PyList_CheckExact(list_obj)) return cpython_sort(list_obj, key_fn, reverse);
    auto* lst = reinterpret_cast<PyListObject*>(list_obj);
    const Py_ssize_t n = Py_SIZE(lst);
    if (n <= 1) return 0;
    if (uint64_t(n) > 0x7FFFFFFFULL) return cpython_sort(list_obj, key_fn, reverse);

    if (!key_fn || key_fn == Py_None || !PyFunction_Check(key_fn)) return cpython_sort(list_obj, key_fn, reverse);
    auto* fn = reinterpret_cast<PyFunctionObject*>(key_fn);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    std::shared_ptr<CachedKeyKernel> k;
    { std::lock_guard<std::mutex> lk(g_mu); auto it = g_cache.find(co); if (it != g_cache.end() && it->second && it->second->ver == fn->func_version) k = it->second; }
    if (!k) {
        k = compile_key_kernel(fn, lst->ob_item[0]);
        if (!k) return cpython_sort(list_obj, key_fn, reverse);
        std::lock_guard<std::mutex> lk(g_mu); g_cache[co] = k;
    }

    PyObject** items = lst->ob_item; Py_ssize_t alloc = lst->allocated;
    lst->ob_item = nullptr; lst->allocated = -1; Py_SET_SIZE(lst, 0);

    struct Scratch { std::unique_ptr<uint64_t[]> k64; std::unique_ptr<uint32_t[]> idx; std::unique_ptr<PyObject*[]> ptr; size_t cap = 0;
        void ensure(size_t c) { if (c > cap) { k64 = std::make_unique_for_overwrite<uint64_t[]>(c); idx = std::make_unique_for_overwrite<uint32_t[]>(c); ptr = std::make_unique_for_overwrite<PyObject*[]>(c); cap = c; } }
    };
    static thread_local Scratch tls;
    const size_t cnt = size_t(n); tls.ensure(cnt);
    bool ok = false;
    auto bfn = k->exec.entry_as<BatchExtractFn>();
    if (k->is_float) {
        auto* kf = reinterpret_cast<double*>(tls.k64.get());
        if (bfn(items, int64_t(n), kf) == 1) ok = fulmen::substrate::hwy_kernels::stable_argsort_f64(kf, tls.idx.get(), cnt, reverse);
    } else {
        auto* ki = reinterpret_cast<int64_t*>(tls.k64.get());
        if (bfn(items, int64_t(n), ki) == 1) { fulmen::substrate::hwy_kernels::stable_argsort_i64(ki, tls.idx.get(), cnt, reverse); ok = true; }
    }
    lst->ob_item = items; lst->allocated = alloc; Py_SET_SIZE(lst, n);
    if (!ok) return cpython_sort(list_obj, key_fn, reverse);
    std::memcpy(tls.ptr.get(), items, cnt * sizeof(PyObject*));
    for (size_t i = 0; i < cnt; ++i) items[i] = tls.ptr[tls.idx[i]];
    return 0;
}

extern "C" PyObject* fulmen_rt_list_sort(PyObject* l, PyObject* k, int64_t r) {
    return jit_accelerated_list_sort(l, k, int(r)) == 0 ? Py_NewRef(Py_None) : nullptr;
}

} // namespace fulmen::pyjit
