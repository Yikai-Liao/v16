// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "watcher_graph_internal.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "analysis.hpp"
#include "entry_stub_table.hpp"
#include "substrate/diag_ledger.hpp"
#include "v16/abi_layout.hpp"
#include "v16/direct_dispatch.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/runtime_stats.hpp"

namespace v16 {

namespace {

using v16::substrate::BailoutReason;
using v16::substrate::TargetArch;

thread_local uint32_t g_tls_compile_depth = 0;
thread_local detail::PendingCompileWatch* g_tls_compile_watch = nullptr;

constexpr size_t MAX_COMPILED_LOG_ENTRIES = 4096u;

struct PendingCompileWatchGuard {
    detail::WatcherGraphImpl* impl = nullptr;
    detail::PendingCompileWatch* prev = nullptr;
    detail::PendingCompileWatch tx{};
    bool registered = false;

    PendingCompileWatchGuard() noexcept : prev(detail::tls_pending_compile_watch()) {
        detail::tls_pending_compile_watch() = &tx;
    }
    void register_locked(detail::WatcherGraphImpl& o) noexcept {
        impl = &o; o.register_pending_watch_locked(&tx); registered = true;
    }

    void unregister_locked() noexcept {
        if (registered && impl) {
            impl->unregister_pending_watch_locked(&tx);
            registered = false;
        }
    }

    ~PendingCompileWatchGuard() noexcept {
        if (registered && impl) {
            std::lock_guard<std::mutex> lk(impl->mu_);
            impl->unregister_pending_watch_locked(&tx);
            registered = false;
        }
        detail::tls_pending_compile_watch() = prev;
    }

    PendingCompileWatchGuard(const PendingCompileWatchGuard&) = delete;
    PendingCompileWatchGuard& operator=(const PendingCompileWatchGuard&) = delete;
};

inline const std::string& trace_compiles_path() noexcept {
    static const std::string PATH = []() {
        const char* tr = std::getenv("V16_TRACE_COMPILES");
        return (tr && tr[0]) ? std::string(tr) : std::string();
    }();
    return PATH;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\'), out.push_back(c);
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

inline PyObject* intern_key_owned(PyObject* nm) noexcept {
    if (!nm || !PyUnicode_CheckExact(nm)) return nullptr;
    PyObject* key = Py_NewRef(nm);
    return PyUnicode_InternInPlace(&key), key;
}

inline bool is_exact_nonbool_long(PyObject* o) noexcept {
    return PyLong_CheckExact(o) && !PyBool_Check(o);
}
inline bool is_exact_float(PyObject* o) noexcept { return PyFloat_CheckExact(o); }

template<typename Pred>
inline bool list_prefix_all(PyObject* arg, Pred&& pred) noexcept {
    if (!PyList_CheckExact(arg)) return false;
    bool ok = true;
    Py_BEGIN_CRITICAL_SECTION(arg);
    for (Py_ssize_t i = 0, lim = std::min<Py_ssize_t>(PyList_GET_SIZE(arg), 64); i < lim && ok; ++i)
        ok = pred(PyList_GET_ITEM(arg, i));
    Py_END_CRITICAL_SECTION();
    return ok;
}

inline bool param_matches_hint(const PyObject* raw_arg, const v16::ParamHint& ph) noexcept {
    if (ph.kind == v16::HintKind::None) return true;
    if (!raw_arg) return false;
    auto* arg = const_cast<PyObject*>(raw_arg);
    if (ph.kind == v16::HintKind::Int64) {
        int ovf = 0;
        return is_exact_nonbool_long(arg) &&
               !((PyLong_AsLongLongAndOverflow(arg, &ovf) == -1 && PyErr_Occurred() &&
                  (PyErr_Clear(), true)) || ovf != 0);
    }
    return ph.kind == v16::HintKind::Float64
             ? (PyFloat_CheckExact(arg) || is_exact_nonbool_long(arg))
         : ph.kind == v16::HintKind::Bool        ? bool(PyBool_Check(arg))
         : ph.kind == v16::HintKind::ListF64     ? list_prefix_all(arg, is_exact_float)
         : ph.kind == v16::HintKind::ListI64     ? list_prefix_all(arg, is_exact_nonbool_long)
         : ph.kind == v16::HintKind::Buffer1DF64 ? (PyObject_CheckBuffer(arg) != 0)
         : ph.kind == v16::HintKind::BytesBuf
             ? bool(PyBytes_CheckExact(arg) || PyByteArray_CheckExact(arg))
             : (ph.cls != nullptr && Py_TYPE(arg) == ph.cls);
}

bool code_has_unhinted_ic_ops(
    PyFunctionObject* fn, PyCodeObject* co, uint64_t trusted_hint_mask) noexcept {
    Py_ssize_t len = 0;
    const v16::core::CoreCodeUnit* bc = (fn && co) ? v16::core::code_units(co, len) : nullptr;
    if (!bc || len <= 0) return false;
    const uint8_t* deopt = v16::core::opcode_deopt_table();
    const uint8_t* caches = v16::core::opcode_caches_table();
    bool has_ic = false;
    for (Py_ssize_t cur = 0, ext = 0; cur < len;) {
        const uint8_t bop = deopt[bc[cur].code];
        if (bop == EXTENDED_ARG) { ext = (ext | bc[cur++].arg) << 8; continue; }
        const Py_ssize_t arg = ext | bc[cur].arg; ext = 0;
        if (bop == LOAD_ATTR || bop == STORE_ATTR || bop == STORE_SUBSCR ||
            (bop == BINARY_OP && arg == 26)) { has_ic = true; break; }
        cur += 1 + caches[bop];
    }
    if (!has_ic) return false;

    const ParamHints hints = extract_param_hints(fn, co, trusted_hint_mask);
    std::array<uint8_t, 256> ltag{}, lseen{};
    for (size_t i = 0; i < hints.size() && i < 256; ++i) {
        const HintKind hk = hints[i].kind;
        ltag[i] = (hk == HintKind::ListF64 || hk == HintKind::ListI64 ||
                   hk == HintKind::Buffer1DF64 || hk == HintKind::BytesBuf) ? 1u
                : (hk == HintKind::ExactClass) ? 2u
                : (hk != HintKind::None)       ? 3u : 0u;
        lseen[i] = 1u;
    }
    uint8_t stk[64]{};
    size_t sp = 0;
    bool unhinted = false;
    auto push_t = [&](uint8_t t) noexcept { if (sp < 64) stk[sp++] = t; };
    auto pop_t = [&]() noexcept -> uint8_t { return sp > 0 ? stk[--sp] : 0u; };
    auto set_loc = [&](int s, uint8_t t) noexcept {
        if (s >= co->co_argcount && s < 256) {
            ltag[size_t(s)] = (lseen[size_t(s)] && ltag[size_t(s)] != t) ? 0u : t;
            lseen[size_t(s)] = 1u;
        }
    };
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == RESUME || b == NOP || b == NOT_TAKEN || b == COPY_FREE_VARS) return true;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
            b == LOAD_FAST_AND_CLEAR) push_t(a < 256 ? ltag[size_t(a)] : 0u);
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW)
            push_t(ltag[size_t((a >> 4) & 0xF)]), push_t(ltag[size_t(a & 0xF)]);
        else if (b == STORE_FAST) set_loc(a, pop_t());
        else if (b == STORE_FAST_STORE_FAST)
            set_loc((a >> 4) & 0xF, pop_t()), set_loc(a & 0xF, pop_t());
        else if (b == STORE_FAST_LOAD_FAST)
            set_loc((a >> 4) & 0xF, pop_t()), push_t(ltag[size_t(a & 0xF)]);
        else if (b == LOAD_GLOBAL) {
            PyObject* gv = (fn->func_globals && PyDict_CheckExact(fn->func_globals) &&
                            co->co_names && (a >> 1) < PyTuple_GET_SIZE(co->co_names))
                ? PyDict_GetItemWithError(fn->func_globals, PyTuple_GET_ITEM(co->co_names, a >> 1))
                : (PyErr_Clear(), nullptr);
            if (!gv) PyErr_Clear();
            push_t((gv && PyType_Check(gv)) ? 4u : 3u);
            if (a & 1) push_t(3u);
        } else if (b == CALL) {
            for (int i = 0; i < a; ++i) (void)pop_t();
            uint8_t c1 = pop_t(), c0 = pop_t();
            push_t((c0 == 4u || c1 == 4u) ? 2u : 0u);
        } else if (b == LOAD_CONST || b == LOAD_SMALL_INT || b == LOAD_COMMON_CONSTANT ||
                   b == PUSH_NULL) push_t(3u);
        else if (b == COPY) push_t((a > 0 && sp >= size_t(a)) ? stk[sp - size_t(a)] : 0u);
        else if (b == SWAP) {
            if (a >= 2 && sp >= size_t(a)) std::swap(stk[sp - 1], stk[sp - size_t(a)]);
        } else if (b == POP_TOP || b == END_FOR) (void)pop_t();
        else if (b == LOAD_ATTR) {
            uint8_t rv = pop_t();
            if (rv != 2u && rv != 3u) return !(unhinted = true);
            push_t(0u); if (a & 1) push_t(3u);
        } else if (b == STORE_ATTR) {
            uint8_t rv = pop_t(); (void)pop_t();
            if (rv != 2u) return !(unhinted = true);
        } else if (b == BINARY_OP) {
            uint8_t rt = pop_t(), lt = pop_t();
            if (a == 26 && lt != 1u && lt != 3u) return !(unhinted = true);
            push_t((a == 26 ? lt == 1u : (lt == 3u && rt == 3u)) ? 3u : 0u);
        } else if (b == STORE_SUBSCR) {
            (void)pop_t(); uint8_t ct = pop_t(); (void)pop_t();
            if (ct != 1u) return !(unhinted = true);
        } else sp = 0;
        return true;
    });
    return unhinted;
}

} // namespace

namespace detail {
namespace {
uint64_t effective_warmup(const WatcherGraphImpl& impl, const FuncBinding& b) noexcept {
    return (b.warmup_override >= 0) ? static_cast<uint64_t>(b.warmup_override) :
                                      impl.config_.warmup;
}
bool unit_matches_fn_env(
    const CompiledPyUnit* u, const PyFunctionObject* fn, const PyObject* co = nullptr
) noexcept {
    return u && u->self_native_fn != nullptr && u->code_obj == (co ? co : fn->func_code)
           && u->compiled_globals == fn->func_globals && u->compiled_builtins == fn->func_builtins;
}
uint64_t record_bailout(
    CompiledPyUnit* u, const PyCodeObject* co, BailoutReason r, const char* msg, uint32_t ln = 0
) noexcept {
    const uint32_t line = ln ? ln : static_cast<uint32_t>(co->co_firstlineno);
    v16::substrate::record_bailout_event(u->code_id, u->qualname, line, r, msg);
    record_tls_bailout();
    return u->hot.bailout_calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
}
void retire_and_reset_slot(
    WatcherGraphImpl& impl, const FuncBinding& b, int slot_idx, bool rewarm, bool unsub
) {
    CodeProfile& p = *b.profile;
    impl.retire_slot_locked(p, slot_idx);
    if (unsub && !p.slots[0].unit && !p.slots[1].unit) impl.unsubscribe_profile_locked(p);
    UnitSlot& s   = p.slots[slot_idx];
    s.invalidated = false;
    s.attempted   = !rewarm;
    if (rewarm) p.calls.store(effective_warmup(impl, b), std::memory_order_relaxed);
    impl.apply_profile_funcs_locked(p);
}
}   // namespace

uint32_t& tls_compile_depth() noexcept { return g_tls_compile_depth; }
PendingCompileWatch*& tls_pending_compile_watch() noexcept { return g_tls_compile_watch; }

std::shared_ptr<CompiledPyUnit> WatcherGraphImpl::compile_and_bind(
    PyFunctionObject* fn, PyCodeObject* co, const PyObject* const* eff_args, Py_ssize_t eff_nargs,
    vectorcallfunc* out_stub_vc) {
    if (out_stub_vc) *out_stub_vc = nullptr;

    // Pin `co` with a strong ref strictly OUTSIDE `CompileLease` so `on_code_deallocated(co)`
    // cannot destroy `CodeProfile*` in `profile_pool_` while `lease` holds `prof_`.
    struct PyRefGuard {
        PyObject* obj = nullptr;
        explicit PyRefGuard(PyObject* o) noexcept : obj(o ? Py_NewRef(o) : nullptr) {}
        ~PyRefGuard() noexcept {
            if (obj) {
                PyObject* saved_exc = PyErr_GetRaisedException();
                Py_DECREF(obj);
                PyErr_SetRaisedException(saved_exc);
            }
        }
        PyRefGuard(const PyRefGuard&) = delete;
        PyRefGuard& operator=(const PyRefGuard&) = delete;
    };
    PyRefGuard co_pin(reinterpret_cast<PyObject*>(co));
    struct PolyTpPins {
        std::vector<PyObject*> refs;
        ~PolyTpPins() noexcept {
            if (!refs.empty()) {
                PyObject* e = PyErr_GetRaisedException();
                for (PyObject* r : refs) Py_DECREF(r);
                PyErr_SetRaisedException(e);
            }
        }
    } poly_pins;
    CompileLease lease;

    bool allow_hints = true, explicit_jit = false;
    int slot_idx = 0;
    CompileProfileView pview{};
    PyObject *globals = fn->func_globals, *builtins = fn->func_builtins;

    PendingCompileWatchGuard tx_guard;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second.profile) return nullptr;
        FuncBinding& b = it->second;
        CodeProfile& p = *b.profile;
        if (p.code != co || !slot_active_locked(b.explicit_jit != 0u)) return nullptr;

        explicit_jit = (b.explicit_jit != 0u);
        slot_idx = explicit_jit ? 1 : 0;
        const bool policy_hints =
            (b.type_hints_override >= 0) ? (b.type_hints_override != 0) : config_.type_hints;
        pview.trusted_hint_mask = policy_hints ? p.trusted_hint_mask : 0ULL;
        if (eff_args && eff_nargs > 0) p.micro_profile.record_call(eff_args, eff_nargs, false);
        pview.param_poly_mask = p.micro_profile.polymorphic_param_mask();
        const size_t n_pm = std::min<size_t>(
            eff_nargs > 0 ? size_t(eff_nargs) : size_t(p.micro_profile.observed_nargs), 16u);
        for (size_t i = 0; i < n_pm; ++i) {
            const auto& pts = p.micro_profile.param_types[i];
            if (pts.count == 1u && eff_args && i < size_t(eff_nargs) && eff_args[i] &&
                pts.type_addrs[0] != reinterpret_cast<uintptr_t>(Py_TYPE(eff_args[i]))) {
                pview.param_poly_mask |= (1ULL << i);
            }
            auto add_pview_tp = [&](PyTypeObject* tp) {
                uint8_t& cnt = pview.param_tp_counts[i];
                if (!tp || cnt >= 6u) return;
                for (uint8_t j = 0; j < cnt; ++j) if (pview.param_tps[i][j] == tp) return;
                pview.param_tps[i][cnt++] = tp;
            };
            for (uint8_t k = 0; k < pts.count; ++k) {
                auto* cand = reinterpret_cast<PyTypeObject*>(pts.type_addrs[k]);
                auto wtit = watched_types_.find(cand);
                PyObject* sr = nullptr;
                if (wtit != watched_types_.end() && PyWeakref_GetRef(wtit->second, &sr) > 0) {
                    poly_pins.refs.push_back(sr);
                    add_pview_tp(reinterpret_cast<PyTypeObject*>(sr));
                } else {
                    PyErr_Clear();
                }
            }
            if (eff_args && i < size_t(eff_nargs) && eff_args[i] &&
                (Py_TYPE(eff_args[i])->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                add_pview_tp(Py_TYPE(eff_args[i]));
            }
        }
        pview.warmup_samples = p.micro_profile.samples_recorded;
        pview.poly_site_count = p.micro_profile.poly_sites.count;
        allow_hints = policy_hints && (p.trusted_hint_mask != 0ULL);

        UnitSlot& s = p.slots[slot_idx];
        if (!s.invalidated && unit_matches_fn_env(s.unit.get(), fn, reinterpret_cast<PyObject*>(co))
            && s.unit->expected_nargs == static_cast<int>(eff_nargs)) {
            apply_binding_vectorcall_locked(fn, b);
            if (out_stub_vc && b.stub_slot != ENTRY_STUB_INVALID) {
                *out_stub_vc = EntryStubTable::instance().stub_fn(b.stub_slot);
            }
            return s.unit;
        }
        const int64_t fuel = compile_fuel_.load(std::memory_order_relaxed);
        if (fuel >= 0 &&
            static_cast<int64_t>(compiled_count_.load(std::memory_order_relaxed)) >= fuel) {
            s.attempted = true;
            apply_profile_funcs_locked(p);
            return nullptr;
        }
        // Acquire single-flight compile lease under `mu_` while `p.code == co` is pinned.
        lease.acquire(&p, slot_idx);
        if (!lease.acquired()) return nullptr;
        tx_guard.register_locked(*this);
    }

    auto fail_compile = [&]() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        tx_guard.unregister_locked();
        if (auto it = code_profiles_.find(co); it != code_profiles_.end() && it->second) {
            it->second->slots[slot_idx].attempted = true;
            apply_profile_funcs_locked(*it->second);
        }
    };
    auto& wg = WatcherGraph::instance();
    if (dict_wid_ < 0 || !globals || !wg.watch_before_read_dict(globals) ||
        (builtins && builtins != globals && PyDict_Check(builtins) &&
         !wg.watch_before_read_dict(builtins))) {
        fail_compile();
        lease.release();
        return nullptr;
    }

    const uint64_t ep = type_epoch_.load(std::memory_order_acquire);
    std::shared_ptr<CompiledPyUnit> unit;
    {
        CompileDepthGuard cg;
        unit = compile_python_function(
            fn, co, const_cast<PyObject* const*>(eff_args), eff_nargs, ep,
            v16::substrate::host_arch(), true, allow_hints, !explicit_jit, &pview);
    }

    if (!unit || !unit->exec_handle.valid() || !unit->self_native_fn) {
        fail_compile();
        lease.release();
        maybe_reclaim_retired_unlocked(false);
        return nullptr;
    }

    unit->compile_watcher_epoch = type_epoch_.load(std::memory_order_acquire);
    unit->is_explicit_jit = explicit_jit;
    unit->hot.expected_nargs = static_cast<int32_t>(unit->expected_nargs);

    // Fail-closed: verify every speculative dict / type dependency is watched!
    bool watchers_ok = true;
    for (PyObject* wd : unit->watched_dicts)
        if (wd && PyDict_CheckExact(wd) && !wg.watch_before_read_dict(wd))
            { watchers_ok = false; break; }
    for (const auto& wdk : unit->watched_dict_keys)
        if (watchers_ok && wdk.dict && PyDict_CheckExact(wdk.dict) &&
            !wg.watch_before_read_dict(wdk.dict)) watchers_ok = false;
    for (PyFunctionObject* wf : unit->watched_funcs)
        if (watchers_ok && wf && !wg.watch_before_read_func(wf)) watchers_ok = false;
    std::vector<PyTypeObject*> unit_types;
    for (PyObject* ref : unit->owned_py_refs) {
        if (!watchers_ok) break;
        if (ref && PyType_Check(ref) &&
            (reinterpret_cast<PyTypeObject*>(ref)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
            auto* tp = reinterpret_cast<PyTypeObject*>(ref);
            if (!wg.watch_before_read_type(tp)) { watchers_ok = false; break; }
            unit_types.push_back(tp);
        }
    }

    // Intern all watched keys OUTSIDE `mu_` (safe Python C-API allocation).
    std::vector<WatchedDictKey> interned_keys;
    if (watchers_ok && !unit->watched_dict_keys.empty()) {
        interned_keys.reserve(unit->watched_dict_keys.size());
        for (const auto& wdk : unit->watched_dict_keys) {
            if (!wdk.dict || !PyDict_CheckExact(wdk.dict)) continue;
            PyObject* ik = wdk.interned_key ? intern_key_owned(wdk.interned_key) : nullptr;
            if (wdk.interned_key && !ik) { watchers_ok = false; break; }
            interned_keys.push_back({wdk.dict, ik, wdk.interned_key ? wdk.expected_val : nullptr});
        }
    }

    const std::string& trace_path = trace_compiles_path();
    const bool trace_enabled = !trace_path.empty();
    const char* fnm = (co->co_filename && PyUnicode_Check(co->co_filename))
                          ? PyUnicode_AsUTF8(co->co_filename) : nullptr;
    const char* safe_fnm = fnm ? fnm : "<unknown>";
    const uint32_t lineno = static_cast<uint32_t>(co->co_firstlineno);

    CompiledLogEntry log_entry{};
    bool unit_stored = false, installed = false;
    vectorcallfunc bound_stub = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const bool tx_dirty = tx_guard.tx.dirty.load(std::memory_order_acquire);
        tx_guard.unregister_locked();

        auto pit = code_profiles_.find(co);
        if (pit == code_profiles_.end() || !pit->second) {
            // Code object concurrently deallocated before install.
        } else {
            CodeProfile& p = *pit->second;
            UnitSlot& s = p.slots[slot_idx];

            // Verify none of the unit's watched dict keys became sticky-Invalidated concurrently.
            bool key_poisoned = false;
            if (watchers_ok && !tx_dirty) {
                for (const auto& ik : interned_keys) {
                    if (!ik.interned_key) continue;
                    if (auto dit = dict_buckets_.find(ik.dict); dit != dict_buckets_.end()) {
                        if (auto kit = dit->second.key_parts.find(ik.interned_key);
                            kit != dit->second.key_parts.end() &&
                            kit->second.state == WatchpointState::Invalidated) {
                            key_poisoned = true;
                            break;
                        }
                    }
                }
            }

            if (!watchers_ok) {
                s.attempted = true;
                apply_profile_funcs_locked(p);
            } else if (tx_dirty || key_poisoned) {
                // Concurrent mutation during Watch-Before-Read window: discard stale unit and retry!
                s.attempted = false;
                s.invalidated = false;
                apply_profile_funcs_locked(p);
            } else {
                const size_t new_bytes = unit_total_code_bytes(*unit);
                const int64_t max_bytes = max_code_bytes_.load(std::memory_order_relaxed);
                const int64_t fuel = compile_fuel_.load(std::memory_order_relaxed);
                if ((max_bytes >= 0 &&
                     total_code_bytes_ + new_bytes > static_cast<size_t>(max_bytes)) ||
                    (fuel >= 0 &&
                     static_cast<int64_t>(compiled_count_.load(std::memory_order_relaxed)) >=
                         fuel)) {
                    s.attempted = true;
                    apply_profile_funcs_locked(p);
                } else {
                    retire_slot_locked(p, slot_idx);
                    auto fit = funcs_.find(fn);
                    if (fit != funcs_.end()) unit->orig_vectorcall = fit->second.orig_vectorcall;
                    s.unit = unit;
                    unit_stored                    = true;
                    s.invalidated = false;
                    s.attempted = true;
                    active_unit_bytes_[unit.get()] = new_bytes;
                    total_code_bytes_ += new_bytes;

                    // Subscribe to fine-grained `(dict, interned_key)` BindingPartitions!
                    for (auto& ik : interned_keys) {
                        DictWatchBucket& bucket = dict_buckets_[ik.dict];
                        if (!ik.interned_key) {
                            if (bucket.wildcard_subs.insert(&p))
                                p.subscribed_dict_keys.push_back({ik.dict, nullptr});
                        } else {
                            auto [kit, created] = bucket.key_parts.try_emplace(ik.interned_key);
                            BindingPartition& part = kit->second;
                            if (created)
                                part.interned_key = std::exchange(ik.interned_key, nullptr);
                            if (created || part.state == WatchpointState::Clear) {
                                part.expected_val = ik.expected_val;
                                part.state = WatchpointState::Watched;
                            } else if (part.expected_val != ik.expected_val) {
                                part.expected_val = nullptr;
                            }
                            if (part.subs.insert(&p))
                                p.subscribed_dict_keys.push_back({ik.dict, part.interned_key});
                        }
                    }

                    // Whole-dict wildcard subscriptions (only for explicitly recorded wildcard dicts).
                    for (PyObject* wd : unit->watched_dicts)
                        if (wd && PyDict_CheckExact(wd) &&
                            dict_buckets_[wd].wildcard_subs.insert(&p))
                            p.subscribed_dict_keys.push_back({wd, nullptr});

                    for (PyTypeObject* tp : unit_types) {
                        TypeWatchBucket& tb = type_buckets_[tp];
                        if (tb.state == WatchpointState::Clear) tb.state = WatchpointState::Watched;
                        if (tb.subs.insert(&p)) p.subscribed_types.insert(tp);
                    }

                    for (PyFunctionObject* wf : unit->watched_funcs) {
                        if (wf) add_func_dependency_locked(p, wf);
                    }

                    const uint64_t seq = compiled_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    const bool record_log = compiled_log_.size() < MAX_COMPILED_LOG_ENTRIES;
                    if (record_log || trace_enabled) {
                        log_entry = {seq,    unit->qualname,        std::string(safe_fnm),
                                     lineno, unit->native_code_bytes, unit->used_type_hints};
                        if (record_log) compiled_log_.push_back(log_entry);
                    }
                    apply_profile_funcs_locked(p);
                    if (fit != funcs_.end() && fit->second.stub_slot != ENTRY_STUB_INVALID) {
                        bound_stub = EntryStubTable::instance().stub_fn(fit->second.stub_slot);
                    }
                    installed = slot_active_locked(explicit_jit) && (bound_stub != nullptr);
                }
            }
        }
    }

    lease.release();

    {
        PyObject* saved_exc = PyErr_GetRaisedException();
        for (auto& ik : interned_keys) Py_XDECREF(ik.interned_key);
        if (!unit_stored) unit.reset();
        PyErr_SetRaisedException(saved_exc);
    }

    if (installed && trace_enabled) {
        if (std::FILE* fp = std::fopen(trace_path.c_str(), "a")) {
            std::fprintf(
                fp,
                "{\"seq\":%llu,\"qualname\":\"%s\",\"filename\":\"%s\",\"lineno\":%u,"
                "\"code_bytes\":%zu,\"used_type_hints\":%s}\n",
                static_cast<unsigned long long>(log_entry.seq),
                json_escape(log_entry.qualname).c_str(), json_escape(log_entry.filename).c_str(),
                log_entry.lineno, log_entry.code_bytes, log_entry.used_hints ? "true" : "false");
            std::fflush(fp);
            std::fclose(fp);
        }
    }

    maybe_reclaim_retired_unlocked(false);
    if (installed && out_stub_vc) *out_stub_vc = bound_stub;
    return installed ? unit : nullptr;
}

PyObject* WatcherGraphImpl::handle_warmup(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);

    vectorcallfunc orig_vc = nullptr, ready_stub = nullptr;
    bool active = false, has_loop = false, is_stdlib = false;
    bool explicit_jit = false, distrust_hints = false, attempted = false;
    uint64_t trusted_mask = 0ULL, eff_warmup = 8u, call_no = 0u;
    const bool in_compile = (g_tls_compile_depth > 0u);
    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const auto* eff_a = in_compile ? nullptr
        : resolve_vectorcall_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second.orig_vectorcall || !it->second.profile) {
            return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
        }
        FuncBinding& b = it->second;
        CodeProfile& p = *b.profile;
        orig_vc = b.orig_vectorcall;
        explicit_jit = (b.explicit_jit != 0u);
        active = slot_active_locked(explicit_jit);
        if (!active) {
            apply_binding_vectorcall_locked(fn, b);
        } else {
            const UnitSlot& s = p.slots[explicit_jit ? 1 : 0];
            if (!s.invalidated && unit_matches_fn_env(s.unit.get(), fn)) {
                apply_binding_vectorcall_locked(fn, b);
                if (b.stub_slot != ENTRY_STUB_INVALID) {
                    ready_stub = EntryStubTable::instance().stub_fn(b.stub_slot);
                }
            } else {
                has_loop = p.has_loop;
                is_stdlib = p.is_stdlib;
                const bool policy_hints =
                    (b.type_hints_override >= 0) ? (b.type_hints_override != 0) : config_.type_hints;
                trusted_mask = policy_hints ? p.trusted_hint_mask : 0ULL;
                distrust_hints = (trusted_mask == 0ULL);
                attempted = s.attempted;
                eff_warmup = effective_warmup(*this, b);
                if (!in_compile) {
                    call_no = p.calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    p.micro_profile.record_call(eff_a, eff_n, false);
                }
            }
        }
    }

    if (!active || in_compile) return orig_vc(callable, args, nargsf, kwnames);
    if (ready_stub) return ready_stub(callable, args, nargsf, kwnames);
    if (!eff_a) return orig_vc(callable, args, nargsf, kwnames);
    if (!is_stdlib && call_no <= WARMUP_PROFILE_SAMPLES) {
        for (Py_ssize_t i = 0; i < std::min<Py_ssize_t>(eff_n, 16); ++i) {
            if (eff_a[i] && (Py_TYPE(eff_a[i])->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                (void)ensure_heap_type_tracked(Py_TYPE(eff_a[i]));
            }
        }
    }

    const bool cold_start_loop =
        has_loop && call_no <= 1u && !distrust_hints && !is_stdlib &&
        function_has_annotations(fn) && !code_has_unhinted_ic_ops(fn, co, trusted_mask);
    const uint64_t thr = cold_start_loop
                             ? 0ULL
                             : ((is_stdlib && !explicit_jit)
                                    ? 64ULL
                                    : (has_loop ? 1ULL : (eff_warmup > 0u ? eff_warmup : 1ULL)));
    if (call_no <= thr) return orig_vc(callable, args, nargsf, kwnames);

    if (!attempted) {
        vectorcallfunc stub_vc = nullptr;
        if (auto compiled = compile_and_bind(fn, co, eff_a, eff_n, &stub_vc);
            compiled && stub_vc != nullptr) {
            return stub_vc(callable, args, nargsf, kwnames);
        }
    }
    return orig_vc(callable, args, nargsf, kwnames);
}

PyObject* WatcherGraphImpl::handle_invalidated(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    vectorcallfunc orig_vc = nullptr;
    bool should_rewarm = false;
    std::shared_ptr<CompiledPyUnit> old_unit;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = funcs_.find(fn);
        if (it == funcs_.end() || !it->second.orig_vectorcall || !it->second.profile) {
            return PyVectorcall_Function(callable)(callable, args, nargsf, kwnames);
        }
        FuncBinding& b = it->second;
        CodeProfile& p = *b.profile;
        orig_vc = b.orig_vectorcall;
        const bool is_explicit = (b.explicit_jit != 0u);
        if (!slot_active_locked(is_explicit)) {
            apply_binding_vectorcall_locked(fn, b);
            return orig_vc(callable, args, nargsf, kwnames);
        }
        const int slot_idx = is_explicit ? 1 : 0;
        old_unit           = p.slots[slot_idx].unit;
        should_rewarm      = (++p.watcher_recompiles <= 2u);
        retire_and_reset_slot(*this, b, slot_idx, should_rewarm, true);
    }

    if (old_unit) {
        record_bailout(
            old_unit.get(), co, BailoutReason::WatcherInvalidated, "globals_or_type_mutated"
        );
        old_unit.reset();
    }
    maybe_reclaim_retired_unlocked(false);
    return should_rewarm ? handle_warmup(callable, args, nargsf, kwnames)
                         : orig_vc(callable, args, nargsf, kwnames);
}

PyObject* WatcherGraphImpl::handle_slow_dispatch(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
    CompiledPyUnit* unit) {
    ActiveJitCallGuard call_guard;
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);

    const bool code_mismatch = (unit != nullptr && fn->func_code != unit->code_obj);
    if (!unit || !unit->is_valid() || code_mismatch) {
        vectorcallfunc orig_vc = nullptr;
        bool active = false, was_inv = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = funcs_.find(fn);
                it != funcs_.end() && it->second.orig_vectorcall && it->second.profile) {
                FuncBinding& b = it->second;
                orig_vc = b.orig_vectorcall;
                if (!code_mismatch) {
                    const bool is_exp = (b.explicit_jit != 0u);
                    active = slot_active_locked(is_exp);
                    was_inv = b.profile->slots[is_exp ? 1 : 0].invalidated;
                    if (!active) apply_binding_vectorcall_locked(fn, b);
                }
            }
        }
        if (!orig_vc) {
            vectorcallfunc cur_vc = PyVectorcall_Function(callable);
            return (cur_vc && !EntryStubTable::instance().is_stub_address(cur_vc))
                ? cur_vc(callable, args, nargsf, kwnames)
                : PyObject_Vectorcall(callable, args, nargsf, kwnames);
        }
        return (!code_mismatch && active && was_inv)
            ? handle_invalidated(callable, args, nargsf, kwnames)
            : orig_vc(callable, args, nargsf, kwnames);
    }

    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a =
        resolve_vectorcall_args(fn, co, args, PyVectorcall_NARGS(nargsf), kwnames, buf, eff_n);
    if (!eff_a || eff_n != unit->expected_nargs || !unit_matches_fn_env(unit, fn)) {
        record_bailout(unit, co, BailoutReason::KeywordOrVarargsFallback, "kwargs_or_arity");
        vectorcallfunc orig_vc = WatcherGraph::instance().lookup_orig_vectorcall(fn);
        return orig_vc ? orig_vc(callable, args, nargsf, kwnames) : nullptr;
    }

    int64_t bcode = 0;
    PyObject* res = reinterpret_cast<JitNativeEntryFn>(unit->self_native_fn)(
        const_cast<PyObject* const*>(eff_a), int64_t(eff_n), callable, &bcode);
    if (__builtin_expect(res != nullptr, 1)) {
        record_unit_call_pinned(unit);
        return res;
    }
    return (bcode == 0)
               ? nullptr
               : handle_bailout_common(fn, co, args, nargsf, kwnames, eff_a, eff_n, unit, bcode);
}

PyObject* WatcherGraphImpl::handle_bailout_common(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* orig_args, size_t orig_nargsf,
    PyObject* orig_kwnames, const PyObject* const* eff_a, Py_ssize_t eff_n, CompiledPyUnit* unit,
    int64_t bcode) {
    const auto reason = static_cast<BailoutReason>(bcode & 0xFF);
    const uint32_t raw_line = static_cast<uint32_t>((static_cast<uint64_t>(bcode) >> 8u) & 0xFFFFFFULL);
    const uint32_t bline = raw_line ? raw_line : static_cast<uint32_t>(co->co_firstlineno);
    const int32_t bail_param_idx =
        static_cast<int32_t>((static_cast<uint64_t>(bcode) >> 32u) & 0xFFULL) - 1;
    const char* obs_tp =
        (eff_n > 0 && eff_a && eff_a[0]) ? Py_TYPE(eff_a[0])->tp_name : "scalar_ovf";
    const uint64_t nb = record_bailout(unit, co, reason, obs_tp, bline);
    PyErr_Clear();

    // Compute exact per-parameter PEP 649 hint mismatches OUTSIDE `mu_` (may inspect Python objs).
    uint64_t failed_hint_mask = 0ULL;
    if (reason == BailoutReason::TypeGuardMismatch && unit->used_type_hints &&
        unit->hinted_param_mask != 0ULL && eff_a && eff_n > 0) {
        const size_t lim = std::min<size_t>(
            static_cast<size_t>(eff_n), std::min<size_t>(unit->compiled_param_hints.size(), PROFILE_MAX_PARAMS));
        for (size_t i = 0; i < lim; ++i) {
            if (((unit->hinted_param_mask >> i) & 1ULL) == 0ULL) continue;
            if (!param_matches_hint(eff_a[i], unit->compiled_param_hints[i])) {
                failed_hint_mask |= (1ULL << i);
            }
        }
    }

    vectorcallfunc orig_vc = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = funcs_.find(fn); it != funcs_.end()) {
            FuncBinding& b = it->second;
            orig_vc = b.orig_vectorcall;
            if (CodeProfile* p = b.profile) {
                const int slot_idx = b.explicit_jit ? 1 : 0;

                // Populate PolySiteTable & micro_profile on TypeGuardMismatch bailouts.
                if (reason == BailoutReason::TypeGuardMismatch && eff_a && eff_n > 0) {
                    const uint64_t prev_poly = p->micro_profile.polymorphic_param_mask();
                    p->micro_profile.record_call(eff_a, eff_n, /*force=*/true);
                    const uint64_t now_poly = p->micro_profile.polymorphic_param_mask();
                    const uint64_t record_mask = (now_poly ^ prev_poly) | failed_hint_mask |
                                                 ((bail_param_idx >= 0 && bail_param_idx < 16)
                                                      ? (1ULL << static_cast<unsigned>(bail_param_idx))
                                                      : 0ULL);
                    const size_t nlim = std::min<size_t>(static_cast<size_t>(eff_n), PROFILE_MAX_PARAMS);
                    for (size_t i = 0; i < nlim; ++i) {
                        if (eff_a[i] && (((record_mask >> i) & 1ULL) != 0ULL || (i == 0 && record_mask == 0ULL))) {
                            p->micro_profile.poly_sites.record_site(
                                bline + static_cast<uint32_t>(i), static_cast<uint8_t>(i), Py_TYPE(eff_a[i]));
                        }
                    }
                }

                // Luau per-parameter `trusted_hint_mask`: clear ONLY bit `i` for failing param `i`!
                bool trigger_hint_recompile = false;
                if (reason == BailoutReason::TypeGuardMismatch && unit->used_type_hints &&
                    p->trusted_hint_mask != 0ULL) {
                    const uint64_t active_fails = failed_hint_mask & p->trusted_hint_mask;
                    const uint64_t idx_fail =
                        (bail_param_idx >= 0 &&
                         bail_param_idx < static_cast<int32_t>(PROFILE_MAX_PARAMS))
                            ? ((1ULL << static_cast<unsigned>(bail_param_idx)) &
                               p->trusted_hint_mask)
                            : 0ULL;
                    const uint64_t strike_m = active_fails ? active_fails : idx_fail;
                    if (strike_m != 0ULL) {
                        for (size_t i = 0; i < PROFILE_MAX_PARAMS; ++i) {
                            if (((strike_m >> i) & 1ULL) != 0ULL &&
                                ++p->param_hint_strikes[i] > 3u) {
                                p->trusted_hint_mask &= ~(1ULL << i);
                                trigger_hint_recompile = true;
                            }
                        }
                    } else if (++p->fallback_hint_strikes > 3u) {
                        p->trusted_hint_mask = 0ULL;
                        trigger_hint_recompile = true;
                    }
                }

                if (trigger_hint_recompile) {
                    retire_and_reset_slot(*this, b, slot_idx, true, false);
                } else if (nb >= 16u && nb * 8u >= unit->total_native_calls()) {
                    const bool poly_rewarm = reason == BailoutReason::TypeGuardMismatch
                                             && p->micro_profile.polymorphic_param_mask() != 0ULL
                                             && p->poly_recompiles < 1u;
                    if (poly_rewarm) ++p->poly_recompiles;
                    retire_and_reset_slot(*this, b, slot_idx, poly_rewarm, !poly_rewarm);
                }
            }
        }
    }
    maybe_reclaim_retired_unlocked(false);
    return orig_vc
               ? orig_vc(reinterpret_cast<PyObject*>(fn), orig_args, orig_nargsf, orig_kwnames)
               : nullptr;
}

} // namespace detail

extern "C" {

PyObject* v16_warmup_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    return detail::watcher_graph_impl_ptr()->handle_warmup(callable, args, nargsf, kwnames);
}

PyObject* v16_invalidated_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    return detail::watcher_graph_impl_ptr()->handle_invalidated(callable, args, nargsf, kwnames);
}

PyObject* v16_vc_slow_dispatch(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, void* unit_raw) {
    return detail::watcher_graph_impl_ptr()->handle_slow_dispatch(
        callable, args, nargsf, kwnames, static_cast<CompiledPyUnit*>(unit_raw));
}

PyObject* v16_vc_slow_return(
    PyObject* callable, PyObject* const* args, void* unit_raw, int64_t bcode) {
    if (bcode == 0) return nullptr;
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    auto* unit = static_cast<CompiledPyUnit*>(unit_raw);
    const Py_ssize_t eff_n = unit ? static_cast<Py_ssize_t>(unit->expected_nargs) : 0;
    return detail::watcher_graph_impl_ptr()->handle_bailout_common(
        fn, co, args, static_cast<size_t>(eff_n), nullptr, args, eff_n, unit, bcode);
}

} // extern "C"

VerifyToken WatcherGraph::begin_verify_function(PyFunctionObject* fn) {
    VerifyToken tok{};
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return tok;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (auto it = impl_->funcs_.find(fn); it != impl_->funcs_.end()) {
            const detail::FuncBinding& b = it->second;
            tok = {true, b.explicit_jit != 0u, static_cast<int64_t>(b.warmup_override),
                   b.type_hints_override};
        }
    }
    impl_->register_function(
        fn, InstrumentOptions{1, tok.existed ? tok.prev_type_hints : int8_t(-1), true});
    return tok;
}

void WatcherGraph::end_verify_function(PyFunctionObject* fn, const VerifyToken& token) noexcept {
    if (!fn) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        if (auto it = impl_->funcs_.find(fn); it != impl_->funcs_.end()) {
            detail::FuncBinding& b = it->second;
            detail::CodeProfile* prof = b.profile;
            if (!token.existed) {
                const uint32_t sid = b.stub_slot;
                if (b.orig_vectorcall)
                    store_fn_vectorcall(fn, b.orig_vectorcall, abi::FUNC_VERSION_UNSET_VAL);
                if (prof) prof->live_funcs.erase(fn);
                impl_->funcs_.erase(it);
                if (sid != ENTRY_STUB_INVALID) impl_->queue_stub_slot_retire_locked(sid);
            } else {
                b.explicit_jit = token.was_explicit ? 1u : 0u;
                b.warmup_override = (token.prev_warmup >= 0)
                    ? static_cast<int32_t>(std::min<int64_t>(token.prev_warmup, INT32_MAX)) : -1;
                b.type_hints_override = token.prev_type_hints;
            }
            if (prof && !token.was_explicit) {
                bool any_explicit = false;
                prof->live_funcs.for_each([&](PyFunctionObject* lf) {
                    if (!any_explicit)
                        if (auto fit = impl_->funcs_.find(lf);
                            fit != impl_->funcs_.end() && fit->second.explicit_jit != 0u)
                            any_explicit = true;
                });
                if (!any_explicit) {
                    impl_->retire_slot_locked(*prof, 1);
                    prof->slots[1].attempted = prof->slots[1].invalidated = false;
                    if (!prof->slots[0].unit) impl_->unsubscribe_profile_locked(*prof);
                }
                impl_->sync_profile_valid_flags_locked(*prof);
            }
            if (token.existed) impl_->apply_binding_vectorcall_locked(fn, it->second);
        }
    }
    impl_->maybe_reclaim_retired_unlocked(false);
}

InspectSnapshot WatcherGraph::inspect_function(PyFunctionObject* fn) {
    InspectSnapshot snap{};
    if (!fn) return snap;
    impl_->maybe_reclaim_retired_unlocked(false);
    {
        std::lock_guard<std::mutex> lk(impl_->mu_);
        detail::CodeProfile* prof = nullptr;
        bool explicit_jit = false;
        uint32_t stub_slot = ENTRY_STUB_INVALID;
        if (auto fit = impl_->funcs_.find(fn); fit != impl_->funcs_.end()) {
            snap.found = true;
            explicit_jit = (fit->second.explicit_jit != 0u);
            snap.explicit_jit = explicit_jit;
            prof = fit->second.profile;
            stub_slot = fit->second.stub_slot;
        } else if (fn->func_code && PyCode_Check(fn->func_code)) {
            if (auto pit = impl_->code_profiles_.find(reinterpret_cast<PyCodeObject*>(fn->func_code));
                pit != impl_->code_profiles_.end()) {
                prof = pit->second;
            }
        }
        if (!prof) return snap;

        snap.warmup_calls = prof->calls.load(std::memory_order_relaxed);
        snap.watched_dicts_count = prof->subscribed_dict_keys.size();
        snap.watched_types_count = prof->subscribed_types.size();
        snap.trusted_hint_mask = prof->trusted_hint_mask;
        snap.param_poly_mask = prof->micro_profile.polymorphic_param_mask();
        snap.warmup_profile_samples = prof->micro_profile.samples_recorded;
        snap.poly_site_count = prof->micro_profile.poly_sites.count;
        const int pref = explicit_jit ? 1 : 0;
        const detail::UnitSlot& s = prof->slots[pref].unit ? prof->slots[pref] : prof->slots[1 - pref];
        snap.invalidated = s.invalidated;
        snap.unit = s.unit;
        if (s.unit && s.unit->exec_handle.valid()) {
            snap.compiled = true;
            snap.vectorcall_thunk_bytes = s.unit->vectorcall_code_bytes;
            snap.vectorcall_bound =
                (stub_slot != ENTRY_STUB_INVALID &&
                 EntryStubTable::instance().load_slot(stub_slot) == s.unit.get() &&
                 load_fn_vectorcall(fn) == EntryStubTable::instance().stub_fn(stub_slot));
            snap.active = s.unit->is_valid() && snap.vectorcall_bound;
        }
    }
    return snap;
}

std::shared_ptr<CompiledPyUnit> WatcherGraph::compile_dry_run(
    PyFunctionObject* fn, PyObject* const* args, Py_ssize_t nargs, TargetArch arch,
    bool allow_type_hints) {
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyObject* buf[16];
    Py_ssize_t eff_n = 0;
    const PyObject* const* eff_a =
        resolve_vectorcall_args(fn, co, args, nargs, nullptr, buf, eff_n);
    const uint64_t ep = impl_->type_epoch_.load(std::memory_order_acquire);
    detail::CompileDepthGuard cg;
    return compile_python_function(
        fn, co,
        eff_a ? const_cast<PyObject* const*>(eff_a) : const_cast<PyObject* const*>(args),
        eff_a ? eff_n : nargs, ep, arch, false, allow_type_hints, false);
}

bool WatcherGraph::query_direct_callee(
    PyFunctionObject* fn, int32_t total_args, JitNativeEntryFn& out_entry,
    std::shared_ptr<CompiledPyUnit>& out_unit, int32_t& out_state,
    vectorcallfunc* out_orig_vc) noexcept {
    out_state = 0;
    if (out_orig_vc) *out_orig_vc = nullptr;
    if (!fn || !fn->func_code || !PyCode_Check(fn->func_code)) return out_state = -2, false;
    std::lock_guard<std::mutex> lk(impl_->mu_);
    auto it = impl_->funcs_.find(fn);
    if (it == impl_->funcs_.end() || !it->second.profile) {
        if (!impl_->slot_active_locked(false)) out_state = -2;
        return false;
    }
    const detail::FuncBinding& b = it->second;
    const bool is_exp = (b.explicit_jit != 0u);
    if (!impl_->slot_active_locked(is_exp)) return out_state = -2, false;
    const detail::UnitSlot& s = b.profile->slots[is_exp ? 1 : 0];
    if (!s.attempted) return false;
    if (!s.unit || !s.unit->is_valid() || s.unit->expected_nargs != total_args ||
        !detail::unit_matches_fn_env(s.unit.get(), fn)) return out_state = -2, false;
    out_entry = reinterpret_cast<JitNativeEntryFn>(s.unit->self_native_fn);
    out_unit = s.unit;
    if (out_orig_vc) *out_orig_vc = b.orig_vectorcall;
    return out_state = 1, true;
}

vectorcallfunc WatcherGraph::lookup_orig_vectorcall(PyFunctionObject* fn) const noexcept {
    if (!fn) return nullptr;
    std::lock_guard<std::mutex> lk(impl_->mu_);
    auto it = impl_->funcs_.find(fn);
    return (it != impl_->funcs_.end()) ? it->second.orig_vectorcall : nullptr;
}

uint64_t current_type_watcher_epoch() noexcept {
    return WatcherGraph::instance().type_watcher_epoch();
}

bool query_direct_jit_callee(
    PyFunctionObject* fn, int32_t total_args, JitNativeEntryFn& out_entry,
    std::shared_ptr<CompiledPyUnit>& out_unit, int32_t& out_state,
    vectorcallfunc* out_orig_vc) noexcept {
    return WatcherGraph::instance().query_direct_callee(
        fn, total_args, out_entry, out_unit, out_state, out_orig_vc);
}

PyObject* call_orig_vectorcall(
    PyFunctionObject* fn, PyObject* const* args, size_t nargsf, PyObject* kwnames) noexcept {
    if (!fn) return nullptr;
    vectorcallfunc vc = WatcherGraph::instance().lookup_orig_vectorcall(fn);
    if (!vc) vc = load_fn_vectorcall(fn);
    return vc ? vc(reinterpret_cast<PyObject*>(fn), args, nargsf, kwnames)
              : PyObject_Vectorcall(reinterpret_cast<PyObject*>(fn), args, nargsf, kwnames);
}

} // namespace v16
