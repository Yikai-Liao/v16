#pragma once

// ============================================================================
// Pass 3 Core State: Bytecode Liveness, Canonical Homes & Value Lowering
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>
#include <utility>

#include "py_runtime.hpp"
#include "ssa_values.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/mach_ir.hpp"
#include "v16/abi_layout.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/watcher_graph.hpp"

namespace v16::detail {

enum class HomeKind : uint8_t {
    None = 0, Int64, Float64, Bool, GuardedInt64, GuardedFloat64, BorrowedObj, PySlot
};

struct LocalHome {
    HomeKind kind = HomeKind::None;
    uint16_t vreg = kInvalidVReg; // For Int64 / Float64 / Bool / BorrowedObj
    int pyslot = -1;              // For PySlot
    bool proven_list_f64 = false;
    I64Bound i64_bound = I64Bound::Unknown;
    PyObject* known_const = nullptr;
    PyTypeObject* exact_tp = nullptr;
    PyTypeObject* elem_tp = nullptr;
    PyObject* sample_inst = nullptr;
    ValType elem_vt = ValType::Unknown;
    uint8_t poly_id = 0;
    uint8_t elem_poly_id = 0;
};

inline constexpr int MAX_JIT_LOCALS = 256;

struct LocalMask {
    std::array<uint64_t, 4> w{};

    void set(int s) noexcept {
        if (s >= 0 && s < MAX_JIT_LOCALS) w[size_t(s) >> 6] |= (1ULL << (s & 63));
    }
    [[nodiscard]] bool test(int s) const noexcept {
        return s >= 0 && s < MAX_JIT_LOCALS && ((w[size_t(s) >> 6] >> (s & 63)) & 1ULL) != 0;
    }
    void or_with(const LocalMask& o) noexcept {
        for (size_t i = 0; i < 4; ++i) w[i] |= o.w[i];
    }
    [[nodiscard]] static LocalMask step_in(
        const LocalMask& u, const LocalMask& out, const LocalMask& d) noexcept {
        return {{u.w[0] | (out.w[0] & ~d.w[0]), u.w[1] | (out.w[1] & ~d.w[1]),
                 u.w[2] | (out.w[2] & ~d.w[2]), u.w[3] | (out.w[3] & ~d.w[3])}};
    }
    bool operator==(const LocalMask&) const noexcept = default;
};

inline constexpr uint8_t kPcFlagJoin = 1u << 0;
inline constexpr uint8_t kPcFlagLoopHeader = 1u << 1;

struct BytecodeCfg {
    uint64_t all_defs = 0;
    LocalMask all_defs_mask{};
    bool has_loop = false;
    ArenaVec<uint64_t> live_in64;
    ArenaVec<LocalMask> live_in;
    ArenaVec<uint8_t> pc_flags;

    explicit BytecodeCfg(CompileArena& arena) noexcept
        : live_in64(arena), live_in(arena), pc_flags(arena) {}

    void set_all_defs(const LocalMask& m) noexcept { all_defs_mask = m; all_defs = m.w[0]; }

    [[nodiscard]] bool is_join(Py_ssize_t pc) const noexcept {
        return pc >= 0 && size_t(pc) < pc_flags.size() &&
               (pc_flags[size_t(pc)] & kPcFlagJoin) != 0;
    }
    [[nodiscard]] bool is_loop_header(Py_ssize_t pc) const noexcept {
        return pc >= 0 && size_t(pc) < pc_flags.size() &&
               (pc_flags[size_t(pc)] & kPcFlagLoopHeader) != 0;
    }
    [[nodiscard]] uint64_t live_at(Py_ssize_t pc) const noexcept {
        if (pc < 0) return 0ULL;
        if (size_t(pc) < live_in64.size()) return live_in64[size_t(pc)];
        return (size_t(pc) < live_in.size()) ? live_in[size_t(pc)].w[0] : 0ULL;
    }
    [[nodiscard]] bool is_live(Py_ssize_t pc, int slot) const noexcept {
        if (pc < 0 || slot < 0) return false;
        if (size_t(pc) < live_in64.size())
            return slot < 64 && ((live_in64[size_t(pc)] >> slot) & 1ULL) != 0;
        return size_t(pc) < live_in.size() && live_in[size_t(pc)].test(slot);
    }
    void or_live_into(Py_ssize_t pc, LocalMask& dst) const noexcept {
        if (pc < 0) return;
        if (size_t(pc) < live_in64.size()) dst.w[0] |= live_in64[size_t(pc)];
        else if (size_t(pc) < live_in.size()) dst.or_with(live_in[size_t(pc)]);
    }
    [[nodiscard]] bool is_def(int slot) const noexcept {
        return (slot >= 0 && slot < 64) ? (((all_defs >> slot) & 1ULL) != 0)
                                        : all_defs_mask.test(slot);
    }
};

inline BytecodeCfg analyze_bytecode_cfg(CompileArena& arena, PyCodeObject* co) noexcept {
    BytecodeCfg cfg(arena);
    const Py_ssize_t len = Py_SIZE(co);
    const bool small = (co->co_nlocalsplus <= 64);
    struct Node {
        Py_ssize_t pc = 0;
        uint64_t u0 = 0, d0 = 0;
        std::array<Py_ssize_t, 2> succ{-1, -1};
    };
    ArenaVec<Node> nodes(arena);
    ArenaVec<LocalMask> wide_u(arena), wide_d(arena);
    ArenaVec<int32_t> pc2idx(arena);
    ArenaVec<uint16_t> pred_cnt(arena);
    const bool live_ok = small ? cfg.live_in64.resize_zeroed(size_t(len))
                               : cfg.live_in.resize_zeroed(size_t(len));
    if (len <= 0 || !live_ok || !cfg.pc_flags.resize_zeroed(size_t(len)) ||
        !nodes.reserve(size_t(len)) || !pc2idx.resize(size_t(len), int32_t(-1)) ||
        !pred_cnt.resize_zeroed(size_t(len)) ||
        (!small && (!wide_u.reserve(size_t(len)) || !wide_d.reserve(size_t(len)))))
        return cfg;
    auto mark_flag = [&](Py_ssize_t pc, uint8_t fl) noexcept {
        if (pc >= 0 && pc < len) cfg.pc_flags[size_t(pc)] |= fl;
    };

    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        const Py_ssize_t pc = ins.pc, npc = ins.npc;
        Node nd{pc};
        LocalMask um{}, dm{};
        auto su = [&](int s) noexcept {
            if (unsigned(s) < 64u) nd.u0 |= (1ULL << s);
            if (!small) um.set(s);
        };
        auto sd = [&](int s) noexcept {
            if (unsigned(s) < 64u) nd.d0 |= (1ULL << s);
            if (!small) dm.set(s);
        };
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
            b == LOAD_FAST_AND_CLEAR) {
            su(a);
            if (b == LOAD_FAST_AND_CLEAR) sd(a);
        } else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            su((a >> 4) & 0xF); su(a & 0xF);
        } else if (b == STORE_FAST || b == DELETE_FAST) sd(a);
        else if (b == STORE_FAST_STORE_FAST) {
            sd((a >> 4) & 0xF); sd(a & 0xF);
        } else if (b == STORE_FAST_LOAD_FAST) {
            sd((a >> 4) & 0xF);
            if ((a & 0xF) != ((a >> 4) & 0xF)) su(a & 0xF);
        }

        if (b == JUMP_FORWARD) { nd.succ[0] = npc + a; mark_flag(npc + a, kPcFlagJoin); }
        else if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            nd.succ[0] = npc - a;
            mark_flag(npc - a, kPcFlagJoin | kPcFlagLoopHeader);
            cfg.has_loop = true;
        } else if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE ||
                   b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE || b == FOR_ITER) {
            nd.succ = {npc, npc + a}; mark_flag(npc + a, kPcFlagJoin);
        } else if (b != RETURN_VALUE && b != RAISE_VARARGS && b != RERAISE && npc < len) {
            nd.succ[0] = npc;
        }
        for (Py_ssize_t s : nd.succ)
            if (s >= 0 && s < len && pred_cnt[size_t(s)] < 0xFFFFu) ++pred_cnt[size_t(s)];
        cfg.all_defs |= nd.d0;
        if (!small) cfg.all_defs_mask.or_with(dm);
        if (pc >= 0 && pc < len) pc2idx[size_t(pc)] = int32_t(nodes.size());
        return (small || (wide_u.push_back(um) && wide_d.push_back(dm))) && nodes.push_back(nd);
    });
    if (small) cfg.all_defs_mask.w[0] = cfg.all_defs;
    else cfg.all_defs = cfg.all_defs_mask.w[0];
    if (arena.oom()) return cfg;
    for (Py_ssize_t pc = 0; pc < len; ++pc)
        if (pred_cnt[size_t(pc)] > 1) cfg.pc_flags[size_t(pc)] |= kPcFlagJoin;
    if (small) {
        ArenaVec<uint64_t> lin0(arena);
        if (!lin0.resize_zeroed(nodes.size())) return cfg;
        for (bool chg = true; chg;) {
            chg = false;
            for (size_t i = nodes.size(); i-- > 0;) {
                uint64_t out0 = 0;
                for (Py_ssize_t s : nodes[i].succ)
                    if (s >= 0 && s < len && pc2idx[size_t(s)] >= 0)
                        out0 |= lin0[size_t(pc2idx[size_t(s)])];
                const uint64_t nin0 = nodes[i].u0 | (out0 & ~nodes[i].d0);
                if (nin0 != lin0[i]) lin0[i] = nin0, chg = true;
            }
        }
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].pc >= 0 && nodes[i].pc < len) cfg.live_in64[size_t(nodes[i].pc)] = lin0[i];
    } else {
        ArenaVec<LocalMask> lin(arena);
        if (!lin.resize_zeroed(nodes.size())) return cfg;
        for (bool chg = true; chg;) {
            chg = false;
            for (size_t i = nodes.size(); i-- > 0;) {
                LocalMask out{};
                for (Py_ssize_t s : nodes[i].succ)
                    if (s >= 0 && s < len && pc2idx[size_t(s)] >= 0)
                        out.or_with(lin[size_t(pc2idx[size_t(s)])]);
                const LocalMask nin = LocalMask::step_in(wide_u[i], out, wide_d[i]);
                if (nin != lin[i]) lin[i] = nin, chg = true;
            }
        }
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].pc >= 0 && nodes[i].pc < len) cfg.live_in[size_t(nodes[i].pc)] = lin[i];
    }
    return cfg;
}

inline ArenaVec<LocalHome> infer_all_local_homes(
    CompileArena& arena,
    PyFunctionObject* fn, PyCodeObject* co,
    std::span<const LocalHome> param_homes,
    const ArenaHashMap<std::string_view, ValType>* attr_scalar_map = nullptr,
    const ArenaHashMap<std::string_view, BVal>* hoisted_self = nullptr,
    int root_self_slot = 0) noexcept {
    const int nloc = co->co_nlocalsplus;
    ArenaVec<LocalHome> out_h(arena);
    ArenaVec<uint8_t> force_ps(arena);
    if (nloc <= 0 || !out_h.resize(size_t(nloc), LocalHome{}) ||
        !force_ps.resize_zeroed(size_t(nloc))) return out_h;
    for (size_t i = 0; i < param_homes.size() && i < size_t(nloc); ++i) out_h[i] = param_homes[i];

    bool frame_can_drop_heap_refs = false;
    ArenaVec<rt::DecodedBc> dec(arena);
    (void)dec.reserve(size_t(Py_SIZE(co)));
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        if ((b == LOAD_FAST_CHECK || b == LOAD_FAST_AND_CLEAR || b == DELETE_FAST) &&
            a >= 0 && a < nloc) {
            force_ps[size_t(a)] = 1;
        }
        if (b == CALL || b == CALL_KW || b == STORE_ATTR || b == DELETE_ATTR ||
            b == STORE_SUBSCR || b == DELETE_SUBSCR || b == STORE_SLICE || b == STORE_GLOBAL ||
            b == LIST_APPEND || b == SET_ADD || b == MAP_ADD || b == MAKE_FUNCTION) {
            frame_can_drop_heap_refs = true;
        }
        return dec.push_back(ins);
    });
    if (arena.oom()) return out_h;

    enum class TagKind : uint8_t {
        Int = 0, Flt, Bool, Obj,
        RangeFn, RangeSeq, ListFn, EnumFn, EnumFltSeq, EnumIntSeq, EnumObjSeq,
        FltListSeq, IntListSeq,
        SingleList, LibmFn, AbsFn, MinMaxFn, LenFn, IntFn, BoolFn, IsInstFn, CtorFn, SelfRef,
        NullPad
    };
    struct Tag {
        TagKind k = TagKind::Obj;
        ValType evt = ValType::Unknown;
        PyTypeObject* exact_tp = nullptr;
        PyObject* sample_inst = nullptr;
    };

    auto home_to_tag = [&](const LocalHome& h, int slot, bool opt_pass0) -> Tag {
        return h.kind == HomeKind::Int64   ? Tag{TagKind::Int}
             : h.kind == HomeKind::Float64 ? Tag{TagKind::Flt}
             : h.kind == HomeKind::Bool    ? Tag{TagKind::Bool}
             : h.elem_vt == ValType::Float64
                 ? Tag{TagKind::FltListSeq, ValType::Float64, h.exact_tp}
             : h.elem_vt == ValType::Int64
                 ? Tag{TagKind::IntListSeq, ValType::Int64, h.exact_tp}
             : h.exact_tp == &PyRange_Type
                 ? Tag{TagKind::RangeSeq, ValType::Int64, &PyRange_Type}
             : h.kind == HomeKind::None ? Tag{opt_pass0 ? TagKind::Int : TagKind::Obj}
             : Tag{slot == root_self_slot ? TagKind::SelfRef : TagKind::Obj,
                   h.elem_vt, h.exact_tp, h.sample_inst};
    };

    auto join_home = [](const LocalHome& cur, const Tag& t) -> LocalHome {
        LocalHome nh =
            t.k == TagKind::Int ? LocalHome{.kind = HomeKind::Int64}
          : t.k == TagKind::Flt ? LocalHome{.kind = HomeKind::Float64}
          : t.k == TagKind::Bool ? LocalHome{.kind = HomeKind::Bool}
          : t.k == TagKind::IntListSeq
              ? LocalHome{.kind = HomeKind::PySlot, .exact_tp = &PyList_Type,
                          .elem_vt = ValType::Int64}
          : t.k == TagKind::FltListSeq
              ? LocalHome{.kind = HomeKind::PySlot, .exact_tp = &PyList_Type,
                          .elem_vt = ValType::Float64}
          : t.k == TagKind::RangeSeq
              ? LocalHome{.kind = HomeKind::PySlot, .exact_tp = &PyRange_Type,
                          .elem_vt = ValType::Int64}
              : LocalHome{.kind = HomeKind::PySlot, .exact_tp = t.exact_tp,
                          .sample_inst = t.sample_inst, .elem_vt = t.evt};
        HomeKind ck = (cur.kind == HomeKind::BorrowedObj) ? HomeKind::PySlot : cur.kind;
        if (ck == HomeKind::None) return nh;
        if (nh.kind != ck) return LocalHome{.kind = HomeKind::PySlot};
        if (ck != HomeKind::PySlot) return cur;
        LocalHome ps = cur;
        ps.kind = HomeKind::PySlot;
        if (ps.elem_vt != nh.elem_vt) ps.elem_vt = ValType::Unknown;
        if (ps.exact_tp != nh.exact_tp) ps.exact_tp = nullptr, ps.sample_inst = nullptr;
        else if (ps.sample_inst != nh.sample_inst) ps.sample_inst = nullptr;
        ps.proven_list_f64 = ps.proven_list_f64 && nh.proven_list_f64;
        return ps;
    };

    ArenaVec<Tag> st(arena);
    ArenaVec<Tag> loop_iter_tags(arena);
    (void)st.reserve(size_t(std::max<int>(co->co_stacksize + 8, 16)));
    (void)loop_iter_tags.reserve(8);
    for (int pass = 0; pass < 3; ++pass) {
        bool pass_chg = false;
        st.clear();
        loop_iter_tags.clear();
        auto push_t = [&](const Tag& t) noexcept { (void)st.push_back(t); };
        auto pop_t = [&]() -> Tag {
            if (st.empty()) return {TagKind::Obj};
            Tag t = st.back(); st.pop_back(); return t;
        };
        auto pop_n = [&](int n) { for (int i = 0; i < n; ++i) (void)pop_t(); };
        auto read_t = [&](int s) -> Tag {
            if (s < 0 || s >= nloc || force_ps[size_t(s)]) return {TagKind::Obj};
            return home_to_tag(out_h[size_t(s)], s, pass == 0);
        };
        auto store_t = [&](int s, const Tag& vt) {
            if (s >= int(param_homes.size()) && s < nloc) {
                const LocalHome prev = out_h[size_t(s)];
                if (force_ps[size_t(s)]) out_h[size_t(s)].kind = HomeKind::PySlot;
                else out_h[size_t(s)] = join_home(prev, vt);
                const LocalHome& cur_h = out_h[size_t(s)];
                if (cur_h.kind != prev.kind || cur_h.exact_tp != prev.exact_tp ||
                    cur_h.elem_vt != prev.elem_vt) pass_chg = true;
            }
        };

        for (const auto& ins : dec) {
            const uint8_t b = ins.base_op;
            const int a = ins.arg;
            switch (b) {
                case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: case DELETE_FAST:
                case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
                    break;
                case PUSH_NULL: push_t({TagKind::NullPad}); break;
                case POP_TOP: case END_FOR: case STORE_GLOBAL: case DELETE_ATTR:
                case LIST_APPEND: case SET_ADD:
                case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE:
                case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
                    (void)pop_t(); break;
                case POP_ITER:
                    pop_n(2);
                    if (!loop_iter_tags.empty()) loop_iter_tags.pop_back();
                    break;
                case COPY:
                    push_t((a > 0 && int(st.size()) >= a)
                        ? st[st.size() - size_t(a)] : Tag{TagKind::Obj});
                    break;
                case SWAP:
                    if (a >= 2 && int(st.size()) >= a)
                        std::swap(st.back(), st[st.size() - size_t(a)]);
                    break;
                case LOAD_SMALL_INT: push_t({TagKind::Int}); break;
                case LOAD_COMMON_CONSTANT: {
                    PyObject* cc = rt::get_common_const(a);
                    push_t({(cc && PyBool_Check(cc)) ? TagKind::Bool : TagKind::Obj});
                    break;
                }
                case LOAD_CONST: {
                    PyObject* c = (a < PyTuple_GET_SIZE(co->co_consts))
                        ? PyTuple_GET_ITEM(co->co_consts, a) : nullptr;
                    int ov = 0;
                    push_t({!c ? TagKind::Obj
                               : PyBool_Check(c) ? TagKind::Bool
                               : PyFloat_CheckExact(c) ? TagKind::Flt
                               : (PyLong_CheckExact(c) &&
                                  (PyLong_AsLongLongAndOverflow(c, &ov), !ov))
                                     ? TagKind::Int : TagKind::Obj});
                    break;
                }
                case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                case LOAD_FAST_AND_CLEAR:
                    push_t(read_t(a)); break;
                case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                    push_t(read_t((a >> 4) & 0xF)); push_t(read_t(a & 0xF)); break;
                case STORE_FAST: store_t(a, pop_t()); break;
                case STORE_FAST_STORE_FAST:
                    store_t((a >> 4) & 0xF, pop_t()); store_t(a & 0xF, pop_t()); break;
                case STORE_FAST_LOAD_FAST:
                    store_t((a >> 4) & 0xF, pop_t()); push_t(read_t(a & 0xF)); break;
                case LOAD_DEREF: push_t({TagKind::Obj}); break;
                case LOAD_GLOBAL: {
                    Tag gt{TagKind::Obj};
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                        const std::string_view gs = rt::py_unicode_sv(nm);
                        gt.k = (gs == "range" || gs == "xrange") ? TagKind::RangeFn
                             : gs == "list"       ? TagKind::ListFn
                             : gs == "enumerate"  ? TagKind::EnumFn
                             : gs == "float"      ? TagKind::LibmFn
                             : gs == "int"        ? TagKind::IntFn
                             : gs == "bool"       ? TagKind::BoolFn
                             : gs == "isinstance" ? TagKind::IsInstFn
                             : gs == "abs"        ? TagKind::AbsFn
                             : (gs == "min" || gs == "max") ? TagKind::MinMaxFn
                             : (gs == "len" || gs == "ord") ? TagKind::LenFn : TagKind::Obj;
                        if (gt.k == TagKind::Obj) {
                            PyTypeObject* bt = gs == "bytearray" ? &PyByteArray_Type
                                             : gs == "bytes"     ? &PyBytes_Type
                                             : gs == "dict"      ? &PyDict_Type
                                             : gs == "str"       ? &PyUnicode_Type : nullptr;
                            if (bt) gt = {TagKind::CtorFn, ValType::Unknown, bt};
                        }
                        if (gt.k == TagKind::Obj && fn && fn->func_globals &&
                            PyDict_CheckExact(fn->func_globals)) {
                            PyObject* g = nullptr;
                            Py_BEGIN_CRITICAL_SECTION(fn->func_globals);
                            if (PyDict_GetItemRef(fn->func_globals, nm, &g) < 0)
                                PyErr_Clear(), g = nullptr;
                            Py_END_CRITICAL_SECTION();
                            int ar = 0;
                            if (g && identify_libm(g, ar) != LibmId::None) gt.k = TagKind::LibmFn;
                            else if (g && (PyFloat_CheckExact(g) ||
                                           (PyLong_CheckExact(g) && !PyBool_Check(g))))
                                gt.k = PyFloat_CheckExact(g) ? TagKind::Flt : TagKind::Int;
                            else if (g && PyType_Check(g) &&
                                     (reinterpret_cast<PyTypeObject*>(g)->tp_flags &
                                      Py_TPFLAGS_HEAPTYPE)) {
                                gt = {TagKind::CtorFn, ValType::Unknown,
                                      reinterpret_cast<PyTypeObject*>(g)};
                            }
                            Py_XDECREF(g);
                        }
                    }
                    push_t(gt);
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                }
                case LOAD_ATTR: {
                    Tag recv = pop_t(), rt{TagKind::Obj};
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        const std::string_view an =
                            rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, a >> 1));
                        if (!(a & 1) && recv.k == TagKind::SelfRef && !an.empty()) {
                            if (const ValType* av =
                                    attr_scalar_map ? attr_scalar_map->find(an) : nullptr) {
                                rt.k = (*av == ValType::Float64) ? TagKind::Flt
                                     : (*av == ValType::Int64)   ? TagKind::Int : TagKind::Bool;
                            } else if (const BVal* hv =
                                           hoisted_self ? hoisted_self->find(an) : nullptr) {
                                rt = {hv->elem_vt == ValType::Float64 ? TagKind::FltListSeq
                                    : hv->elem_vt == ValType::Int64   ? TagKind::IntListSeq
                                                                      : TagKind::Obj,
                                      hv->elem_vt, hv->exact_tp, hv->sample_inst};
                            }
                        } else if ((a & 1) && (an == "sin" || an == "cos" || an == "sqrt" ||
                                   an == "exp" || an == "log" || an == "fabs" || an == "tan" ||
                                   an == "hypot" || an == "atan2" || an == "pow")) {
                            rt.k = TagKind::LibmFn;
                        }
                    }
                    push_t(rt);
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                }
                case LOAD_SUPER_ATTR:
                    pop_n(3); push_t({TagKind::Obj});
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                case STORE_ATTR: case DELETE_SUBSCR: case MAP_ADD: pop_n(2); break;
                case STORE_SUBSCR: pop_n(3); break;
                case STORE_SLICE: pop_n(4); break;
                case MAKE_FUNCTION:
                    (void)pop_t();
                    push_t({TagKind::Obj, ValType::Unknown, &PyFunction_Type});
                    break;
                case BUILD_SLICE: pop_n(a); push_t({TagKind::Obj}); break;
                case BUILD_TUPLE:
                    pop_n(a); push_t({TagKind::Obj, ValType::Unknown, &PyTuple_Type}); break;
                case BUILD_LIST: {
                    Tag e0{TagKind::Obj};
                    for (int i = 0; i < a; ++i) e0 = pop_t();
                    ValType evt = (a != 1) ? ValType::Unknown
                                : e0.k == TagKind::Int  ? ValType::Int64
                                : e0.k == TagKind::Flt  ? ValType::Float64
                                : e0.k == TagKind::Bool ? ValType::Bool : ValType::Unknown;
                    push_t({a == 1 ? TagKind::SingleList : TagKind::Obj, evt, &PyList_Type});
                    break;
                }
                case BUILD_SET:
                    pop_n(a); push_t({TagKind::Obj, ValType::Unknown, &PySet_Type}); break;
                case BUILD_MAP:
                    pop_n(a * 2); push_t({TagKind::Obj, ValType::Unknown, &PyDict_Type}); break;
                case CALL_INTRINSIC_1: {
                    Tag x = pop_t(); push_t(a == 5 ? x : Tag{TagKind::Obj}); break;
                }
                case CALL: case CALL_KW: {
                    if (b == CALL_KW) (void)pop_t();
                    bool all_int = true, all_num = true, any_flt = false;
                    Tag a0{TagKind::Obj};
                    for (int i = 0; i < a; ++i) {
                        Tag at = pop_t();
                        if (i == a - 1) a0 = at;
                        all_int &= (at.k == TagKind::Int || at.k == TagKind::Bool);
                        all_num &= (all_int || at.k == TagKind::Flt);
                        any_flt |= (at.k == TagKind::Flt);
                    }
                    (void)pop_t();
                    Tag ft = pop_t();
                    const TagKind num_k = any_flt ? TagKind::Flt : TagKind::Int;
                    push_t(b != CALL ? Tag{TagKind::Obj}
                         : (ft.k == TagKind::RangeFn && a >= 1 && a <= 3)
                             ? Tag{TagKind::RangeSeq, ValType::Int64, &PyRange_Type}
                         : (ft.k == TagKind::ListFn && a == 1 &&
                            (a0.k == TagKind::RangeSeq || a0.k == TagKind::IntListSeq))
                             ? Tag{TagKind::IntListSeq, ValType::Int64, &PyList_Type}
                         : (ft.k == TagKind::EnumFn && a == 1 && a0.k == TagKind::FltListSeq)
                             ? Tag{TagKind::EnumFltSeq}
                         : (ft.k == TagKind::EnumFn && a == 1 &&
                            (a0.k == TagKind::IntListSeq || a0.k == TagKind::RangeSeq))
                             ? Tag{TagKind::EnumIntSeq}
                         : (ft.k == TagKind::EnumFn && a == 1)
                             ? Tag{TagKind::EnumObjSeq}
                         : (ft.k == TagKind::LibmFn && all_num) ? Tag{TagKind::Flt}
                         : ((ft.k == TagKind::IntFn && a == 1 && all_int) ||
                            (ft.k == TagKind::LenFn && a == 1)) ? Tag{TagKind::Int}
                         : ((ft.k == TagKind::BoolFn && a == 1) ||
                            (ft.k == TagKind::IsInstFn && a == 2)) ? Tag{TagKind::Bool}
                         : (((ft.k == TagKind::AbsFn && a == 1) ||
                             (ft.k == TagKind::MinMaxFn && a == 2)) && all_num) ? Tag{num_k}
                         : (ft.k == TagKind::CtorFn && ft.exact_tp)
                             ? Tag{TagKind::Obj, ValType::Unknown, ft.exact_tp}
                             : Tag{TagKind::Obj});
                    break;
                }
                case GET_ITER: {
                    Tag sq = pop_t();
                    const bool s1 = (sq.k == TagKind::SingleList);
                    Tag elem = (sq.k == TagKind::RangeSeq || sq.k == TagKind::IntListSeq ||
                                (s1 && sq.evt == ValType::Int64)) ? Tag{TagKind::Int}
                             : (sq.k == TagKind::FltListSeq || (s1 && sq.evt == ValType::Float64))
                                 ? Tag{TagKind::Flt}
                             : (sq.k == TagKind::EnumFltSeq || sq.k == TagKind::EnumIntSeq ||
                                sq.k == TagKind::EnumObjSeq)
                                 ? sq : Tag{TagKind::Obj};
                    (void)loop_iter_tags.push_back(elem);
                    push_t(elem); push_t({TagKind::NullPad});
                    break;
                }
                case FOR_ITER:
                    push_t(ins.raw_op == FOR_ITER_RANGE ? Tag{TagKind::Int}
                         : loop_iter_tags.empty() ? Tag{TagKind::Obj} : loop_iter_tags.back());
                    break;
                case BINARY_SLICE: {
                    pop_n(2);
                    Tag ct = pop_t();
                    push_t((ct.k == TagKind::IntListSeq || ct.k == TagKind::FltListSeq) ? ct
                         : ct.exact_tp == &PyList_Type ? Tag{TagKind::Obj, ct.evt, &PyList_Type}
                                                       : Tag{TagKind::Obj});
                    break;
                }
                case UNPACK_SEQUENCE: {
                    Tag sq = pop_t();
                    if (a == 2 && (sq.k == TagKind::EnumFltSeq || sq.k == TagKind::EnumIntSeq ||
                                   sq.k == TagKind::EnumObjSeq)) {
                        push_t({sq.k == TagKind::EnumFltSeq ? TagKind::Flt
                              : sq.k == TagKind::EnumIntSeq ? TagKind::Int : TagKind::Obj});
                        push_t({TagKind::Int});
                    } else for (int i = 0; i < a; ++i) push_t({TagKind::Obj});
                    break;
                }
                case BINARY_OP: {
                    Tag rt = pop_t(), lt = pop_t();
                    int bop = (a >= 13 && a <= 25) ? (a - 13) : a;
                    const uint8_t rop = ins.raw_op;
                    const bool s1 = (lt.k == TagKind::SingleList);
                    const bool li = (lt.k == TagKind::Int || lt.k == TagKind::Bool);
                    const bool ri = (rt.k == TagKind::Int || rt.k == TagKind::Bool);
                    if (a == 26) {
                        const bool is_b = ri &&
                            (lt.exact_tp == &PyBytes_Type || lt.exact_tp == &PyByteArray_Type);
                        push_t({(lt.k == TagKind::FltListSeq || (s1 && lt.evt == ValType::Float64))
                                  ? TagKind::Flt
                              : (is_b || lt.k == TagKind::IntListSeq ||
                                 (s1 && lt.evt == ValType::Int64))
                                  ? TagKind::Int
                              : lt.evt == ValType::Bool ? TagKind::Bool : TagKind::Obj});
                    } else if (bop == 5 && ri && s1) {
                        push_t({lt.evt == ValType::Int64   ? TagKind::IntListSeq
                              : lt.evt == ValType::Float64 ? TagKind::FltListSeq : TagKind::Obj,
                                lt.evt, &PyList_Type});
                    } else if (rop == BINARY_OP_ADD_FLOAT || rop == BINARY_OP_SUBTRACT_FLOAT ||
                               rop == BINARY_OP_MULTIPLY_FLOAT ||
                               (li && ri && bop == 11) ||
                               ((li || lt.k == TagKind::Flt) && (ri || rt.k == TagKind::Flt) &&
                                !(li && ri) &&
                                (bop == 0 || bop == 2 || bop == 5 || bop == 10 || bop == 11))) {
                        push_t({TagKind::Flt});
                    } else if (rop == BINARY_OP_ADD_INT || rop == BINARY_OP_SUBTRACT_INT ||
                               rop == BINARY_OP_MULTIPLY_INT ||
                               (li && ri && bop <= 12 && bop != 4 && bop != 8 && bop != 11)) {
                        push_t({(lt.k == TagKind::Bool && rt.k == TagKind::Bool &&
                                 (bop == 1 || bop == 7 || bop == 12)) ? TagKind::Bool
                                                                      : TagKind::Int});
                    } else push_t({TagKind::Obj});
                    break;
                }
                case COMPARE_OP:
                    pop_n(2); push_t({(a & 16) ? TagKind::Bool : TagKind::Obj}); break;
                case IS_OP: case CONTAINS_OP: pop_n(2); push_t({TagKind::Bool}); break;
                case UNARY_NOT: case TO_BOOL: (void)pop_t(); push_t({TagKind::Bool}); break;
                case UNARY_NEGATIVE: {
                    Tag x = pop_t();
                    push_t({(x.k == TagKind::Int || x.k == TagKind::Flt) ? x.k : TagKind::Obj});
                    break;
                }
                case UNARY_INVERT: {
                    Tag x = pop_t();
                    push_t({(x.k == TagKind::Int || x.k == TagKind::Bool) ? TagKind::Int
                                                                          : TagKind::Obj});
                    break;
                }
                default: st.clear(); break;
            }
        }
        if (pass == 0)
            for (int k = int(param_homes.size()); k < nloc; ++k)
                if (force_ps[size_t(k)]) out_h[size_t(k)].kind = HomeKind::PySlot;
        if (pass >= 1 && !pass_chg) break;
    }
    for (int k = int(param_homes.size()); k < nloc; ++k) {
        if (out_h[size_t(k)].kind == HomeKind::None || force_ps[size_t(k)]) {
            out_h[size_t(k)].kind = HomeKind::PySlot;
        } else if (out_h[size_t(k)].kind == HomeKind::PySlot && !frame_can_drop_heap_refs) {
#if !defined(Py_GIL_DISABLED)
            out_h[size_t(k)].kind = HomeKind::BorrowedObj;
#endif
        }
    }
    return out_h;
}

inline bool is_exact_py_int(PyObject* o) noexcept {
    return o && PyLong_CheckExact(o) && !PyBool_Check(o);
}

inline bool is_pure_local_scalar_op(uint8_t b) noexcept {
    return b == RESUME || b == NOP || b == NOT_TAKEN || b == POP_TOP || b == COPY || b == SWAP ||
           b == LOAD_SMALL_INT || b == LOAD_CONST || b == LOAD_COMMON_CONSTANT ||
           b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK ||
           b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW ||
           b == STORE_FAST || b == STORE_FAST_LOAD_FAST || b == STORE_FAST_STORE_FAST ||
           b == COMPARE_OP || b == IS_OP || b == UNARY_NEGATIVE || b == UNARY_NOT ||
           b == UNARY_INVERT || b == TO_BOOL || b == RETURN_VALUE;
}

inline bool is_leaf_pure_scalar_fn(PyFunctionObject* gfn) noexcept {
    if (!gfn || !gfn->func_code || !PyCode_Check(gfn->func_code) ||
        gfn->func_defaults || gfn->func_kwdefaults || gfn->func_closure) return false;
    auto* gco = reinterpret_cast<PyCodeObject*>(gfn->func_code);
    if (gco->co_nfreevars != 0 || Py_SIZE(gco) > 128) return false;
    return rt::for_each_bytecode<false>(gco, [](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        return is_pure_local_scalar_op(b) || b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE ||
               b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE || b == JUMP_FORWARD ||
               (b == BINARY_OP && ins.arg >= 0 && ins.arg < 13);
    });
}

inline ValType sample_list_elem_vt(PyObject* lst) noexcept {
    if (Py_SIZE(lst) <= 0) return ValType::Unknown;
    bool af = true, ai = true;
    const Py_ssize_t lim = std::min<Py_ssize_t>(Py_SIZE(lst), 8);
    for (Py_ssize_t k = 0; k < lim; ++k) {
        PyObject* el = PyList_GET_ITEM(lst, k);
        af &= PyFloat_CheckExact(el);
        ai &= is_exact_py_int(el);
    }
    return af ? ValType::Float64 : (ai ? ValType::Int64 : ValType::Unknown);
}

bool code_uses_frame_reflection(PyCodeObject* co) noexcept;

struct MixedSsaState {
    CompileArena& arena;
    PyFunctionObject* root_fn = nullptr;
    PyCodeObject* root_co = nullptr;
    CompiledPyUnit& unit;
    MachProgram mp;
    bool force_box_joins = false, allow_sroa = true, inspect_mode = false;
    bool retry_with_boxed_joins = false, retry_without_sroa = false;
    bool retry_without_self_promote = false, retry_without_proven_list_f64 = false;
    bool retry_with_se_loop_hdr = false, has_proven_all_f64_lists = false;
    std::array<uint32_t, 16>* forced_se_hdrs = nullptr;
    size_t* forced_se_hdr_n = nullptr;
    bool unboxed_self_rec = false, unboxed_rec_bounded_i64 = false;
    uint16_t v_depth_rem = kInvalidVReg;
    std::array<HomeKind, 16> inner_param_kinds{};
    std::array<PyTypeObject*, 16> inner_param_tps{};
    size_t inner_param_count = 0;

    uint16_t v_args = kInvalidVReg, v_ctx = kInvalidVReg, v_bail = kInvalidVReg;
    uint16_t v_root_self = kInvalidVReg, v_ret_obj = kInvalidVReg;
    uint16_t lbl_prologue_hook = 0, lbl_func_ret = 0;
    FrameSlot ok_slot, vc_raw_slot, vc_slot, pyslot_arr;
    bool seen_side_effect = false, self_rec_has_side_effects = false;
    bool no_observable_mutations = false;
    int num_pyslots = 0;

    struct PromotedSelfField {
        PyObject* name_obj = nullptr;
        int32_t byte_off = 0;
        ValType vt = ValType::Int64;
        uint16_t vreg = kInvalidVReg;
        uint16_t init_vreg = kInvalidVReg;
        bool mutated = false;
    };
    ArenaHashMap<std::string_view, BVal> hoisted_self_attrs;
    ArenaHashMap<std::string_view, size_t> promoted_self_map;
    ArenaVec<PromotedSelfField> promoted_self_fields;

    uint16_t lbl_bail_type = 0, lbl_bail_ovf = 0, lbl_raise_div0 = 0, lbl_raise_overflow = 0;
    uint16_t lbl_callee_exc = 0, lbl_prop_bail = 0;
    uint32_t cur_line = 1;
    bool forbid_new_bails = false, emitted_forbidden_bail = false;
    struct PolyTpGroup {
        std::array<PyTypeObject*, 6> tps{};
        uint8_t count = 0;
    };
    const ArenaHashSet<std::string_view>* active_mut_attrs = nullptr;
    ArenaVec<VirtualObjState> sroa_objs;
    ArenaVec<PolyTpGroup> poly_tp_sets;

    MixedSsaState(CompileArena& ar, PyFunctionObject* fn, PyCodeObject* co, CompiledPyUnit& u,
                  bool box_joins, bool en_sroa = true, bool inspect = false)
        : arena(ar), root_fn(fn), root_co(co), unit(u), mp(ar),
          force_box_joins(box_joins), allow_sroa(en_sroa), inspect_mode(inspect),
          hoisted_self_attrs(ar), promoted_self_map(ar),
          promoted_self_fields(ar), sroa_objs(ar), poly_tp_sets(ar) {
        ok_slot = mp.alloc_slot(8);
        vc_raw_slot = mp.alloc_slot(17u * 8u, 8u);
        vc_slot = FrameSlot{vc_raw_slot.offset + 8, 16u * 8u};
        pyslot_arr = mp.begin_slot_array();
    }

    uint8_t intern_poly_tps(std::span<PyTypeObject* const> raw) noexcept {
        PolyTpGroup g{};
        for (PyTypeObject* tp : raw) {
            if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || g.count >= 6u ||
                !WatcherGraph::instance().watch_before_read_type(tp)) continue;
            bool dup = false;
            for (uint8_t j = 0; j < g.count; ++j) dup |= (g.tps[j] == tp);
            if (!dup) g.tps[g.count++] = tp;
        }
        if (g.count < 2u || poly_tp_sets.size() >= 254u) return 0u;
        for (size_t i = 0; i < poly_tp_sets.size(); ++i) {
            if (poly_tp_sets[i].count == g.count &&
                std::equal(g.tps.begin(), g.tps.begin() + g.count, poly_tp_sets[i].tps.begin())) {
                return uint8_t(i + 1u);
            }
        }
        return poly_tp_sets.push_back(g) ? uint8_t(poly_tp_sets.size()) : 0u;
    }

    void classify_list_elems(PyObject* lst, bool mutated, ValType& out_evt,
                             PyTypeObject*& out_etp, uint8_t& out_epid) noexcept {
        if (mutated || !lst || !PyList_CheckExact(lst) || Py_SIZE(lst) <= 0) return;
        if (out_evt == ValType::Unknown) out_evt = sample_list_elem_vt(lst);
        std::array<PyTypeObject*, 6> htps{};
        size_t nh = 0;
        bool all_heap = true;
        const Py_ssize_t lim = std::min<Py_ssize_t>(Py_SIZE(lst), 32);
        for (Py_ssize_t k = 0; k < lim; ++k) {
            PyObject* el = PyList_GET_ITEM(lst, k);
            if (!el || el == Py_None || !(Py_TYPE(el)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                all_heap = false;
                break;
            }
            PyTypeObject* tp = Py_TYPE(el);
            bool seen = false;
            for (size_t j = 0; j < nh; ++j) seen |= (htps[j] == tp);
            if (!seen && nh < htps.size()) htps[nh++] = tp;
        }
        if (!all_heap || nh == 0u) return;
        if (nh == 1u) {
            if (WatcherGraph::instance().watch_before_read_type(htps[0])) out_etp = htps[0];
        } else {
            out_epid = intern_poly_tps({htps.data(), nh});
        }
    }

    [[nodiscard]] bool can_bail() const noexcept { return !seen_side_effect && !forbid_new_bails; }
    [[nodiscard]] bool is_root_self(const BVal& obj) const noexcept {
        return v_root_self != kInvalidVReg && obj.kind == BKind::PyObj && obj.vreg == v_root_self;
    }

    int alloc_pyslot() {
        const int idx = int(mp.push_slot_array(pyslot_arr));
        num_pyslots = int(pyslot_arr.count_qwords());
        return idx;
    }

    uint16_t emit_ssa_rec(SsaOp op, ValType vt, uint16_t lhs = 0xFFFF, uint16_t rhs = 0xFFFF) {
        if (!inspect_mode || !unit.inspect_data) [[likely]] return 0;
        auto& ins = *unit.inspect_data;
        uint16_t id = uint16_t(ins.ssa_insts.size());
        FlatSsaInst s{.op = op, .type = vt, .dst = id, .lhs = lhs, .rhs = rhs, .py_line = cur_line};
        ins.ssa_insts.push_back(s);
        if (ins.ssa_dump.size() < 256) ins.ssa_dump.push_back(fmt_ssa(id, s));
        return id;
    }

    PyObject* keep_py_ref(PyObject* o) {
        if (o) { Py_INCREF(o); unit.owned_py_refs.push_back(o); }
        return o;
    }

    uint16_t const_pyobj(PyObject* o, const char* label = "pyobj") {
        keep_py_ref(o);
        return mp.ld_cp(mp.add_const_u64(reinterpret_cast<uint64_t>(o), label), cur_line);
    }

    void record_watched_func(PyFunctionObject* fn) {
        if (!fn || fn == root_fn) return;
        for (PyFunctionObject* prev : unit.watched_funcs) if (prev == fn) return;
        unit.watched_funcs.push_back(fn);
    }

    bool watch_pure_global(PyFunctionObject* fn, PyObject* nm, bool allow_immut_const,
                           bool& out_pure_callable) noexcept {
        out_pure_callable = false;
        auto& wg = WatcherGraph::instance();
        PyObject* g = nullptr;
        if (!fn || !fn->func_globals || !PyDict_CheckExact(fn->func_globals) ||
            !wg.watched_dict_lookup(fn->func_globals, nm, g)) return false;
        bool ok = false;
        if (g) {
            int ar = 0;
            auto* gfn = reinterpret_cast<PyFunctionObject*>(g);
            const bool im = allow_immut_const &&
                (g == Py_None || PyLong_CheckExact(g) || PyFloat_CheckExact(g) ||
                 PyBool_Check(g) || PyUnicode_CheckExact(g) || PyBytes_CheckExact(g));
            const bool pfn = !im && PyFunction_Check(g) && g != reinterpret_cast<PyObject*>(fn) &&
                wg.watch_before_read_func(gfn) && is_leaf_pure_scalar_fn(gfn);
            if (im || identify_libm(g, ar) != LibmId::None || pfn) {
                unit.watched_dict_keys.push_back({fn->func_globals, nm, g});
                keep_py_ref(nm);
                if (pfn) record_watched_func(gfn);
                ok = true;
                out_pure_callable = !im;
            }
            Py_DECREF(g);
        } else if (fn->func_builtins && PyDict_CheckExact(fn->func_builtins)) {
            PyObject* bi = nullptr;
            if (wg.watched_dict_lookup(fn->func_builtins, nm, bi) && bi &&
                bi == reinterpret_cast<PyObject*>(&PyRange_Type)) {
                unit.watched_dict_keys.push_back({fn->func_globals, nm, nullptr});
                unit.watched_dict_keys.push_back({fn->func_builtins, nm, bi});
                keep_py_ref(nm);
                ok = out_pure_callable = true;
            }
            Py_XDECREF(bi);
        }
        return ok;
    }

    template <typename Fn>
    uint16_t call_rt(Fn* fn_ptr, const char* sym,
                     std::initializer_list<uint16_t> args, bool cold = false) {
        return emit_c_call(mp, MachOp::CallConstPtrI64, reinterpret_cast<void*>(fn_ptr),
                           sym, args, cur_line, cold);
    }

    template <typename Fn>
    uint16_t call_rt_nz(Fn* fn_ptr, const char* sym,
                        std::initializer_list<uint16_t> args, bool cold = false) {
        uint16_t r = call_rt(fn_ptr, sym, args, cold);
        mp.emit({.op = MachOp::BranchZero, .lhs = r,
                 .target_label = lbl_callee_exc, .py_line = cur_line});
        return r;
    }

    template <typename Fn>
    uint16_t call_rt_nonneg(Fn* fn_ptr, const char* sym,
                            std::initializer_list<uint16_t> args, bool cold = false) {
        uint16_t r = call_rt(fn_ptr, sym, args, cold);
        mp.br_cmp_imm(CondCode::Lt, r, 0, lbl_callee_exc, cur_line);
        return r;
    }

    void emit_guard_type(MachProgram& p, uint16_t py_o, PyTypeObject* tp,
                         uint16_t fail_lbl, uint32_t ln, const char* nm = nullptr) {
        if (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) keep_py_ref(reinterpret_cast<PyObject*>(tp));
        uint32_t cp = p.add_const_u64(reinterpret_cast<uint64_t>(tp), nm ? nm : tp->tp_name);
        p.br_cmp(CondCode::Ne, p.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, ln),
                 p.ld_cp(cp, ln), fail_lbl, ln);
    }
    void emit_guard_type(uint16_t py_o, PyTypeObject* tp, uint16_t fail_lbl,
                         const char* nm = nullptr) {
        emit_guard_type(mp, py_o, tp, fail_lbl, cur_line, nm);
    }

    uint16_t emit_guard_tp_ver(uint16_t py_o, uint32_t exp_ver, uint16_t fail_lbl) {
        uint16_t otp = mp.ld_i64(py_o, abi::PYOBJECT_TYPE_OFF, cur_line), ver = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU32, .dst = ver, .lhs = otp,
                 .imm32 = rt::kTpVersionOff, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, ver, int32_t(exp_ver), fail_lbl, cur_line);
        return otp;
    }

    uint16_t emit_unbox_bool(MachProgram& p, uint16_t py_o, uint16_t fail_lbl, uint32_t ln) {
        emit_guard_type(p, py_o, &PyBool_Type, fail_lbl, ln, "PyBool_Type");
        uint16_t bv = p.new_vreg(false);
        uint32_t cp = p.add_const_u64(reinterpret_cast<uint64_t>(Py_True), "Py_True");
        p.emit({.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = bv,
                .lhs = py_o, .rhs = p.ld_cp(cp, ln), .py_line = ln});
        return bv;
    }
    uint16_t emit_unbox_bool(uint16_t py_o, uint16_t fail_lbl) {
        return emit_unbox_bool(mp, py_o, fail_lbl, cur_line);
    }

    void emit_inline_values_guard(
        uint16_t py_o, uint16_t otp, PyTypeObject* tp, uint16_t fail_lbl) {
#if !defined(Py_GIL_DISABLED)
        uint16_t md = mp.ld_i64(py_o, abi::MANAGED_DICT_OFF, cur_line);
        mp.emit({.op = MachOp::BranchNonZero, .lhs = md,
                 .target_label = fail_lbl, .py_line = cur_line});
        uint16_t base = tp
            ? mp.add_imm(py_o, int32_t(tp->tp_basicsize), cur_line)
            : mp.bin_i64(MachOp::AddI64, py_o,
                         mp.ld_i64(otp, abi::PYTYPE_BASICSIZE_OFF, cur_line), cur_line);
        uint16_t vb = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadU8, .dst = vb, .lhs = base,
                 .imm32 = abi::PYDICTV_VALID_OFF, .py_line = cur_line});
        mp.emit({.op = MachOp::BranchZero, .lhs = vb,
                 .target_label = fail_lbl, .py_line = cur_line});
        (void)otp;
#else
        (void)py_o; (void)otp; (void)tp;
        mp.jmp(fail_lbl, cur_line);
#endif
    }

    uint16_t emit_inline_incref(uint16_t py_v) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t skip_inc = mp.new_label(), rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::BranchZero, .lhs = py_v,
                 .target_label = skip_inc, .py_line = cur_line});
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, skip_inc, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v,
                 .rhs = mp.add_imm(rc32, 1, cur_line), .imm32 = 0, .py_line = cur_line});
        mp.mark(skip_inc, cur_line);
        return py_v;
#else
        return call_rt(&v16_rt_incref, "v16_rt_incref", {py_v});
#endif
    }

    void emit_branch_if_refcnt_not_one(uint16_t py_v, uint16_t slow_lbl) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t rc32 = mp.new_vreg(false);
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, rc32, 1, slow_lbl, cur_line);
#else
        (void)py_v;
        mp.jmp(slow_lbl, cur_line);
#endif
    }

    void emit_inline_decref(uint16_t py_v, bool nullable = false) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t done_lbl = mp.new_label(), rc32 = mp.new_vreg(false);
        if (nullable) {
            mp.emit({.op = MachOp::BranchZero, .lhs = py_v,
                     .target_label = done_lbl, .py_line = cur_line});
        }
        mp.emit({.op = MachOp::LoadS32, .dst = rc32, .lhs = py_v, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Lt, rc32, 0, done_lbl, cur_line);
        uint16_t dec = mp.add_imm(rc32, -1, cur_line);
        mp.emit({.op = MachOp::StoreI32, .lhs = py_v, .rhs = dec, .imm32 = 0, .py_line = cur_line});
        mp.br_cmp_imm(CondCode::Ne, dec, 0, done_lbl, cur_line);
        (void)call_rt(&_Py_Dealloc, "_Py_Dealloc", {py_v}, true);
        mp.mark(done_lbl, cur_line);
#else
        (void)nullable;
        (void)call_rt(&v16_rt_decref, "v16_rt_decref", {py_v});
#endif
    }
    void emit_inline_decref_nullable(uint16_t py_v) { emit_inline_decref(py_v, true); }

    void store_pyslot(int slot_idx, uint16_t py_v) {
        uint16_t addr = mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line);
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t old_v = mp.ld_i64(addr, 0, cur_line);
        emit_inline_incref(py_v);
        mp.st_i64(addr, 0, py_v, cur_line);
        emit_inline_decref_nullable(old_v);
#else
        (void)call_rt(&v16_rt_store_pyslot, "v16_rt_store_pyslot", {addr, py_v});
#endif
    }

    void move_pyslot(int slot_idx, uint16_t owned_py_v) {
        uint16_t addr = mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line);
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        uint16_t old_v = mp.ld_i64(addr, 0, cur_line);
        mp.st_i64(addr, 0, owned_py_v, cur_line);
        emit_inline_decref_nullable(old_v);
#else
        (void)call_rt(&v16_rt_move_pyslot, "v16_rt_move_pyslot", {addr, owned_py_v});
#endif
    }

    uint16_t load_pyslot(int slot_idx) {
        return mp.ld_i64(mp.slot_addr(pyslot_arr, uint32_t(slot_idx), cur_line), 0, cur_line);
    }
    uint16_t keep_in_nursery(uint16_t py_v) { move_pyslot(alloc_pyslot(), py_v); return py_v; }

    bool promote_scalar_self_field(
        uint16_t self_v, PyObject* nm_o, std::string_view nm_sv,
        int32_t byte_off, ValType fvt, uint16_t fail_lbl) {
        uint16_t sv = mp.ld_i64(self_v, byte_off, cur_line);
        mp.emit({.op = MachOp::BranchZero, .lhs = sv,
                 .target_label = fail_lbl, .py_line = cur_line});
        const bool is_f64 = (fvt == ValType::Float64);
        uint16_t uv = is_f64 ? emit_unbox_f64(mp, sv, ok_slot, fail_lbl, cur_line, false)
                             : (fvt == ValType::Bool
                                    ? emit_unbox_bool(sv, fail_lbl)
                                    : emit_unbox_i64(mp, sv, ok_slot, fail_lbl, cur_line));
        uint16_t reg_v = mp.new_vreg(is_f64);
        mp.emit({.op = is_f64 ? MachOp::MovF64 : MachOp::MovReg,
                 .dst = reg_v, .lhs = uv, .py_line = cur_line});
        const size_t pf_idx = promoted_self_fields.size();
        return promoted_self_fields.push_back({nm_o, byte_off, fvt, reg_v, kInvalidVReg, false}) &&
               promoted_self_map.insert(nm_sv, pf_idx);
    }

    void emit_slot_commit_scalar(uint16_t obj_v, const PromotedSelfField& pf, bool cold) {
        if (pf.vt == ValType::Float64)
            return emit_slot_commit_f64(obj_v, pf.byte_off, pf.vreg, false);
        if (pf.vt == ValType::Bool) {
            uint16_t r = mp.new_vreg(false);
            mp.emit({.op = MachOp::SelectI64, .dst = r,
                     .lhs = const_pyobj(Py_True, "Py_True"),
                     .rhs = const_pyobj(Py_False, "Py_False"),
                     .fn_vreg = pf.vreg, .py_line = cur_line});
            (void)call_rt(&v16_rt_store_pyslot, "v16_rt_store_pyslot",
                          {mp.add_imm(obj_v, pf.byte_off, cur_line), r}, cold);
        } else {
            (void)call_rt(&v16_rt_slot_store_i64_fast, "v16_rt_slot_store_i64_fast",
                          {obj_v, mp.imm_i64(pf.byte_off, cur_line), pf.vreg}, cold);
        }
    }

    void emit_slot_commit_f64(
        uint16_t obj_v, int32_t byte_off, uint16_t f64_v, bool check_exc) {
        uint16_t slow_c = mp.new_label(), done_c = mp.new_label();
        uint16_t cur_f = mp.ld_i64(obj_v, byte_off, cur_line);
        emit_branch_if_refcnt_not_one(cur_f, slow_c);
        mp.st_f64(cur_f, abi::PYFLOAT_FVAL_OFF, f64_v, cur_line);
        mp.jmp(done_c, cur_line);
        mp.mark(slow_c, cur_line);
        uint16_t fb = mp.new_vreg(false), off_v = mp.imm_i64(byte_off, cur_line);
        mp.emit({.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = f64_v, .py_line = cur_line});
        (void)(check_exc ? call_rt_nz(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                                      {obj_v, off_v, fb}, true)
                         : call_rt(&v16_rt_slot_store_f64_slow, "v16_rt_slot_store_f64_slow",
                                   {obj_v, off_v, fb}, true));
        mp.mark(done_c, cur_line);
    }
};

MixedSsaState* init_mixed_compiler(
    void* buf, CompileArena& ar, PyFunctionObject* fn, PyCodeObject* co,
    CompiledPyUnit& u, bool box_joins, bool en_sroa = true, bool inspect = false);
void destroy_mixed_compiler(MixedSsaState* st) noexcept;

struct ScopedMixedCompiler {
    alignas(MixedSsaState) std::byte buf[sizeof(MixedSsaState)];
    MixedSsaState* ptr = nullptr;
    ScopedMixedCompiler(CompileArena& ar, PyFunctionObject* fn, PyCodeObject* co,
                        CompiledPyUnit& u, bool box_joins, bool en_sroa, bool inspect)
        : ptr(init_mixed_compiler(buf, ar, fn, co, u, box_joins, en_sroa, inspect)) {}
    ScopedMixedCompiler(const ScopedMixedCompiler&) = delete;
    ScopedMixedCompiler& operator=(const ScopedMixedCompiler&) = delete;
    ~ScopedMixedCompiler() { destroy_mixed_compiler(ptr); }
};

bool compile_root_frame(
    MixedSsaState& st, PyFunctionObject* fn, PyCodeObject* co,
    std::span<const BVal> init_args, const LocalMask& root_join_live,
    const LocalMask& must_pyslot_mask, const ArenaHashSet<std::string_view>& mut_attrs,
    const BytecodeCfg& root_cfg, int root_self_slot = 0);

} // namespace v16::detail
