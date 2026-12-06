#pragma once

// ============================================================================
// Pass 3 Core State: Bytecode Liveness, Canonical Homes & Value Lowering
// ============================================================================

#include "ssa_values.hpp"

namespace v16::detail {

struct ClsAttrKey {
    PyTypeObject* tp = nullptr;
    std::string_view name;
    bool operator==(const ClsAttrKey& o) const noexcept { return tp == o.tp && name == o.name; }
};

struct ClsAttrKeyHash {
    uint64_t operator()(const ClsAttrKey& k) const noexcept {
        const uint64_t h1 = v16::substrate::detail::ArenaKeyHash<PyTypeObject*>{}(k.tp);
        const uint64_t h2 = v16::substrate::detail::ArenaKeyHash<std::string_view>{}(k.name);
        return v16::substrate::detail::arena_mix64(h1 ^ (h2 + 0x9E3779B97F4A7C15ULL));
    }
};

using ClsAttrScalarMap = v16::substrate::ArenaHashMap<ClsAttrKey, ValType, ClsAttrKeyHash>;

enum class HomeKind : uint8_t { None = 0, Int64, Float64, Bool, TensorView, BorrowedObj, PySlot };

struct LocalHome {
    HomeKind kind = HomeKind::None;
    uint16_t vreg = kInvalidVReg; // For Int64 / Float64 / Bool / TensorView / BorrowedObj
    int pyslot = -1;              // For PySlot
    int tensor_id = -1;           // For TensorView
    uint8_t rank_rem = 0;         // For TensorView
    uint8_t axis_idx = 0;         // For TensorView
    bool proven_schema = false;
    PyObject* known_const = nullptr;
    PyTypeObject* exact_tp = nullptr;
    PyObject* sample_inst = nullptr;
    ValType elem_vt = ValType::Unknown;
};

inline constexpr uint8_t kPcFlagJoin = 1u << 0;
inline constexpr uint8_t kPcFlagLoopHeader = 1u << 1;

struct BytecodeCfg {
    uint64_t all_defs = 0;
    uint64_t multi_defs = 0;
    bool has_loop = false;
    ArenaVec<uint64_t> live_in;
    ArenaVec<uint8_t> pc_flags;

    explicit BytecodeCfg(CompileArena& arena) noexcept : live_in(arena), pc_flags(arena) {}

    [[nodiscard]] bool is_join(Py_ssize_t pc) const noexcept {
        return pc >= 0 && size_t(pc) < pc_flags.size() && (pc_flags[size_t(pc)] & kPcFlagJoin) != 0;
    }
    [[nodiscard]] bool is_loop_header(Py_ssize_t pc) const noexcept {
        return pc >= 0 && size_t(pc) < pc_flags.size() && (pc_flags[size_t(pc)] & kPcFlagLoopHeader) != 0;
    }
    [[nodiscard]] uint64_t live_at(Py_ssize_t pc) const noexcept {
        return (pc >= 0 && size_t(pc) < live_in.size()) ? live_in[size_t(pc)] : 0ULL;
    }
};

inline BytecodeCfg analyze_bytecode_cfg(CompileArena& arena, PyCodeObject* co) noexcept {
    BytecodeCfg cfg(arena);
    const Py_ssize_t len = Py_SIZE(co);
    if (len <= 0) return cfg;
    if (!cfg.live_in.resize_zeroed(size_t(len)) || !cfg.pc_flags.resize_zeroed(size_t(len))) return cfg;

    struct Node {
        Py_ssize_t pc = 0;
        uint64_t use_m = 0, def_m = 0;
        std::array<Py_ssize_t, 2> succ{-1, -1};
    };
    ArenaVec<Node> nodes(arena);
    ArenaVec<int32_t> pc2idx(arena);
    ArenaVec<uint16_t> pred_cnt(arena);
    if (!nodes.reserve(size_t(len)) || !pc2idx.resize(size_t(len), int32_t(-1)) || !pred_cnt.resize_zeroed(size_t(len))) {
        return cfg;
    }
    auto mark_flag = [&](Py_ssize_t pc, uint8_t fl) noexcept {
        if (pc >= 0 && pc < len) cfg.pc_flags[size_t(pc)] |= fl;
    };

    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        const Py_ssize_t pc = ins.pc, npc = ins.npc;
        Node nd; nd.pc = pc;
        auto bit = [](int s) -> uint64_t { return (s >= 0 && s < 64) ? (1ULL << s) : 0ULL; };

        switch (b) {
            case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                nd.use_m |= bit(a); break;
            case LOAD_FAST_AND_CLEAR:
                nd.use_m |= bit(a); nd.def_m |= bit(a); break;
            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                nd.use_m |= bit((a >> 4) & 0xF) | bit(a & 0xF); break;
            case STORE_FAST:
                nd.def_m |= bit(a); break;
            case STORE_FAST_STORE_FAST:
                nd.def_m |= bit((a >> 4) & 0xF) | bit(a & 0xF); break;
            case STORE_FAST_LOAD_FAST: {
                int st = (a >> 4) & 0xF, ld = a & 0xF;
                nd.def_m |= bit(st);
                if (ld != st) nd.use_m |= bit(ld);
                break;
            }
            default: break;
        }

        if (b == RETURN_VALUE || b == RAISE_VARARGS || b == RERAISE) {
            // no successors
        } else if (b == JUMP_FORWARD) {
            nd.succ[0] = npc + a;
            mark_flag(npc + a, kPcFlagJoin);
        } else if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            nd.succ[0] = npc - a;
            mark_flag(npc - a, kPcFlagJoin | kPcFlagLoopHeader);
            cfg.has_loop = true;
        } else if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE ||
                   b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE || b == FOR_ITER) {
            nd.succ[0] = npc;
            nd.succ[1] = npc + a;
            mark_flag(npc + a, kPcFlagJoin);
        } else if (npc < len) {
            nd.succ[0] = npc;
        }
        for (Py_ssize_t s : nd.succ) {
            if (s >= 0 && s < len && pred_cnt[size_t(s)] < 0xFFFFu) ++pred_cnt[size_t(s)];
        }
        cfg.multi_defs |= (cfg.all_defs & nd.def_m);
        cfg.all_defs |= nd.def_m;
        if (pc >= 0 && pc < len) pc2idx[size_t(pc)] = int32_t(nodes.size());
        return nodes.push_back(nd);
    });
    if (arena.oom()) return cfg;

    for (Py_ssize_t pc = 0; pc < len; ++pc) {
        if (pred_cnt[size_t(pc)] > 1) cfg.pc_flags[size_t(pc)] |= kPcFlagJoin;
    }

    ArenaVec<uint64_t> lin(arena);
    if (!lin.resize_zeroed(nodes.size())) return cfg;
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t i = nodes.size(); i-- > 0;) {
            uint64_t out = 0;
            for (Py_ssize_t s : nodes[i].succ) {
                if (s >= 0 && s < len) {
                    const int32_t si = pc2idx[size_t(s)];
                    if (si >= 0) out |= lin[size_t(si)];
                }
            }
            const uint64_t nin = nodes[i].use_m | (out & ~nodes[i].def_m);
            if (nin != lin[i]) { lin[i] = nin; chg = true; }
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].pc >= 0 && nodes[i].pc < len) cfg.live_in[size_t(nodes[i].pc)] = lin[i];
    }
    return cfg;
}

inline ArenaVec<LocalHome> infer_all_local_homes(
    CompileArena& arena,
    PyFunctionObject* fn, PyCodeObject* co,
    const ArenaVec<uint8_t>& flt_acc,
    std::span<const LocalHome> param_homes,
    const ArenaHashMap<std::string_view, ValType>* attr_scalar_map = nullptr,
    const ArenaHashMap<std::string_view, BVal>* hoisted_self = nullptr,
    const ClsAttrScalarMap* cls_attr_scalars = nullptr) noexcept {
    const int nloc = co->co_nlocalsplus;
    ArenaVec<LocalHome> out_h(arena);
    ArenaVec<uint8_t> force_ps(arena);
    if (nloc <= 0 || !out_h.resize(size_t(nloc), LocalHome{}) || !force_ps.resize_zeroed(size_t(nloc))) return out_h;
    for (size_t i = 0; i < param_homes.size() && i < size_t(nloc); ++i) out_h[i] = param_homes[i];

    bool frame_can_drop_heap_refs = false;
    ArenaVec<rt::DecodedBc> dec(arena);
    (void)dec.reserve(size_t(Py_SIZE(co)));
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        if ((b == LOAD_FAST_CHECK || b == LOAD_FAST_AND_CLEAR) && a >= 0 && a < nloc)
            force_ps[size_t(a)] = 1;
        if (b == CALL || b == CALL_KW || b == STORE_ATTR || b == STORE_SUBSCR ||
            b == STORE_SLICE || b == STORE_GLOBAL || b == LIST_APPEND || b == SET_ADD || b == MAP_ADD)
            frame_can_drop_heap_refs = true;
        return dec.push_back(ins);
    });
    if (arena.oom()) return out_h;

    for (int k = int(param_homes.size()); k < nloc; ++k)
        if (!force_ps[size_t(k)] && k < int(flt_acc.size()) && flt_acc[size_t(k)]) out_h[size_t(k)].kind = HomeKind::Float64;

    enum class TagKind : uint8_t {
        Int = 0, Flt, Bool, Obj, Tensor,
        RangeFn, RangeSeq, ListFn, EnumFn, EnumFltSeq, EnumIntSeq, FltListSeq, IntListSeq,
        SingleIntList, SingleFltList, SingleBoolList, SingleObjList,
        LibmFn, AbsFn, MinMaxFn, LenFn, IntFn, BoolFn, IsInstFn, CtorFn, SelfRef, NullPad
    };
    struct Tag {
        TagKind k = TagKind::Obj;
        int tid = -1;
        uint8_t r_rem = 0, ax = 0;
        ValType evt = ValType::Unknown;
        PyTypeObject* exact_tp = nullptr;
        PyObject* sample_inst = nullptr;
        bool proven_schema = false;
    };

    auto home_to_tag = [](const LocalHome& h, int slot, bool opt_pass0) -> Tag {
        if (h.kind == HomeKind::Int64) return {TagKind::Int};
        if (h.kind == HomeKind::Float64) return {TagKind::Flt};
        if (h.kind == HomeKind::Bool) return {TagKind::Bool};
        if (h.kind == HomeKind::TensorView) return {TagKind::Tensor, h.tensor_id, h.rank_rem, h.axis_idx, h.elem_vt};
        if (h.elem_vt == ValType::Float64) return {TagKind::FltListSeq, -1, 0, 0, ValType::Float64, h.exact_tp};
        if (h.elem_vt == ValType::Int64) return {TagKind::IntListSeq, -1, 0, 0, ValType::Int64, h.exact_tp};
        if (h.exact_tp == &PyRange_Type) return {TagKind::RangeSeq, -1, 0, 0, ValType::Int64, &PyRange_Type};
        if (h.kind == HomeKind::None) return opt_pass0 ? Tag{TagKind::Int} : Tag{TagKind::Obj};
        Tag t{slot == 0 ? TagKind::SelfRef : TagKind::Obj};
        t.exact_tp = h.exact_tp;
        t.sample_inst = h.sample_inst;
        t.proven_schema = h.proven_schema;
        t.evt = h.elem_vt;
        return t;
    };

    auto join_home = [](const LocalHome& cur, const Tag& t) -> LocalHome {
        LocalHome nh{};
        if (t.k == TagKind::Int) nh.kind = HomeKind::Int64;
        else if (t.k == TagKind::Flt) nh.kind = HomeKind::Float64;
        else if (t.k == TagKind::Bool) nh.kind = HomeKind::Bool;
        else if (t.k == TagKind::Tensor && t.tid >= 0) {
            nh.kind = HomeKind::TensorView;
            nh.tensor_id = t.tid; nh.rank_rem = t.r_rem; nh.axis_idx = t.ax; nh.elem_vt = t.evt;
        } else if (t.k == TagKind::IntListSeq || t.k == TagKind::SingleIntList) {
            nh.kind = HomeKind::PySlot;
            nh.exact_tp = &PyList_Type;
            nh.elem_vt = ValType::Int64;
        } else if (t.k == TagKind::FltListSeq || t.k == TagKind::SingleFltList) {
            nh.kind = HomeKind::PySlot;
            nh.exact_tp = &PyList_Type;
            nh.elem_vt = ValType::Float64;
        } else if (t.k == TagKind::RangeSeq) {
            nh.kind = HomeKind::PySlot;
            nh.exact_tp = &PyRange_Type;
            nh.elem_vt = ValType::Int64;
        } else {
            nh.kind = HomeKind::PySlot;
            nh.exact_tp = (t.k == TagKind::SingleBoolList || t.k == TagKind::SingleObjList) ? &PyList_Type : t.exact_tp;
            nh.sample_inst = t.sample_inst;
            nh.proven_schema = t.proven_schema;
            nh.elem_vt = t.evt;
        }

        HomeKind ck = (cur.kind == HomeKind::BorrowedObj) ? HomeKind::PySlot : cur.kind;
        if (ck == HomeKind::None) return nh;
        if (nh.kind == ck) {
            if (ck == HomeKind::TensorView) {
                if (cur.tensor_id == nh.tensor_id && cur.rank_rem == nh.rank_rem && cur.axis_idx == nh.axis_idx)
                    return cur;
                LocalHome ps{}; ps.kind = HomeKind::PySlot; return ps;
            }
            if (ck == HomeKind::PySlot) {
                LocalHome ps = cur;
                ps.kind = HomeKind::PySlot;
                if (ps.elem_vt != nh.elem_vt) ps.elem_vt = ValType::Unknown;
                if (ps.exact_tp != nh.exact_tp) {
                    ps.exact_tp = nullptr;
                    ps.proven_schema = false;
                    ps.sample_inst = nullptr;
                } else {
                    ps.proven_schema = ps.proven_schema && nh.proven_schema;
                    if (ps.sample_inst != nh.sample_inst) ps.sample_inst = nullptr;
                }
                return ps;
            }
            return cur;
        }
        if ((ck == HomeKind::Float64 && nh.kind == HomeKind::Int64) ||
            (ck == HomeKind::Int64 && nh.kind == HomeKind::Float64)) {
            LocalHome fh{}; fh.kind = HomeKind::Float64; return fh;
        }
        LocalHome ps{}; ps.kind = HomeKind::PySlot; return ps;
    };

    ArenaVec<Tag> st(arena);
    ArenaVec<Tag> loop_iter_tags(arena);
    (void)st.reserve(size_t(std::max<int>(co->co_stacksize + 8, 16)));
    (void)loop_iter_tags.reserve(8);
    for (int pass = 0; pass < 3; ++pass) {
        st.clear();
        loop_iter_tags.clear();
        auto push_t = [&](const Tag& t) noexcept { (void)st.push_back(t); };
        auto pop_t = [&]() -> Tag {
            if (st.empty()) return {TagKind::Obj};
            Tag t = st.back(); st.pop_back(); return t;
        };
        auto read_t = [&](int s) -> Tag {
            if (s < 0 || s >= nloc || force_ps[size_t(s)]) return {TagKind::Obj};
            return home_to_tag(out_h[size_t(s)], s, pass == 0);
        };
        auto store_t = [&](int s, const Tag& vt) {
            if (s >= int(param_homes.size()) && s < nloc) {
                if (force_ps[size_t(s)]) out_h[size_t(s)].kind = HomeKind::PySlot;
                else out_h[size_t(s)] = join_home(out_h[size_t(s)], vt);
            }
        };

        for (const auto& ins : dec) {
            const uint8_t b = ins.base_op;
            const int a = ins.arg;
            switch (b) {
                case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS:
                case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
                    break;
                case PUSH_NULL: push_t({TagKind::NullPad}); break;
                case POP_TOP: case END_FOR: (void)pop_t(); break;
                case POP_ITER: (void)pop_t(); (void)pop_t(); if (!loop_iter_tags.empty()) loop_iter_tags.pop_back(); break;
                case COPY: push_t((a > 0 && int(st.size()) >= a) ? st[st.size() - size_t(a)] : Tag{TagKind::Obj}); break;
                case SWAP: if (a >= 2 && int(st.size()) >= a) std::swap(st.back(), st[st.size() - size_t(a)]); break;
                case LOAD_SMALL_INT: push_t({TagKind::Int}); break;
                case LOAD_COMMON_CONSTANT: {
                    PyObject* cc = rt::get_common_const(a);
                    if (cc && PyBool_Check(cc)) push_t({TagKind::Bool});
                    else push_t({TagKind::Obj});
                    break;
                }
                case LOAD_CONST: {
                    PyObject* c = (a < PyTuple_GET_SIZE(co->co_consts)) ? PyTuple_GET_ITEM(co->co_consts, a) : nullptr;
                    if (c && PyBool_Check(c)) push_t({TagKind::Bool});
                    else if (c && PyFloat_CheckExact(c)) push_t({TagKind::Flt});
                    else if (c && PyLong_CheckExact(c)) {
                        int ov = 0; (void)PyLong_AsLongLongAndOverflow(c, &ov);
                        push_t({ov ? TagKind::Obj : TagKind::Int});
                    } else push_t({TagKind::Obj});
                    break;
                }
                case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                    push_t(read_t(a)); break;
                case LOAD_FAST_AND_CLEAR:
                    push_t(read_t(a)); break;
                case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                    push_t(read_t((a >> 4) & 0xF)); push_t(read_t(a & 0xF)); break;
                case STORE_FAST:
                    store_t(a, pop_t()); break;
                case STORE_FAST_STORE_FAST: {
                    Tag t0 = pop_t(), t1 = pop_t();
                    store_t((a >> 4) & 0xF, t0);
                    store_t(a & 0xF, t1);
                    break;
                }
                case STORE_FAST_LOAD_FAST: {
                    Tag vt = pop_t();
                    store_t((a >> 4) & 0xF, vt);
                    push_t(read_t(a & 0xF));
                    break;
                }
                case LOAD_DEREF:
                    push_t({TagKind::Obj}); break;
                case LOAD_GLOBAL: {
                    Tag gt{TagKind::Obj};
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                        if (PyUnicode_CompareWithASCIIString(nm, "range") == 0 ||
                            PyUnicode_CompareWithASCIIString(nm, "xrange") == 0) gt.k = TagKind::RangeFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "list") == 0) gt.k = TagKind::ListFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "enumerate") == 0) gt.k = TagKind::EnumFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "float") == 0) gt.k = TagKind::LibmFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "int") == 0) gt.k = TagKind::IntFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "bool") == 0) gt.k = TagKind::BoolFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "isinstance") == 0) gt.k = TagKind::IsInstFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "abs") == 0) gt.k = TagKind::AbsFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "min") == 0 ||
                                 PyUnicode_CompareWithASCIIString(nm, "max") == 0) gt.k = TagKind::MinMaxFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "len") == 0 ||
                                 PyUnicode_CompareWithASCIIString(nm, "ord") == 0) gt.k = TagKind::LenFn;
                        else if (fn && fn->func_globals && PyDict_CheckExact(fn->func_globals)) {
                            PyObject* g = nullptr;
                            Py_BEGIN_CRITICAL_SECTION(fn->func_globals);
                            if (PyDict_GetItemRef(fn->func_globals, nm, &g) < 0) {
                                PyErr_Clear();
                                g = nullptr;
                            }
                            Py_END_CRITICAL_SECTION();
                            int ar = 0;
                            if (g && identify_libm(g, ar) != LibmId::None) gt.k = TagKind::LibmFn;
                            else if (g && (PyFloat_CheckExact(g) || (PyLong_CheckExact(g) && !PyBool_Check(g)))) {
                                gt.k = PyFloat_CheckExact(g) ? TagKind::Flt : TagKind::Int;
                            } else if (g && PyType_Check(g) && (reinterpret_cast<PyTypeObject*>(g)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                                gt.k = TagKind::CtorFn;
                                gt.exact_tp = reinterpret_cast<PyTypeObject*>(g);
                            }
                            Py_XDECREF(g);
                        }
                    }
                    push_t(gt);
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                }
                case STORE_GLOBAL:
                    (void)pop_t(); break;
                case LOAD_ATTR: {
                    Tag recv = pop_t();
                    Tag rt{TagKind::Obj};
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        const std::string_view an = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, a >> 1));
                        if (!an.empty()) {
                            if (!(a & 1)) {
                                if (recv.k == TagKind::SelfRef) {
                                    if (const ValType* av = attr_scalar_map ? attr_scalar_map->find(an) : nullptr) {
                                        if (*av == ValType::Float64) rt.k = TagKind::Flt;
                                        else if (*av == ValType::Int64) rt.k = TagKind::Int;
                                        else if (*av == ValType::Bool) rt.k = TagKind::Bool;
                                    } else if (const BVal* hv = hoisted_self ? hoisted_self->find(an) : nullptr) {
                                        if (hv->elem_vt == ValType::Float64) { rt.k = TagKind::FltListSeq; rt.exact_tp = hv->exact_tp; rt.evt = ValType::Float64; }
                                        else if (hv->elem_vt == ValType::Int64) { rt.k = TagKind::IntListSeq; rt.exact_tp = hv->exact_tp; rt.evt = ValType::Int64; }
                                        else {
                                            rt.exact_tp = hv->exact_tp;
                                            rt.sample_inst = hv->sample_inst;
                                            rt.proven_schema = hv->proven_schema;
                                            rt.evt = hv->elem_vt;
                                        }
                                    }
                                } else if (recv.proven_schema && recv.exact_tp && cls_attr_scalars) {
                                    if (const ValType* fv = cls_attr_scalars->find(ClsAttrKey{recv.exact_tp, an})) {
                                        if (*fv == ValType::Float64) rt.k = TagKind::Flt;
                                        else if (*fv == ValType::Int64) rt.k = TagKind::Int;
                                        else if (*fv == ValType::Bool) rt.k = TagKind::Bool;
                                    }
                                }
                            } else if (an == "sin" || an == "cos" || an == "sqrt" ||
                                       an == "exp" || an == "log" || an == "fabs" ||
                                       an == "tan" || an == "hypot" || an == "atan2" ||
                                       an == "pow") {
                                rt.k = TagKind::LibmFn;
                            }
                        }
                    }
                    push_t(rt);
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                }
                case LOAD_SUPER_ATTR: {
                    (void)pop_t(); (void)pop_t(); (void)pop_t();
                    push_t({TagKind::Obj});
                    if (a & 1) push_t({TagKind::NullPad});
                    break;
                }
                case STORE_ATTR:
                    (void)pop_t(); (void)pop_t(); break;
                case STORE_SUBSCR:
                    (void)pop_t(); (void)pop_t(); (void)pop_t(); break;
                case STORE_SLICE:
                    (void)pop_t(); (void)pop_t(); (void)pop_t(); (void)pop_t(); break;
                case BUILD_SLICE: {
                    for (int i = 0; i < a; ++i) (void)pop_t();
                    push_t({TagKind::Obj});
                    break;
                }
                case BUILD_TUPLE: {
                    for (int i = 0; i < a; ++i) (void)pop_t();
                    Tag tt{TagKind::Obj}; tt.exact_tp = &PyTuple_Type;
                    push_t(tt);
                    break;
                }
                case BUILD_LIST: {
                    Tag e0{TagKind::Obj};
                    for (int i = 0; i < a; ++i) e0 = pop_t();
                    Tag lt{TagKind::Obj}; lt.exact_tp = &PyList_Type;
                    if (a == 1) {
                        if (e0.k == TagKind::Int) lt.k = TagKind::SingleIntList;
                        else if (e0.k == TagKind::Flt) lt.k = TagKind::SingleFltList;
                        else if (e0.k == TagKind::Bool) { lt.k = TagKind::SingleBoolList; lt.evt = ValType::Bool; }
                        else lt.k = TagKind::SingleObjList;
                    }
                    push_t(lt);
                    break;
                }
                case BUILD_SET: {
                    for (int i = 0; i < a; ++i) (void)pop_t();
                    Tag st_t{TagKind::Obj}; st_t.exact_tp = &PySet_Type;
                    push_t(st_t);
                    break;
                }
                case BUILD_MAP: {
                    for (int i = 0; i < a * 2; ++i) (void)pop_t();
                    Tag mt{TagKind::Obj}; mt.exact_tp = &PyDict_Type;
                    push_t(mt);
                    break;
                }
                case LIST_APPEND: case SET_ADD:
                    (void)pop_t(); break;
                case MAP_ADD:
                    (void)pop_t(); (void)pop_t(); break;
                case CALL_INTRINSIC_1: {
                    Tag x = pop_t();
                    push_t(a == 5 ? x : Tag{TagKind::Obj});
                    break;
                }
                case CALL: case CALL_KW: {
                    if (b == CALL_KW) (void)pop_t();
                    bool all_int = true, all_num = true, any_flt = false;
                    Tag a0{TagKind::Obj};
                    for (int i = 0; i < a; ++i) {
                        Tag at = pop_t();
                        if (i == a - 1) a0 = at;
                        all_int &= (at.k == TagKind::Int || at.k == TagKind::Bool);
                        all_num &= (at.k == TagKind::Int || at.k == TagKind::Flt || at.k == TagKind::Bool);
                        any_flt |= (at.k == TagKind::Flt);
                    }
                    (void)pop_t(); // self/null
                    Tag ft = pop_t();
                    if (b == CALL && ft.k == TagKind::RangeFn && a >= 1 && a <= 3 && all_int)
                        push_t({TagKind::RangeSeq, -1, 0, 0, ValType::Int64, &PyRange_Type});
                    else if (b == CALL && ft.k == TagKind::ListFn && a == 1 && (a0.k == TagKind::RangeSeq || a0.k == TagKind::IntListSeq))
                        push_t({TagKind::IntListSeq, -1, 0, 0, ValType::Int64, &PyList_Type});
                    else if (b == CALL && ft.k == TagKind::EnumFn && a == 1 && (a0.k == TagKind::FltListSeq || (a0.k == TagKind::Tensor && a0.r_rem == 1 && a0.evt == ValType::Float64)))
                        push_t({TagKind::EnumFltSeq});
                    else if (b == CALL && ft.k == TagKind::EnumFn && a == 1 && (a0.k == TagKind::IntListSeq || a0.k == TagKind::RangeSeq || (a0.k == TagKind::Tensor && a0.r_rem == 1 && a0.evt != ValType::Float64)))
                        push_t({TagKind::EnumIntSeq});
                    else if (b == CALL && ft.k == TagKind::LibmFn && all_num) push_t({TagKind::Flt});
                    else if (b == CALL && ft.k == TagKind::IntFn && a == 1 && all_int) push_t({TagKind::Int});
                    else if (b == CALL && ft.k == TagKind::BoolFn && a == 1) push_t({TagKind::Bool});
                    else if (b == CALL && ft.k == TagKind::IsInstFn && a == 2) push_t({TagKind::Bool});
                    else if (b == CALL && ft.k == TagKind::LenFn && a == 1) push_t({TagKind::Int});
                    else if (b == CALL && ft.k == TagKind::AbsFn && a == 1 && all_num) push_t({any_flt ? TagKind::Flt : TagKind::Int});
                    else if (b == CALL && ft.k == TagKind::MinMaxFn && a == 2 && all_num) push_t({any_flt ? TagKind::Flt : TagKind::Int});
                    else if (b == CALL && ft.k == TagKind::CtorFn && ft.exact_tp) {
                        Tag ct{TagKind::Obj}; ct.exact_tp = ft.exact_tp;
                        push_t(ct);
                    } else push_t({TagKind::Obj});
                    break;
                }
                case GET_ITER: {
                    Tag sq = pop_t();
                    Tag elem{TagKind::Obj};
                    if (sq.k == TagKind::RangeSeq || sq.k == TagKind::IntListSeq || sq.k == TagKind::SingleIntList) elem.k = TagKind::Int;
                    else if (sq.k == TagKind::FltListSeq || sq.k == TagKind::SingleFltList) elem.k = TagKind::Flt;
                    else if (sq.k == TagKind::Tensor && sq.r_rem == 1) {
                        elem.k = (sq.evt == ValType::Float64) ? TagKind::Flt : (sq.evt == ValType::Bool ? TagKind::Bool : TagKind::Int);
                    } else if (sq.k == TagKind::EnumFltSeq || sq.k == TagKind::EnumIntSeq) elem = sq;
                    else if (sq.exact_tp == &PyList_Type && sq.proven_schema && sq.sample_inst) {
                        elem.exact_tp = reinterpret_cast<PyTypeObject*>(sq.sample_inst);
                        elem.proven_schema = true;
                    }
                    (void)loop_iter_tags.push_back(elem);
                    push_t(elem); push_t({TagKind::NullPad});
                    break;
                }
                case FOR_ITER:
                    push_t(loop_iter_tags.empty() ? Tag{TagKind::Obj} : loop_iter_tags.back());
                    break;
                case BINARY_SLICE: {
                    (void)pop_t(); (void)pop_t();
                    Tag ct = pop_t();
                    if (ct.k == TagKind::IntListSeq || ct.k == TagKind::FltListSeq) push_t(ct);
                    else if (ct.exact_tp == &PyList_Type) {
                        Tag lt{TagKind::Obj}; lt.exact_tp = &PyList_Type; lt.evt = ct.evt;
                        lt.proven_schema = ct.proven_schema; lt.sample_inst = ct.sample_inst;
                        push_t(lt);
                    } else push_t({TagKind::Obj});
                    break;
                }
                case UNPACK_SEQUENCE: {
                    Tag sq = pop_t();
                    if (a == 2 && sq.k == TagKind::EnumFltSeq) { push_t({TagKind::Flt}); push_t({TagKind::Int}); }
                    else if (a == 2 && sq.k == TagKind::EnumIntSeq) { push_t({TagKind::Int}); push_t({TagKind::Int}); }
                    else { for (int i = 0; i < a; ++i) push_t({TagKind::Obj}); }
                    break;
                }
                case BINARY_OP: {
                    Tag rt = pop_t(), lt = pop_t();
                    int bop = (a >= 13 && a <= 25) ? (a - 13) : a;
                    const uint8_t rop = ins.raw_op;
                    if (a == 26) {
                        if (lt.k == TagKind::Tensor) {
                            if (lt.r_rem > 1) push_t({TagKind::Tensor, lt.tid, uint8_t(lt.r_rem - 1), uint8_t(lt.ax + 1), lt.evt});
                            else push_t({lt.evt == ValType::Float64 ? TagKind::Flt : (lt.evt == ValType::Bool ? TagKind::Bool : TagKind::Int)});
                        } else if (lt.k == TagKind::FltListSeq || lt.k == TagKind::SingleFltList) {
                            push_t({TagKind::Flt});
                        } else if (lt.k == TagKind::IntListSeq || lt.k == TagKind::SingleIntList) {
                            push_t({TagKind::Int});
                        } else if (lt.evt == ValType::Bool) {
                            push_t({TagKind::Bool});
                        } else if (lt.exact_tp == &PyList_Type && lt.proven_schema && lt.sample_inst &&
                                   (rt.k == TagKind::Int || rt.k == TagKind::Bool)) {
                            Tag et{TagKind::Obj};
                            et.exact_tp = reinterpret_cast<PyTypeObject*>(lt.sample_inst);
                            et.proven_schema = true;
                            push_t(et);
                        } else {
                            push_t({TagKind::Obj});
                        }
                    } else if (bop == 5 && (rt.k == TagKind::Int || rt.k == TagKind::Bool) &&
                               (lt.k == TagKind::SingleIntList || lt.k == TagKind::SingleFltList || lt.k == TagKind::SingleBoolList || lt.k == TagKind::SingleObjList)) {
                        if (lt.k == TagKind::SingleIntList) push_t({TagKind::IntListSeq, -1, 0, 0, ValType::Int64, &PyList_Type});
                        else if (lt.k == TagKind::SingleFltList) push_t({TagKind::FltListSeq, -1, 0, 0, ValType::Float64, &PyList_Type});
                        else {
                            Tag lst_t{TagKind::Obj}; lst_t.exact_tp = &PyList_Type;
                            if (lt.k == TagKind::SingleBoolList) lst_t.evt = ValType::Bool;
                            push_t(lst_t);
                        }
                    } else if (rop == BINARY_OP_ADD_FLOAT || rop == BINARY_OP_SUBTRACT_FLOAT || rop == BINARY_OP_MULTIPLY_FLOAT) {
                        push_t({TagKind::Flt});
                    } else if ((lt.k == TagKind::Int || lt.k == TagKind::Bool) && (rt.k == TagKind::Int || rt.k == TagKind::Bool)) {
                        if (bop == 11) push_t({TagKind::Flt});
                        else if (bop == 0 || bop == 1 || bop == 2 || bop == 3 || bop == 5 || bop == 6 || bop == 7 || bop == 9 || bop == 10 || bop == 12)
                            push_t({(lt.k == TagKind::Bool && rt.k == TagKind::Bool && (bop == 1 || bop == 7 || bop == 12)) ? TagKind::Bool : TagKind::Int});
                        else push_t({TagKind::Obj});
                    } else if ((lt.k == TagKind::Flt || lt.k == TagKind::Int || lt.k == TagKind::Bool) &&
                               (rt.k == TagKind::Flt || rt.k == TagKind::Int || rt.k == TagKind::Bool) &&
                               (bop == 0 || bop == 2 || bop == 5 || bop == 8 || bop == 10 || bop == 11)) {
                        push_t({TagKind::Flt});
                    } else {
                        push_t({TagKind::Obj});
                    }
                    break;
                }
                case COMPARE_OP: (void)pop_t(); (void)pop_t(); push_t({(a & 16) ? TagKind::Bool : TagKind::Obj}); break;
                case IS_OP: case CONTAINS_OP: (void)pop_t(); (void)pop_t(); push_t({TagKind::Bool}); break;
                case UNARY_NOT: case TO_BOOL: (void)pop_t(); push_t({TagKind::Bool}); break;
                case UNARY_NEGATIVE: { Tag x = pop_t(); push_t({(x.k == TagKind::Int || x.k == TagKind::Flt) ? x.k : TagKind::Obj}); break; }
                case UNARY_INVERT: { Tag x = pop_t(); push_t({(x.k == TagKind::Int || x.k == TagKind::Bool) ? TagKind::Int : TagKind::Obj}); break; }
                case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
                    (void)pop_t(); break;
                case RETURN_VALUE: case RAISE_VARARGS:
                    st.clear(); break;
                default:
                    st.clear();
                    break;
            }
        }
        if (pass == 0) {
            for (int k = int(param_homes.size()); k < nloc; ++k)
                if (force_ps[size_t(k)]) out_h[size_t(k)].kind = HomeKind::PySlot;
        }
    }
    for (int k = int(param_homes.size()); k < nloc; ++k) {
        if (out_h[size_t(k)].kind == HomeKind::None || force_ps[size_t(k)]) {
            out_h[size_t(k)].kind = HomeKind::PySlot;
        } else if (out_h[size_t(k)].kind == HomeKind::PySlot && !frame_can_drop_heap_refs && !force_ps[size_t(k)]) {
#if !defined(Py_GIL_DISABLED)
            // Pure pointer-traversal local in a frame that never drops heap references:
            // keep in a machine register (`BorrowedObj`) with zero refcount writes!
            out_h[size_t(k)].kind = HomeKind::BorrowedObj;
#endif
        }
    }
    return out_h;
}

} // namespace v16::detail
