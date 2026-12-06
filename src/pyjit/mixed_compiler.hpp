#pragma once

// ============================================================================
// Pass 3 Core State: Bytecode Liveness, Canonical Homes & Value Lowering
// ============================================================================

#include "ssa_values.hpp"

namespace fulmen::pyjit::detail {

enum class HomeKind : uint8_t { None = 0, Int64, Float64, Bool, BorrowedObj, PySlot };

struct LocalHome {
    HomeKind kind = HomeKind::None;
    uint16_t vreg = kInvalidVReg; // For Int64 / Float64 / Bool / BorrowedObj
    int pyslot = -1;              // For PySlot
    PyObject* known_const = nullptr;
    PyTypeObject* exact_tp = nullptr;
    PyObject* sample_inst = nullptr;
    ValType elem_vt = ValType::Unknown;
};

struct BytecodeCfg {
    uint64_t all_defs = 0;
    uint64_t multi_defs = 0;
    std::unordered_map<Py_ssize_t, uint64_t> live_in;
    std::unordered_set<Py_ssize_t> join_pcs;
    std::unordered_set<Py_ssize_t> loop_headers;
};

inline BytecodeCfg analyze_bytecode_cfg(PyCodeObject* co) {
    BytecodeCfg cfg;
    const Py_ssize_t len = Py_SIZE(co);
    struct Node {
        Py_ssize_t pc = 0;
        uint64_t use_m = 0, def_m = 0;
        std::array<Py_ssize_t, 2> succ{-1, -1};
    };
    std::vector<Node> nodes;
    std::unordered_map<Py_ssize_t, size_t> pc2idx;
    std::unordered_map<Py_ssize_t, int> pred_cnt;

    rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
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
            cfg.join_pcs.insert(npc + a);
        } else if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) {
            nd.succ[0] = npc - a;
            cfg.join_pcs.insert(npc - a);
            cfg.loop_headers.insert(npc - a);
        } else if (b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE ||
                   b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE || b == FOR_ITER) {
            nd.succ[0] = npc;
            nd.succ[1] = npc + a;
            cfg.join_pcs.insert(npc + a);
        } else if (npc < len) {
            nd.succ[0] = npc;
        }
        for (Py_ssize_t s : nd.succ) if (s >= 0) ++pred_cnt[s];
        cfg.multi_defs |= (cfg.all_defs & nd.def_m);
        cfg.all_defs |= nd.def_m;
        pc2idx[pc] = nodes.size();
        nodes.push_back(nd);
        return true;
    });
    for (const auto& kv : pred_cnt) if (kv.second > 1) cfg.join_pcs.insert(kv.first);

    std::vector<uint64_t> lin(nodes.size(), 0);
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t i = nodes.size(); i-- > 0;) {
            uint64_t out = 0;
            for (Py_ssize_t s : nodes[i].succ)
                if (s >= 0) if (auto it = pc2idx.find(s); it != pc2idx.end()) out |= lin[it->second];
            uint64_t nin = nodes[i].use_m | (out & ~nodes[i].def_m);
            if (nin != lin[i]) { lin[i] = nin; chg = true; }
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) cfg.live_in[nodes[i].pc] = lin[i];
    return cfg;
}

inline std::vector<HomeKind> infer_all_home_kinds(PyFunctionObject* fn, PyCodeObject* co,
                                                  const std::vector<bool>& flt_acc,
                                                  const std::vector<LocalHome>& param_homes) {
    const int nloc = co->co_nlocalsplus;
    std::vector<HomeKind> hk(static_cast<size_t>(nloc), HomeKind::None);
    std::vector<bool> force_ps(static_cast<size_t>(nloc), false);
    for (size_t i = 0; i < param_homes.size() && i < size_t(nloc); ++i) hk[i] = param_homes[i].kind;

    std::vector<rt::DecodedBc> dec;
    rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        const int a = ins.arg;
        if ((b == LOAD_FAST_CHECK || b == LOAD_FAST_AND_CLEAR) && a >= 0 && a < nloc) force_ps[size_t(a)] = true;
        if (b == STORE_FAST_STORE_FAST) {
            int s0 = (a >> 4) & 0xF, s1 = a & 0xF;
            if (s0 < nloc) force_ps[size_t(s0)] = true;
            if (s1 < nloc) force_ps[size_t(s1)] = true;
        }
        dec.push_back(ins);
        return true;
    });

    for (int k = int(param_homes.size()); k < nloc; ++k)
        if (!force_ps[size_t(k)] && k < int(flt_acc.size()) && flt_acc[size_t(k)]) hk[size_t(k)] = HomeKind::Float64;

    auto join_hk = [](HomeKind x, HomeKind y) -> HomeKind {
        if (x == HomeKind::BorrowedObj) x = HomeKind::PySlot;
        if (y == HomeKind::BorrowedObj) y = HomeKind::PySlot;
        if (x == HomeKind::None) return y;
        if (y == HomeKind::None || x == y) return x;
        if ((x == HomeKind::Float64 && y == HomeKind::Int64) || (x == HomeKind::Int64 && y == HomeKind::Float64))
            return HomeKind::Float64;
        return HomeKind::PySlot;
    };

    enum class Tag : uint8_t { Int = 0, Flt, Bool, Obj, RangeFn, RangeSeq, FltListSeq, IntListSeq, LibmFn, NullPad };
    auto hk_to_tag = [](HomeKind k) -> Tag {
        if (k == HomeKind::Int64) return Tag::Int;
        if (k == HomeKind::Float64) return Tag::Flt;
        if (k == HomeKind::Bool) return Tag::Bool;
        return Tag::Obj;
    };
    auto tag_to_hk = [](Tag t) -> HomeKind {
        if (t == Tag::Int) return HomeKind::Int64;
        if (t == Tag::Flt) return HomeKind::Float64;
        if (t == Tag::Bool) return HomeKind::Bool;
        return HomeKind::PySlot;
    };

    for (int pass = 0; pass < 3; ++pass) {
        std::vector<Tag> st;
        std::vector<Tag> loop_iter_tags;
        auto pop_t = [&]() -> Tag {
            if (st.empty()) return Tag::Obj;
            Tag t = st.back(); st.pop_back(); return t;
        };
        auto read_t = [&](int s) -> Tag {
            if (s < 0 || s >= nloc || force_ps[size_t(s)]) return Tag::Obj;
            if (s < int(param_homes.size())) {
                if (param_homes[size_t(s)].elem_vt == ValType::Float64) return Tag::FltListSeq;
                if (param_homes[size_t(s)].elem_vt == ValType::Int64)   return Tag::IntListSeq;
            }
            HomeKind k = hk[size_t(s)];
            if (k == HomeKind::None) return (pass == 0) ? Tag::Int : Tag::Obj;
            return hk_to_tag(k);
        };
        bool prev_small_shift = false;
        for (const auto& ins : dec) {
            const uint8_t b = ins.base_op;
            const int a = ins.arg;
            bool cur_small_shift = false;
            switch (b) {
                case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: break;
                case PUSH_NULL: st.push_back(Tag::NullPad); break;
                case POP_TOP: (void)pop_t(); break;
                case END_FOR: (void)pop_t(); break;
                case POP_ITER: (void)pop_t(); (void)pop_t(); if (!loop_iter_tags.empty()) loop_iter_tags.pop_back(); break;
                case COPY: st.push_back((a > 0 && int(st.size()) >= a) ? st[st.size() - size_t(a)] : Tag::Obj); break;
                case SWAP: if (a >= 2 && int(st.size()) >= a) std::swap(st.back(), st[st.size() - size_t(a)]); break;
                case LOAD_SMALL_INT:
                    st.push_back(Tag::Int);
                    cur_small_shift = (a >= 0 && a <= 30);
                    break;
                case LOAD_CONST: {
                    PyObject* c = (a < PyTuple_GET_SIZE(co->co_consts)) ? PyTuple_GET_ITEM(co->co_consts, a) : nullptr;
                    if (c && PyBool_Check(c)) st.push_back(Tag::Bool);
                    else if (c && PyFloat_CheckExact(c)) st.push_back(Tag::Flt);
                    else if (c && PyLong_CheckExact(c)) {
                        int ov = 0; long long iv = PyLong_AsLongLongAndOverflow(c, &ov);
                        st.push_back(ov ? Tag::Obj : Tag::Int);
                        cur_small_shift = (!ov && iv >= 0 && iv <= 30);
                    } else st.push_back(Tag::Obj);
                    break;
                }
                case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
                    st.push_back(read_t(a)); break;
                case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
                    st.push_back(read_t((a >> 4) & 0xF)); st.push_back(read_t(a & 0xF)); break;
                case STORE_FAST: {
                    Tag vt = pop_t();
                    if (a >= int(param_homes.size()) && a < nloc)
                        hk[size_t(a)] = force_ps[size_t(a)] ? HomeKind::PySlot : join_hk(hk[size_t(a)], tag_to_hk(vt));
                    break;
                }
                case STORE_FAST_LOAD_FAST: {
                    Tag vt = pop_t();
                    int s = (a >> 4) & 0xF;
                    if (s >= int(param_homes.size()) && s < nloc)
                        hk[size_t(s)] = force_ps[size_t(s)] ? HomeKind::PySlot : join_hk(hk[size_t(s)], tag_to_hk(vt));
                    st.push_back(read_t(a & 0xF));
                    break;
                }
                case LOAD_GLOBAL: {
                    Tag gt = Tag::Obj;
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                        if (PyUnicode_CompareWithASCIIString(nm, "range") == 0) gt = Tag::RangeFn;
                        else if (PyUnicode_CompareWithASCIIString(nm, "float") == 0) gt = Tag::LibmFn;
                        else if (fn && fn->func_globals) {
                            PyObject* g = PyDict_GetItemWithError(fn->func_globals, nm); PyErr_Clear();
                            int ar = 0;
                            if (g && identify_libm(g, ar) != LibmId::None) gt = Tag::LibmFn;
                        }
                    }
                    st.push_back(gt);
                    if (a & 1) st.push_back(Tag::NullPad);
                    break;
                }
                case LOAD_ATTR: {
                    Tag ot = pop_t();
                    Tag rt = Tag::Obj;
                    if ((a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        const char* an = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1));
                        if (an && (!std::strcmp(an, "sin") || !std::strcmp(an, "cos") || !std::strcmp(an, "sqrt") ||
                                   !std::strcmp(an, "exp") || !std::strcmp(an, "log") || !std::strcmp(an, "fabs") ||
                                   !std::strcmp(an, "tan") || !std::strcmp(an, "hypot") || !std::strcmp(an, "atan2") ||
                                   !std::strcmp(an, "pow")))
                            rt = Tag::LibmFn;
                    }
                    (void)ot;
                    st.push_back(rt);
                    if (a & 1) st.push_back(Tag::NullPad);
                    break;
                }
                case CALL: case CALL_KW: {
                    if (b == CALL_KW) (void)pop_t();
                    bool all_int = true, all_num = true;
                    Tag a0 = Tag::Obj;
                    for (int i = 0; i < a; ++i) {
                        Tag at = pop_t();
                        if (i == a - 1) a0 = at;
                        all_int &= (at == Tag::Int || at == Tag::Bool);
                        all_num &= (at == Tag::Int || at == Tag::Flt || at == Tag::Bool);
                    }
                    (void)pop_t(); // self/null
                    Tag ft = pop_t();
                    if (b == CALL && ft == Tag::RangeFn && a >= 1 && a <= 3 && all_int) st.push_back(Tag::RangeSeq);
                    else if (b == CALL && ft == Tag::LibmFn && all_num) st.push_back(Tag::Flt);
                    else { (void)a0; st.push_back(Tag::Obj); }
                    break;
                }
                case GET_ITER: {
                    Tag sq = pop_t();
                    Tag elem = (sq == Tag::RangeSeq || sq == Tag::IntListSeq) ? Tag::Int
                             : (sq == Tag::FltListSeq) ? Tag::Flt : Tag::Obj;
                    loop_iter_tags.push_back(elem);
                    st.push_back(elem); st.push_back(Tag::NullPad);
                    break;
                }
                case FOR_ITER:
                    st.push_back(loop_iter_tags.empty() ? Tag::Obj : loop_iter_tags.back());
                    break;
                case BINARY_OP: {
                    Tag rt = pop_t(), lt = pop_t();
                    int bop = (a >= 13 && a <= 25) ? (a - 13) : a;
                    if (a == 26) {
                        st.push_back(lt == Tag::FltListSeq ? Tag::Flt : (lt == Tag::IntListSeq ? Tag::Int : Tag::Obj));
                    } else if ((lt == Tag::Int || lt == Tag::Bool) && (rt == Tag::Int || rt == Tag::Bool)) {
                        if (bop == 11) st.push_back(Tag::Flt);
                        else if (bop == 3) st.push_back(prev_small_shift ? Tag::Int : Tag::Obj);
                        else if (bop == 0 || bop == 1 || bop == 2 || bop == 5 || bop == 6 || bop == 7 || bop == 9 || bop == 10 || bop == 12)
                            st.push_back((lt == Tag::Bool && rt == Tag::Bool && (bop == 1 || bop == 7 || bop == 12)) ? Tag::Bool : Tag::Int);
                        else st.push_back(Tag::Obj);
                    } else if ((lt == Tag::Flt || lt == Tag::Int || lt == Tag::Bool) &&
                               (rt == Tag::Flt || rt == Tag::Int || rt == Tag::Bool) &&
                               (bop == 0 || bop == 2 || bop == 5 || bop == 8 || bop == 10 || bop == 11)) {
                        st.push_back(Tag::Flt);
                    } else {
                        st.push_back(Tag::Obj);
                    }
                    break;
                }
                case COMPARE_OP: (void)pop_t(); (void)pop_t(); st.push_back((a & 16) ? Tag::Bool : Tag::Obj); break;
                case IS_OP: case CONTAINS_OP: (void)pop_t(); (void)pop_t(); st.push_back(Tag::Bool); break;
                case UNARY_NOT: case TO_BOOL: (void)pop_t(); st.push_back(Tag::Bool); break;
                case UNARY_NEGATIVE: { Tag x = pop_t(); st.push_back((x == Tag::Int || x == Tag::Flt) ? x : Tag::Obj); break; }
                case UNARY_INVERT: { Tag x = pop_t(); st.push_back((x == Tag::Int || x == Tag::Bool) ? Tag::Int : Tag::Obj); break; }
                case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
                    (void)pop_t(); break;
                default:
                    st.clear();
                    break;
            }
            prev_small_shift = cur_small_shift;
        }
        if (pass == 0) {
            // Reset uninitialized `None` locals before pass 1 confirms fixed point without optimistic self-seed
            for (int k = int(param_homes.size()); k < nloc; ++k)
                if (force_ps[size_t(k)]) hk[size_t(k)] = HomeKind::PySlot;
        }
    }
    for (int k = int(param_homes.size()); k < nloc; ++k)
        if (hk[size_t(k)] == HomeKind::None || force_ps[size_t(k)]) hk[size_t(k)] = HomeKind::PySlot;
    return hk;
}

} // namespace fulmen::pyjit::detail
