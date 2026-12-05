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
    std::unordered_map<Py_ssize_t, uint64_t> live_in;
    std::unordered_set<Py_ssize_t> join_pcs;
    std::unordered_set<Py_ssize_t> loop_headers;
};

inline BytecodeCfg analyze_bytecode_cfg(PyCodeObject* co) {
    BytecodeCfg cfg;
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    const Py_ssize_t len = Py_SIZE(co);
    struct Node {
        Py_ssize_t pc = 0;
        uint64_t use_m = 0, def_m = 0;
        std::array<Py_ssize_t, 2> succ{-1, -1};
    };
    std::vector<Node> nodes;
    std::unordered_map<Py_ssize_t, size_t> pc2idx;
    std::unordered_map<Py_ssize_t, int> pred_cnt;

    for (Py_ssize_t pc = 0; pc < len;) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code];
        int a = bc[pc].op.arg;
        Py_ssize_t npc = pc + 1 + _PyOpcode_Caches[b];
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
        cfg.all_defs |= nd.def_m;
        pc2idx[pc] = nodes.size();
        nodes.push_back(nd);
        pc = npc;
    }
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

inline HomeKind infer_home_kind_for_local(PyCodeObject* co, int slot, const std::vector<bool>& flt_acc,
                                          const std::vector<LocalHome>& param_homes) {
    if (slot < int(flt_acc.size()) && flt_acc[size_t(slot)]) return HomeKind::Float64;
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    const Py_ssize_t len = Py_SIZE(co);
    bool si = false, sf = false, sb = false, so = false;
    uint8_t p1 = 0, p2 = 0, p3 = 0;
    int a1 = 0, a2 = 0, a3 = 0;

    for (Py_ssize_t pc = 0; pc < len;) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code];
        int a = bc[pc].op.arg;
        auto classify_prev = [&]() {
            if (p1 == FOR_ITER) {
                // Check if preceded by `range(...)` + `GET_ITER` or typed list `GET_ITER`
                if (p2 == GET_ITER && p3 == CALL) { si = true; return; }
                if (p2 == GET_ITER && (p3 == LOAD_FAST || p3 == LOAD_FAST_BORROW) && a3 < int(param_homes.size())) {
                    if (param_homes[size_t(a3)].elem_vt == ValType::Float64) { sf = true; return; }
                    if (param_homes[size_t(a3)].elem_vt == ValType::Int64)   { si = true; return; }
                }
                so = true; return;
            }
            if (p1 == LOAD_SMALL_INT) { si = true; return; }
            if (p1 == LOAD_CONST) {
                PyObject* c = PyTuple_GET_ITEM(co->co_consts, a1);
                if (PyBool_Check(c)) sb = true;
                else if (PyFloat_CheckExact(c)) sf = true;
                else if (PyLong_CheckExact(c)) si = true;
                else so = true;
                return;
            }
            if (p1 == COMPARE_OP || p1 == IS_OP || p1 == CONTAINS_OP || p1 == UNARY_NOT || p1 == TO_BOOL) {
                sb = true; return;
            }
            if (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW) {
                if (a1 < int(param_homes.size())) {
                    HomeKind hk = param_homes[size_t(a1)].kind;
                    if (hk == HomeKind::Int64) si = true;
                    else if (hk == HomeKind::Float64) sf = true;
                    else if (hk == HomeKind::Bool) sb = true;
                    else so = true;
                    return;
                }
            }
            if (p1 == BINARY_OP) {
                int bop = (a1 >= 13 && a1 <= 25) ? (a1 - 13) : a1;
                if (bop == 11) { sf = true; return; }
                if (bop == 1 || bop == 2 || bop == 3 || bop == 6 || bop == 7 || bop == 9 || bop == 12) { si = true; return; }
                if (bop == 0 || bop == 5 || bop == 10) {
                    // Preserve float if function has float constants or float params
                    bool any_f = sf;
                    for (const auto& ph : param_homes) if (ph.kind == HomeKind::Float64) any_f = true;
                    if (!any_f) {
                        for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(co->co_consts); ++k)
                            if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, k))) any_f = true;
                    }
                    if (!any_f && !so) si = true;
                    else if (any_f && !si && !so) sf = true;
                    else so = true;
                    return;
                }
            }
            so = true;
        };

        if (b == STORE_FAST && a == slot) classify_prev();
        else if (b == STORE_FAST_LOAD_FAST && ((a >> 4) & 0xF) == slot) classify_prev();
        else if (b == STORE_FAST_STORE_FAST && (((a >> 4) & 0xF) == slot || (a & 0xF) == slot)) so = true;
        else if (b == LOAD_FAST_AND_CLEAR && a == slot) so = true;

        p3 = p2; a3 = a2; p2 = p1; a2 = a1; p1 = b; a1 = a;
        pc += 1 + _PyOpcode_Caches[b];
    }

    if (so) return HomeKind::PySlot;
    if (sf && !sb) return HomeKind::Float64;
    if (si && !sf && !sb) return HomeKind::Int64;
    if (sb && !si && !sf) return HomeKind::Bool;
    return HomeKind::PySlot;
}

} // namespace fulmen::pyjit::detail
