#pragma once

// ============================================================================
// Runtime Highway Vector Copy-and-Patch Innermost-Loop Synthesizer
// ----------------------------------------------------------------------------
// Symbolically analyzes arbitrary innermost `for iv in range(start, stop)`
// loops over contiguous `Float64` `TensorView`s, hoists loop-invariant scalar
// & row-slice subexpressions into a stack `tape`, schedules the vector DAG onto
// `S0..S3` via Sethi-Ullman numbering (with FMA/FNMA peephole fusion), splices
// Highway register stencils in ~2 us, and leaves the existing scalar loop to
// handle the `0..3` tail elements without mask complexity.
// ============================================================================

#include "mixed_compiler.hpp"
#include "substrate/hwy_splice.hpp"

namespace v16::pyjit::detail {

struct VecDagBuilder {
    enum class Kind : uint8_t {
        InvF64 = 0, InvInt, IvOffset, RowView,
        VecLoad, VecBcast, VecNeg, VecAbs, VecSqrt,
        VecAdd, VecSub, VecMul, VecDiv, VecMin, VecMax, VecFma, VecFnma
    };

    struct Node {
        Kind kind = Kind::InvF64;
        int lhs = -1, rhs = -1, acc = -1;
        int tensor_id = -1;
        int row_key = -1;      // Distinguishes row slices of >=2D tensors
        int32_t shift = 0;     // Element offset from `iv` (e.g. `j - 1` -> -1)
        uint8_t rank_rem = 0;
        uint8_t axis_idx = 0;
        uint16_t inv_vreg = kInvalidVReg; // Pre-existing vreg if leaf local/const
        double const_f = 0.0;
        int64_t const_i = 0;
        bool has_const = false;
        uint8_t su_need = 1;
    };

    explicit VecDagBuilder(CompileArena& arena) noexcept : nodes(arena) {}

    ArenaVec<Node> nodes;

    int add_node(const Node& n) noexcept {
        int id = int(nodes.size());
        if (!nodes.push_back(n)) return -1;
        return id;
    }

    bool is_vec(int id) const noexcept {
        if (id < 0 || size_t(id) >= nodes.size()) return false;
        Kind k = nodes[size_t(id)].kind;
        return k >= Kind::VecLoad;
    }

    int ensure_vec(int id) {
        if (id < 0 || size_t(id) >= nodes.size()) return -1;
        if (is_vec(id)) return id;
        const auto& nd = nodes[size_t(id)];
        if (nd.kind != Kind::InvF64 && nd.kind != Kind::InvInt) return -1;
        Node b{};
        b.kind = Kind::VecBcast;
        b.lhs = id;
        b.su_need = 1;
        return add_node(b);
    }

    uint8_t compute_need(int id, uint8_t min_reg) {
        if (id < 0 || size_t(id) >= nodes.size()) return 99;
        auto& nd = nodes[size_t(id)];
        const uint8_t avail = uint8_t(4 - min_reg);
        if (nd.kind == Kind::VecLoad || nd.kind == Kind::VecBcast) {
            nd.su_need = 1;
            return (nd.su_need <= avail) ? nd.su_need : 99;
        }
        if (nd.kind == Kind::VecNeg || nd.kind == Kind::VecAbs || nd.kind == Kind::VecSqrt) {
            uint8_t c = compute_need(nd.lhs, min_reg);
            nd.su_need = c;
            return (c <= avail) ? c : 99;
        }
        if (nd.kind == Kind::VecFma || nd.kind == Kind::VecFnma) {
            // Evaluates `acc` into `min_reg`, then `lhs` into `min_reg+1`, `rhs` into `min_reg+2`
            if (min_reg > 1) return 99;
            uint8_t na = compute_need(nd.acc, min_reg);
            uint8_t nl = compute_need(nd.lhs, uint8_t(min_reg + 1));
            uint8_t nr = compute_need(nd.rhs, uint8_t(min_reg + 2));
            if (na > avail || nl > uint8_t(4 - (min_reg + 1)) || nr > uint8_t(4 - (min_reg + 2))) return 99;
            nd.su_need = std::max<uint8_t>({na, uint8_t(1 + nl), uint8_t(2 + nr)});
            return (nd.su_need <= avail) ? nd.su_need : 99;
        }
        // Binary op: Sethi-Ullman heavy-child-first scheduling!
        uint8_t nl_first = compute_need(nd.lhs, min_reg);
        uint8_t nr_second = compute_need(nd.rhs, uint8_t(min_reg + 1));
        uint8_t cost_lr = (nl_first <= avail && nr_second <= uint8_t(avail - 1))
            ? std::max<uint8_t>(nl_first, uint8_t(1 + nr_second)) : 99;

        uint8_t nr_first = compute_need(nd.rhs, min_reg);
        uint8_t nl_second = compute_need(nd.lhs, uint8_t(min_reg + 1));
        uint8_t cost_rl = (nr_first <= avail && nl_second <= uint8_t(avail - 1))
            ? std::max<uint8_t>(nr_first, uint8_t(1 + nl_second)) : 99;

        nd.su_need = std::min(cost_lr, cost_rl);
        return (nd.su_need <= avail) ? nd.su_need : 99;
    }

    struct TapeEntry {
        bool is_bcast_f64 = false;
        int inv_node = -1;
        int row_node = -1;
        int base_inv_node = -1; // Optional loop-invariant integer base offset (`NJ * i + j`)
        int32_t shift_elems = 0;
    };

    bool emit_schedule(int id, uint8_t dst, ArenaVec<substrate::VecStep>& steps, ArenaVec<TapeEntry>& tape) noexcept {
        using substrate::VecOp;
        if (dst > 3 || id < 0 || size_t(id) >= nodes.size()) return false;
        const Node nd = nodes[size_t(id)];
        if (nd.kind == Kind::VecLoad) {
            return steps.push_back({VecOp::LoadF64, dst, 0, 0}) &&
                   tape.push_back({false, -1, nd.lhs, nd.rhs, nd.shift});
        }
        if (nd.kind == Kind::VecBcast) {
            return steps.push_back({VecOp::BcastF64, dst, 0, 0}) &&
                   tape.push_back({true, nd.lhs, -1, -1, 0});
        }
        if (nd.kind == Kind::VecNeg || nd.kind == Kind::VecAbs || nd.kind == Kind::VecSqrt) {
            if (!emit_schedule(nd.lhs, dst, steps, tape)) return false;
            VecOp uo = (nd.kind == Kind::VecNeg) ? VecOp::NegF64 : (nd.kind == Kind::VecAbs ? VecOp::AbsF64 : VecOp::SqrtF64);
            return steps.push_back({uo, dst, dst, 0});
        }
        if (nd.kind == Kind::VecFma || nd.kind == Kind::VecFnma) {
            if (dst > 1) return false;
            if (!emit_schedule(nd.acc, dst, steps, tape)) return false;
            if (!emit_schedule(nd.lhs, uint8_t(dst + 1), steps, tape)) return false;
            if (!emit_schedule(nd.rhs, uint8_t(dst + 2), steps, tape)) return false;
            return steps.push_back({nd.kind == Kind::VecFma ? VecOp::FmaF64 : VecOp::FnmaF64, dst, uint8_t(dst + 1), uint8_t(dst + 2)});
        }

        // Binary op
        if (dst >= 3) return false;
        uint8_t nl1 = compute_need(nd.lhs, dst);
        uint8_t nr2 = compute_need(nd.rhs, uint8_t(dst + 1));
        bool can_lr = (nl1 <= uint8_t(4 - dst) && nr2 <= uint8_t(3 - dst));
        uint8_t nr1 = compute_need(nd.rhs, dst);
        uint8_t nl2 = compute_need(nd.lhs, uint8_t(dst + 1));
        bool can_rl = (nr1 <= uint8_t(4 - dst) && nl2 <= uint8_t(3 - dst));
        if (!can_lr && !can_rl) return false;

        bool do_rl = (!can_lr) || (can_rl && std::max<uint8_t>(nr1, uint8_t(1 + nl2)) < std::max<uint8_t>(nl1, uint8_t(1 + nr2)));
        VecOp bo = VecOp::AddF64;
        if (nd.kind == Kind::VecSub) bo = VecOp::SubF64;
        else if (nd.kind == Kind::VecMul) bo = VecOp::MulF64;
        else if (nd.kind == Kind::VecDiv) bo = VecOp::DivF64;
        else if (nd.kind == Kind::VecMin) bo = VecOp::MinF64;
        else if (nd.kind == Kind::VecMax) bo = VecOp::MaxF64;

        if (!do_rl) {
            if (!emit_schedule(nd.lhs, dst, steps, tape)) return false;
            if (!emit_schedule(nd.rhs, uint8_t(dst + 1), steps, tape)) return false;
            return steps.push_back({bo, dst, dst, uint8_t(dst + 1)});
        } else {
            if (!emit_schedule(nd.rhs, dst, steps, tape)) return false;
            if (!emit_schedule(nd.lhs, uint8_t(dst + 1), steps, tape)) return false;
            // Note: LHS is in `dst + 1` and RHS is in `dst`!
            return steps.push_back({bo, dst, uint8_t(dst + 1), dst});
        }
    }
};

} // namespace v16::pyjit::detail
