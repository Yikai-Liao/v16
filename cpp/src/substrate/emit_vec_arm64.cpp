// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

namespace v16::substrate::detail {

namespace {

inline void emit_neon_select(Arm64Emitter& e, uint8_t d, uint8_t mask, uint8_t a,
                             uint8_t b) noexcept {
    const auto mb = static_cast<uint32_t>(mask);
    const auto ab = static_cast<uint32_t>(a);
    const auto bb = static_cast<uint32_t>(b);
    if (d == mask) {
        e.emit32(0x6E601C00u | (bb << 16) | (ab << 5) | d, "bsl.16b");
    } else if (d == b) {
        e.emit32(0x6EA01C00u | (mb << 16) | (ab << 5) | d, "bit.16b");
    } else if (d == a) {
        e.emit32(0x6EE01C00u | (mb << 16) | (bb << 5) | d, "bif.16b");
    } else {
        e.mov_v(d, mask);
        e.emit32(0x6E601C00u | (bb << 16) | (ab << 5) | d, "bsl.16b");
    }
}

} // namespace

void emit_vec_arm64(Arm64Emitter& e, const MachInst& ins) noexcept {
    const auto elem = static_cast<VecElem>(ins.aux);
    auto dst_v = [&](uint8_t sc = 16u) noexcept -> uint8_t {
        return e.plan.vregs[ins.dst].spilled ? sc : e.plan.vregs[ins.dst].phys_reg;
    };

    switch (ins.op) {
        case MachOp::VecMov: {
            e.st_v(ins.dst, e.ld_v(ins.lhs, 16u));
            break;
        }
        case MachOp::VecLoad: {
            const uint8_t base = e.ld_g(ins.lhs, 16u);
            const uint8_t d = dst_v(16u);
            e.emit_mem(0x3DC00000u, 0x3CC00000u, 4, d, base, ins.imm32, "ldr q");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecStore: {
            const uint8_t base = e.ld_g(ins.lhs, 16u);
            const uint8_t v = e.ld_v(ins.rhs, 16u);
            e.emit_mem(0x3D800000u, 0x3C800000u, 4, v, base, ins.imm32, "str q");
            break;
        }
        case MachOp::VecSplat: {
            if (e.plan.is_remat(ins.dst)) break;
            const uint8_t d = dst_v(16u);
            const auto db = static_cast<uint32_t>(d);
            if (ins.lhs == kInvalidVReg) {
                e.emit32(0x6E201C00u | (db << 16) | (db << 5) | d, "eor.16b zero");
            } else if (elem == VecElem::F64) {
                const auto fa = static_cast<uint32_t>(e.ld_f(ins.lhs, 16u));
                e.emit32(0x4E080400u | (fa << 5) | d, "dup.2d v[0]");
            } else {
                const auto ga = static_cast<uint32_t>(e.ld_g(ins.lhs, 16u));
                e.emit32(0x4E080C00u | (ga << 5) | d, "dup.2d gpr");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAdd: {
            const auto a = static_cast<uint32_t>(e.ld_v(ins.lhs, 16u));
            const auto b = static_cast<uint32_t>(e.ld_v(ins.rhs, 17u));
            const uint8_t d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x4E60D400u | (b << 16) | (a << 5) | d, "fadd.2d");
            } else {
                e.emit32(0x4EE08400u | (b << 16) | (a << 5) | d, "add.2d");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSub: {
            const auto a = static_cast<uint32_t>(e.ld_v(ins.lhs, 16u));
            const auto b = static_cast<uint32_t>(e.ld_v(ins.rhs, 17u));
            const uint8_t d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x4EE0D400u | (b << 16) | (a << 5) | d, "fsub.2d");
            } else {
                e.emit32(0x6EE08400u | (b << 16) | (a << 5) | d, "sub.2d");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMul: {
            const auto a = static_cast<uint32_t>(e.ld_v(ins.lhs, 16u));
            const auto b = static_cast<uint32_t>(e.ld_v(ins.rhs, 17u));
            const uint8_t d = dst_v(16u);
            e.emit32(0x6E60DC00u | (b << 16) | (a << 5) | d, "fmul.2d");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecDiv: {
            const auto a = static_cast<uint32_t>(e.ld_v(ins.lhs, 16u));
            const auto b = static_cast<uint32_t>(e.ld_v(ins.rhs, 17u));
            const uint8_t d = dst_v(16u);
            e.emit32(0x6E60FC00u | (b << 16) | (a << 5) | d, "fdiv.2d");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMin:
        case MachOp::VecMax: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            const uint8_t b = e.ld_v(ins.rhs, 17u);
            const uint8_t d = dst_v(16u);
            const bool is_min = (ins.op == MachOp::VecMin);
            if (e.opts.allow_fp_reassoc) {
                const uint32_t opc = is_min ? 0x4EE0C400u : 0x4E60C400u;
                e.emit32(opc | (static_cast<uint32_t>(b) << 16) |
                             (static_cast<uint32_t>(a) << 5) | d,
                         is_min ? "fminnm.2d" : "fmaxnm.2d");
            } else {
                // Strict IEEE-754 parity with x86 minpd/maxpd: `(a < b) ? a : b` / `(a > b) ? a : b`.
                const auto cmp_l = static_cast<uint32_t>(is_min ? b : a);
                const auto cmp_r = static_cast<uint32_t>(is_min ? a : b);
                if (d != a && d != b) {
                    e.emit32(0x6EE0E400u | (cmp_r << 16) | (cmp_l << 5) | d, "fcmgt.2d");
                    e.emit32(0x6E601C00u | (static_cast<uint32_t>(b) << 16) |
                                 (static_cast<uint32_t>(a) << 5) | d,
                             "bsl.16b");
                } else {
                    const uint8_t mreg = (a == 16u || b == 16u) ? 26u : 16u;
                    e.emit32(0x6EE0E400u | (cmp_r << 16) | (cmp_l << 5) | mreg, "fcmgt.2d");
                    emit_neon_select(e, d, mreg, a, b);
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecFma: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            const uint8_t b = e.ld_v(ins.rhs, 17u);
            const uint8_t acc = e.ld_v(ins.fn_vreg, 26u);
            const uint8_t d = dst_v(26u);
            const uint32_t opc = (ins.pad_ == 1u) ? 0x4EE0CC00u : 0x4E60CC00u;
            const char* mn = (ins.pad_ == 1u) ? "fmls.2d" : "fmla.2d";
            const uint32_t ab = (static_cast<uint32_t>(b) << 16) | (static_cast<uint32_t>(a) << 5);
            if (d == acc) {
                e.emit32(opc | ab | d, mn);
            } else if (d != a && d != b) {
                e.mov_v(d, acc);
                e.emit32(opc | ab | d, mn);
            } else {
                e.mov_v(26u, acc);
                e.emit32(opc | ab | 26u, mn);
                e.mov_v(d, 26u);
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecReduceAdd: {
            const auto a = static_cast<uint32_t>(e.ld_v(ins.lhs, 16u));
            const uint8_t d = e.plan.vregs[ins.dst].spilled ? 16u : e.plan.vregs[ins.dst].phys_reg;
            if (elem == VecElem::F64) {
                e.emit32(0x7E70D800u | (a << 5) | d, "faddp d, v.2d");
                if (e.plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
            } else {
                e.emit32(0x5EF1B800u | (a << 5) | 16u, "addp d16, v.2d");
                e.emit32(0x9E660000u | (16u << 5) | d, "fmov x, d16");
                if (e.plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
            }
            break;
        }
        default: break;
    }
}

} // namespace v16::substrate::detail
