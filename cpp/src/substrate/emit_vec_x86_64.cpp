// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

namespace v16::substrate::detail {

namespace {

inline void emit_x64_bin_vec(X64Emitter& e, bool avx2, uint8_t op, uint8_t d, uint8_t a, uint8_t b,
                             const char* m) noexcept {
    if (avx2) {
        e.vex_rr(true, 1u, 1u, false, op, d, a, b, m);
    } else {
        if (d != a) {
            if (d == b) {
                e.mov_v(15u, b);
                b = 15u;
            }
            e.mov_v(d, a);
        }
        e.sse_rr(0x66u, false, op, d, b, m);
    }
}

} // namespace

void emit_vec_x86_64(X64Emitter& e, const MachInst& ins) noexcept {
    const bool avx2 = (e.opts.simd_mode == SimdMode::Avx2_256);
    const auto elem = static_cast<VecElem>(ins.aux);
    auto dst_v = [&](uint8_t sc = 14u) noexcept -> uint8_t {
        return e.plan.vregs[ins.dst].spilled ? sc : e.plan.vregs[ins.dst].phys_reg;
    };

    switch (ins.op) {
        case MachOp::VecMov: {
            e.st_v(ins.dst, e.ld_v(ins.lhs, 14u));
            break;
        }
        case MachOp::VecLoad: {
            const uint8_t base = e.ld_g(ins.lhs, 10u);
            const uint8_t d = dst_v(14u);
            if (avx2) {
                e.vex_mem(true, 1u, 1u, false, 0x10u, d, 0u, base, ins.imm32, "vmovupd ymm,[m]");
            } else {
                e.emit_mem(0, false, false, 0x0F, 0x10u, true, d, base, ins.imm32,
                           "movups xmm,[m]");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecStore: {
            const uint8_t base = e.ld_g(ins.lhs, 10u);
            const uint8_t v = e.ld_v(ins.rhs, 14u);
            if (avx2) {
                e.vex_mem(true, 1u, 1u, false, 0x11u, v, 0u, base, ins.imm32, "vmovupd [m],ymm");
            } else {
                e.emit_mem(0, false, false, 0x0F, 0x11u, true, v, base, ins.imm32,
                           "movups [m],xmm");
            }
            break;
        }
        case MachOp::VecSplat: {
            if (e.plan.is_remat(ins.dst)) break;
            const uint8_t d = dst_v(14u);
            if (ins.lhs == kInvalidVReg) {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0x57u, d, d, d, "vxorpd zero");
                else      e.sse_rr(0x66u, false, 0xEFu, d, d, "pxor zero");
            } else if (elem == VecElem::F64) {
                const uint8_t fa = e.ld_f(ins.lhs, 14u);
                if (avx2) {
                    e.vex_rr(true, 1u, 2u, false, 0x19u, d, 0u, fa, "vbroadcastsd");
                } else {
                    if (d != fa) e.mov_v(d, fa);
                    e.sse_rr(0x66u, false, 0x14u, d, d, "unpcklpd");
                }
            } else {
                const uint8_t ga = e.ld_g(ins.lhs, 10u);
                if (avx2) {
                    e.vex_rr(false, 1u, 1u, true, 0x6Eu, d, 0u, ga, "vmovq xmm, r64");
                    e.vex_rr(true, 1u, 2u, false, 0x59u, d, 0u, d, "vpbroadcastq");
                } else {
                    e.sse_rr(0x66u, true, 0x6Eu, d, ga, "movq xmm, r64");
                    e.sse_rr(0x66u, false, 0x6Cu, d, d, "punpcklqdq");
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            const uint8_t op = (elem == VecElem::F64) ? 0x58u : 0xD4u;
            emit_x64_bin_vec(e, avx2, op, d, a, b, avx2 ? "vadd.v" : "add.v");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSub: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            const uint8_t op = (elem == VecElem::F64) ? 0x5Cu : 0xFBu;
            emit_x64_bin_vec(e, avx2, op, d, a, b, avx2 ? "vsub.v" : "sub.v");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMul: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            emit_x64_bin_vec(e, avx2, 0x59u, d, a, b, avx2 ? "vmulpd" : "mulpd");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecDiv: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            emit_x64_bin_vec(e, avx2, 0x5Eu, d, a, b, avx2 ? "vdivpd" : "divpd");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMin:
        case MachOp::VecMax: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            const bool is_min = (ins.op == MachOp::VecMin);
            emit_x64_bin_vec(e, avx2, is_min ? 0x5Du : 0x5Fu, d, a, b,
                             is_min ? "minpd" : "maxpd");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecFma: {
            const bool neg = (ins.pad_ == 1u);
            const uint8_t op231 = neg ? 0xBCu : 0xB8u;
            const uint8_t op132 = neg ? 0x9Cu : 0x98u;
            const uint8_t op213 = neg ? 0xACu : 0xA8u;
            const bool a_sp = e.plan.vregs[ins.lhs].spilled;
            const bool b_sp = e.plan.vregs[ins.rhs].spilled;
            const bool c_sp = e.plan.vregs[ins.fn_vreg].spilled;
            const uint8_t d = dst_v(14u);
            const auto spill_base = static_cast<int32_t>(e.vec_spill_base);

            if (a_sp && b_sp && c_sp) {
                e.ld_v(ins.fn_vreg, 14u);
                if (!e.plan.is_remat(ins.rhs)) {
                    e.ld_v(ins.lhs, 15u);
                    const int32_t boff = spill_base + e.plan.vregs[ins.rhs].spill_offset;
                    e.vex_mem(true, 1u, 2u, true, op231, 14u, 15u, 4u, boff, "vfmadd231pd mem");
                } else if (!e.plan.is_remat(ins.lhs)) {
                    e.ld_v(ins.rhs, 15u);
                    const int32_t aoff = spill_base + e.plan.vregs[ins.lhs].spill_offset;
                    e.vex_mem(true, 1u, 2u, true, op231, 14u, 15u, 4u, aoff, "vfmadd231pd mem");
                } else {
                    e.ld_v(ins.lhs, 15u);
                    e.vex_rr(true, 1u, 2u, true, op231, 14u, 15u, 15u, "vfmadd231pd");
                }
                if (d != 14u) e.mov_v(d, 14u);
            } else {
                uint8_t next_sc = 14u;
                auto load_op = [&](uint16_t v) noexcept -> uint8_t {
                    if (!e.plan.vregs[v].spilled) return e.plan.vregs[v].phys_reg;
                    return e.ld_v(v, next_sc++);
                };
                const uint8_t acc = load_op(ins.fn_vreg);
                const uint8_t a = load_op(ins.lhs);
                const uint8_t b = load_op(ins.rhs);
                if (d == acc) {
                    e.vex_rr(true, 1u, 2u, true, op231, d, a, b,
                             neg ? "vfnmadd231pd" : "vfmadd231pd");
                } else if (d == a) {
                    e.vex_rr(true, 1u, 2u, true, op132, d, acc, b,
                             neg ? "vfnmadd132pd" : "vfmadd132pd");
                } else if (d == b) {
                    e.vex_rr(true, 1u, 2u, true, op213, d, a, acc,
                             neg ? "vfnmadd213pd" : "vfmadd213pd");
                } else {
                    e.mov_v(d, acc);
                    e.vex_rr(true, 1u, 2u, true, op231, d, a, b,
                             neg ? "vfnmadd231pd" : "vfmadd231pd");
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecReduceAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 14u);
            if (elem == VecElem::F64) {
                const uint8_t d =
                    e.plan.vregs[ins.dst].spilled ? 14u : e.plan.vregs[ins.dst].phys_reg;
                if (avx2) {
                    e.vex_rri(true, 1u, 3u, false, 0x19u, a, 0u, 15u, 1u, "vextractf128");
                    e.vex_rr(false, 1u, 1u, false, 0x58u, 14u, a, 15u, "vaddpd lo+hi");
                    e.vex_rr(false, 1u, 1u, false, 0x15u, 15u, 14u, 14u, "vunpckhpd");
                    e.vex_rr(false, 3u, 1u, false, 0x58u, d, 14u, 15u, "vaddsd");
                } else {
                    if (a != 14u) e.mov_v(14u, a);
                    e.mov_v(15u, 14u);
                    e.sse_rr(0x66u, false, 0x15u, 15u, 15u, "unpckhpd");
                    e.sse_rr(0xF2u, false, 0x58u, 14u, 15u, "addsd");
                    if (d != 14u) e.mov_f(d, 14u);
                }
                if (e.plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
            } else {
                const uint8_t d =
                    e.plan.vregs[ins.dst].spilled ? 10u : e.plan.vregs[ins.dst].phys_reg;
                if (avx2) {
                    e.vex_rri(true, 1u, 3u, false, 0x39u, a, 0u, 15u, 1u, "vextracti128");
                    e.vex_rr(false, 1u, 1u, false, 0xD4u, 14u, a, 15u, "vpaddq lo+hi");
                    e.vex_rri(false, 1u, 1u, false, 0x70u, 15u, 0u, 14u, 0xEEu, "vpshufd 0xEE");
                    e.vex_rr(false, 1u, 1u, false, 0xD4u, 14u, 14u, 15u, "vpaddq");
                    e.vex_rr(false, 1u, 1u, true, 0x7Eu, 14u, 0u, d, "vmovq r64, xmm");
                } else {
                    e.sse_rri(0x66u, false, 0x70u, 15u, a, 0xEEu, "pshufd 0xEE");
                    e.sse_rr(0x66u, false, 0xD4u, 15u, a, "paddq");
                    e.sse_rr(0x66u, true, 0x7Eu, 15u, d, "movq r64, xmm");
                }
                if (e.plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
            }
            break;
        }
        default: break;
    }
}

} // namespace v16::substrate::detail
