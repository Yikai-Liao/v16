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
            if (d == b) { e.mov_v(15u, b); b = 15u; }
            e.mov_v(d, a);
        }
        e.sse_rr(0x66u, false, op, d, b, m);
    }
}

inline void emit_x64_cmp_u8_gt(X64Emitter& e, bool avx2, uint8_t d, uint8_t a, uint8_t b) noexcept {
    // Unsigned U8 `a >u b` using single-read `psubusb`/`vpsubusb` (`sat_u8(a - b) != 0`),
    // completely spill-safe even when `a == 14u`, `b == 15u`, and `d == 14u`!
    emit_x64_bin_vec(e, avx2, 0xD8u, d, a, b, avx2 ? "vpsubusb" : "psubusb");
    if (avx2) {
        e.vex_rr(true, 1u, 1u, false, 0xEFu, 15u, 15u, 15u, "vpxor zero");
        e.vex_rr(true, 1u, 1u, false, 0x74u, d, d, 15u, "vpcmpeqb zero");
        e.vex_rr(true, 1u, 1u, false, 0x74u, 15u, 15u, 15u, "vpcmpeqb ones");
        e.vex_rr(true, 1u, 1u, false, 0xEFu, d, d, 15u, "vpxor invert");
    } else {
        e.sse_rr(0x66u, false, 0xEFu, 15u, 15u, "pxor zero");
        e.sse_rr(0x66u, false, 0x74u, d, 15u, "pcmpeqb zero");
        e.sse_rr(0x66u, false, 0x74u, 15u, 15u, "pcmpeqb ones");
        e.sse_rr(0x66u, false, 0xEFu, d, 15u, "pxor invert");
    }
}

inline void emit_x64_shift_imm(X64Emitter& e, bool avx2, uint8_t op, uint8_t ext, uint8_t d, uint8_t a,
                               uint8_t sh, const char* m) noexcept {
    if (sh == 0u) {
        e.mov_v(d, a);
        return;
    }
    if (avx2) {
        // VEX immediate shifts invert operand roles: `r = ext` (VEX.R=1), `VEX.vvvv = dst`, `ModRM.rm = lhs`.
        e.vex_rri(true, 1u, 1u, false, op, ext, d, a, sh, m);
    } else {
        if (d != a) e.mov_v(d, a);
        e.sse_rri(0x66u, false, op, ext, d, sh, m);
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
            if (avx2) e.vex_mem(true, 1u, 1u, false, 0x10u, d, 0u, base, ins.imm32, "vmovupd ymm,[m]");
            else      e.emit_mem(0, false, false, 0x0F, 0x10u, true, d, base, ins.imm32, "movups xmm,[m]");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecStore: {
            const uint8_t base = e.ld_g(ins.lhs, 10u);
            const uint8_t v = e.ld_v(ins.rhs, 14u);
            if (avx2) e.vex_mem(true, 1u, 1u, false, 0x11u, v, 0u, base, ins.imm32, "vmovupd [m],ymm");
            else      e.emit_mem(0, false, false, 0x0F, 0x11u, true, v, base, ins.imm32, "movups [m],xmm");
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
                    if (elem == VecElem::I64) {
                        e.vex_rr(false, 1u, 1u, true, 0x6Eu, d, 0u, ga, "vmovq xmm, r64");
                        e.vex_rr(true, 1u, 2u, false, 0x59u, d, 0u, d, "vpbroadcastq");
                    } else {
                        e.vex_rr(false, 1u, 1u, false, 0x6Eu, d, 0u, ga, "vmovd xmm, r32");
                        const uint8_t bop = (elem == VecElem::U8) ? 0x78u : (elem == VecElem::I16 ? 0x79u : 0x58u);
                        e.vex_rr(true, 1u, 2u, false, bop, d, 0u, d, "vpbroadcast");
                    }
                } else {
                    if (elem == VecElem::I64) {
                        e.sse_rr(0x66u, true, 0x6Eu, d, ga, "movq xmm, r64");
                        e.sse_rr(0x66u, false, 0x6Cu, d, d, "punpcklqdq");
                    } else if (elem == VecElem::I32) {
                        e.sse_rr(0x66u, false, 0x6Eu, d, ga, "movd xmm, r32");
                        e.sse_rri(0x66u, false, 0x70u, d, d, 0x00u, "pshufd 0");
                    } else if (elem == VecElem::I16) {
                        e.sse_rr(0x66u, false, 0x6Eu, d, ga, "movd xmm, r32");
                        e.sse_rri(0xF2u, false, 0x70u, d, d, 0x00u, "pshuflw 0");
                        e.sse_rri(0x66u, false, 0x70u, d, d, 0x00u, "pshufd 0");
                    } else {
                        e.sse_rr(0x66u, false, 0x6Eu, d, ga, "movd xmm, r32");
                        e.sse_rr(0x66u, false, 0x60u, d, d, "punpcklbw");
                        e.sse_rri(0xF2u, false, 0x70u, d, d, 0x00u, "pshuflw 0");
                        e.sse_rri(0x66u, false, 0x70u, d, d, 0x00u, "pshufd 0");
                    }
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            static constexpr uint8_t ADD_OPS[5] = {0xFCu, 0xFDu, 0xFEu, 0xD4u, 0x58u};
            emit_x64_bin_vec(e, avx2, ADD_OPS[uint8_t(elem)], d, a, b, avx2 ? "vadd.v" : "add.v");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSub: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            static constexpr uint8_t SUB_OPS[5] = {0xF8u, 0xF9u, 0xFAu, 0xFBu, 0x5Cu};
            emit_x64_bin_vec(e, avx2, SUB_OPS[uint8_t(elem)], d, a, b, avx2 ? "vsub.v" : "sub.v");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMul: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            if (elem == VecElem::I32) {
                // AVX2-only (`Sse2_128` rejected by verifier).
                e.vex_rr(true, 1u, 2u, false, 0x40u, d, a, b, "vpmulld");
            } else {
                const uint8_t op = (elem == VecElem::I16) ? 0xD5u : 0x59u;
                emit_x64_bin_vec(e, avx2, op, d, a, b, avx2 ? "vmul.v" : "mul.v");
            }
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
            const uint8_t op = (elem == VecElem::U8) ? (is_min ? 0xDAu : 0xDEu)
                             : ((elem == VecElem::I16) ? (is_min ? 0xEAu : 0xEEu)
                                                       : (is_min ? 0x5Du : 0x5Fu));
            emit_x64_bin_vec(e, avx2, op, d, a, b, is_min ? "min.v" : "max.v");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecFma: {
            // AVX2+FMA3 3-way zero-copy routing (`231` / `132` / `213`), plus spill-safe memory operand path.
            const bool neg = (ins.pad_ == 1u);
            const uint8_t op231 = neg ? 0xBCu : 0xB8u;
            const uint8_t op132 = neg ? 0x9Cu : 0x98u;
            const uint8_t op213 = neg ? 0xACu : 0xA8u;
            const bool a_sp = e.plan.vregs[ins.lhs].spilled;
            const bool b_sp = e.plan.vregs[ins.rhs].spilled;
            const bool c_sp = e.plan.vregs[ins.fn_vreg].spilled;
            const uint8_t d = dst_v(14u);

            if (a_sp && b_sp && c_sp) {
                // All 3 operands spilled/remat: use `vfmadd231pd ymm14, ymm15, [rsp + mem]`.
                e.ld_v(ins.fn_vreg, 14u);
                if (!e.plan.is_remat(ins.rhs)) {
                    e.ld_v(ins.lhs, 15u);
                    const int32_t boff = int32_t(e.vec_spill_base) + e.plan.vregs[ins.rhs].spill_offset;
                    e.vex_mem(true, 1u, 2u, true, op231, 14u, 15u, 4u, boff, "vfmadd231pd mem");
                } else if (!e.plan.is_remat(ins.lhs)) {
                    e.ld_v(ins.rhs, 15u);
                    const int32_t aoff = int32_t(e.vec_spill_base) + e.plan.vregs[ins.lhs].spill_offset;
                    e.vex_mem(true, 1u, 2u, true, op231, 14u, 15u, 4u, aoff, "vfmadd231pd mem");
                } else {
                    // Both lhs & rhs are remat zero.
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
                    e.vex_rr(true, 1u, 2u, true, op231, d, a, b, neg ? "vfnmadd231pd" : "vfmadd231pd");
                } else if (d == a) {
                    e.vex_rr(true, 1u, 2u, true, op132, d, acc, b, neg ? "vfnmadd132pd" : "vfmadd132pd");
                } else if (d == b) {
                    e.vex_rr(true, 1u, 2u, true, op213, d, a, acc, neg ? "vfnmadd213pd" : "vfmadd213pd");
                } else {
                    e.mov_v(d, acc);
                    e.vex_rr(true, 1u, 2u, true, op231, d, a, b, neg ? "vfnmadd231pd" : "vfmadd231pd");
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecBitAnd:
        case MachOp::VecBitOr:
        case MachOp::VecBitXor: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            const uint8_t op = (ins.op == MachOp::VecBitAnd) ? 0xDBu
                             : ((ins.op == MachOp::VecBitOr) ? 0xEBu : 0xEFu);
            emit_x64_bin_vec(e, avx2, op, d, a, b,
                             ins.op == MachOp::VecBitAnd ? "pand" : (ins.op == MachOp::VecBitOr ? "por" : "pxor"));
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecShlImm:
        case MachOp::VecShrImm:
        case MachOp::VecSarImm: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), d = dst_v(14u);
            const uint8_t sh = static_cast<uint8_t>(ins.imm32);
            if (ins.op == MachOp::VecSarImm && elem == VecElem::I64) {
                // x86 SSE2/AVX2 lack `psraq`/`vpsraq`; synthesize `I64 >>s 63` in 2 insns!
                if (avx2) {
                    e.vex_rr(true, 1u, 1u, false, 0xEFu, 15u, 15u, 15u, "vpxor zero");
                    e.vex_rr(true, 1u, 2u, false, 0x37u, d, 15u, a, "vpcmpgtq 0,a");
                } else {
                    e.sse_rri(0x66u, false, 0x70u, d, a, 0xF5u, "pshufd 0xF5");
                    e.sse_rri(0x66u, false, 0x72u, 4u, d, 31u, "psrad 31");
                }
            } else {
                const uint8_t op = (elem == VecElem::I16) ? 0x71u : (elem == VecElem::I32 ? 0x72u : 0x73u);
                const uint8_t ext = (ins.op == MachOp::VecShlImm) ? 6u : (ins.op == MachOp::VecShrImm ? 2u : 4u);
                emit_x64_shift_imm(e, avx2, op, ext, d, a, sh,
                                   ins.op == MachOp::VecShlImm ? "psll" : (ins.op == MachOp::VecShrImm ? "psrl" : "psra"));
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecCmpEq: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            if (elem == VecElem::F64) {
                if (avx2) {
                    e.vex_rri(true, 1u, 1u, false, 0xC2u, d, a, b, 0u, "vcmpeqpd");
                } else {
                    uint8_t rb = b;
                    if (d != a) { if (d == rb) { e.mov_v(15u, rb); rb = 15u; } e.mov_v(d, a); }
                    e.sse_rri(0x66u, false, 0xC2u, d, rb, 0u, "cmpeqpd");
                }
            } else if (elem == VecElem::I64) {
                e.vex_rr(true, 1u, 2u, false, 0x29u, d, a, b, "vpcmpeqq");
            } else {
                const uint8_t op = (elem == VecElem::U8) ? 0x74u : (elem == VecElem::I16 ? 0x75u : 0x76u);
                emit_x64_bin_vec(e, avx2, op, d, a, b, "pcmpeq");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecCmpLt:
        case MachOp::VecCmpGt: {
            // Swap vregs BEFORE loading scratch `14u`/`15u` so first operand is NEVER `15u`
            // and second operand is NEVER `14u` (prevents 2-address SSE2 scratch clobber!).
            const bool is_gt = (ins.op == MachOp::VecCmpGt);
            const uint16_t first_v  = (elem == VecElem::F64) ? (is_gt ? ins.rhs : ins.lhs)
                                                             : (is_gt ? ins.lhs : ins.rhs);
            const uint16_t second_v = (elem == VecElem::F64) ? (is_gt ? ins.lhs : ins.rhs)
                                                             : (is_gt ? ins.rhs : ins.lhs);
            const uint8_t a = e.ld_v(first_v, 14u);
            const uint8_t b = e.ld_v(second_v, 15u);
            const uint8_t d = dst_v(14u);
            if (elem == VecElem::F64) {
                // `first < second` via `cmppd imm8=1` (`LT_OS`, ordered false on NaN, SSE2 & AVX2).
                if (avx2) {
                    e.vex_rri(true, 1u, 1u, false, 0xC2u, d, a, b, 1u, "vcmpltpd");
                } else {
                    uint8_t rb = b;
                    if (d != a) { if (d == rb) { e.mov_v(15u, rb); rb = 15u; } e.mov_v(d, a); }
                    e.sse_rri(0x66u, false, 0xC2u, d, rb, 1u, "cmpltpd");
                }
            } else if (elem == VecElem::U8) {
                emit_x64_cmp_u8_gt(e, avx2, d, a, b);
            } else if (elem == VecElem::I64) {
                e.vex_rr(true, 1u, 2u, false, 0x37u, d, a, b, "vpcmpgtq");
            } else {
                const uint8_t op = (elem == VecElem::I16) ? 0x65u : 0x66u;
                emit_x64_bin_vec(e, avx2, op, d, a, b, "pcmpgt");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSelect: {
            const uint8_t d = dst_v(14u);
            if (avx2) {
                // Intel `vpblendvb dst, src1(vvvv=rhs, mask==0), src2(rm=lhs, mask==1), imm8[7:4]=mask`.
                const bool a_sp = e.plan.vregs[ins.lhs].spilled;
                const bool b_sp = e.plan.vregs[ins.rhs].spilled;
                const bool m_sp = e.plan.vregs[ins.fn_vreg].spilled;
                if (a_sp && b_sp && m_sp) {
                    if (!e.plan.is_remat(ins.lhs)) {
                        e.ld_v(ins.rhs, 14u);
                        e.ld_v(ins.fn_vreg, 15u);
                        const int32_t aoff = int32_t(e.vec_spill_base) + e.plan.vregs[ins.lhs].spill_offset;
                        uint8_t buf[16];
                        size_t n = X64Emitter::encode_vex_hdr(buf, true, 1u, 3u, false, d, 14u, 4u, 0u);
                        buf[n++] = 0x4Cu;
                        if (aoff == 0) {
                            buf[n++] = uint8_t(((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                        } else if (aoff >= -128 && aoff <= 127) {
                            buf[n++] = uint8_t(0x40u | ((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                            buf[n++] = uint8_t(int8_t(aoff));
                        } else {
                            buf[n++] = uint8_t(0x80u | ((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                            std::memcpy(buf + n, &aoff, 4);
                            n += 4;
                        }
                        buf[n++] = uint8_t(15u << 4);
                        e.emit_v(buf, n, "vpblendvb mem");
                    } else if (!e.plan.is_remat(ins.rhs)) {
                        // lhs is remat zero, rhs on stack: invert mask so mask==0 selects rhs!
                        e.ld_v(ins.fn_vreg, 15u);
                        e.vex_rr(true, 1u, 1u, false, 0x76u, 14u, 14u, 14u, "vpcmpeqd ones");
                        e.vex_rr(true, 1u, 1u, false, 0xEFu, 15u, 15u, 14u, "vpxor ~mask");
                        e.vex_rr(true, 1u, 1u, false, 0x57u, 14u, 14u, 14u, "vxorpd zero");
                        const int32_t boff = int32_t(e.vec_spill_base) + e.plan.vregs[ins.rhs].spill_offset;
                        uint8_t buf[16];
                        size_t n = X64Emitter::encode_vex_hdr(buf, true, 1u, 3u, false, d, 14u, 4u, 0u);
                        buf[n++] = 0x4Cu;
                        if (boff == 0) {
                            buf[n++] = uint8_t(((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                        } else if (boff >= -128 && boff <= 127) {
                            buf[n++] = uint8_t(0x40u | ((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                            buf[n++] = uint8_t(int8_t(boff));
                        } else {
                            buf[n++] = uint8_t(0x80u | ((d & 7u) << 3) | 4u);
                            buf[n++] = 0x24u;
                            std::memcpy(buf + n, &boff, 4);
                            n += 4;
                        }
                        buf[n++] = uint8_t(15u << 4);
                        e.emit_v(buf, n, "vpblendvb inv mem");
                    } else {
                        // Both lhs and rhs are remat zero.
                        e.vex_rr(true, 1u, 1u, false, 0x57u, d, d, d, "vxorpd zero");
                    }
                } else {
                    uint8_t next_sc = 14u;
                    auto load_op = [&](uint16_t v) noexcept -> uint8_t {
                        if (!e.plan.vregs[v].spilled) return e.plan.vregs[v].phys_reg;
                        return e.ld_v(v, next_sc++);
                    };
                    const uint8_t mask = load_op(ins.fn_vreg);
                    const uint8_t b = load_op(ins.rhs);
                    const uint8_t a = load_op(ins.lhs);
                    e.vex_rri(true, 1u, 3u, false, 0x4Cu, d, b, a, uint8_t(mask << 4), "vpblendvb");
                }
            } else {
                // Baseline SSE2: `(mask & lhs) | ((~mask) & rhs)` — spill-safe in strictly xmm14, xmm15.
                const uint8_t m1 = e.ld_v(ins.fn_vreg, 14u);
                if (m1 != 14u) e.mov_v(14u, m1);
                const uint8_t a = e.ld_v(ins.lhs, 15u);
                e.sse_rr(0x66u, false, 0xDBu, 14u, a, "pand mask, lhs");

                if (!e.plan.is_remat(ins.rhs)) {
                    const uint8_t m2 = e.ld_v(ins.fn_vreg, 15u);
                    if (m2 != 15u) e.mov_v(15u, m2);
                    if (e.plan.vregs[ins.rhs].spilled) {
                        const int32_t boff = int32_t(e.vec_spill_base) + e.plan.vregs[ins.rhs].spill_offset;
                        e.emit_mem(0x66u, false, false, 0x0F, 0xDFu, true, 15u, 4u, boff, "pandn ~mask, [rhs]");
                    } else {
                        e.sse_rr(0x66u, false, 0xDFu, 15u, e.plan.vregs[ins.rhs].phys_reg, "pandn ~mask, rhs");
                    }
                    e.sse_rr(0x66u, false, 0xEBu, 14u, 15u, "por");
                }
                if (d != 14u) e.mov_v(d, 14u);
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAvgU8: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            emit_x64_bin_vec(e, avx2, 0xE0u, d, a, b, avx2 ? "vpavgb" : "pavgb");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAddSatI16: {
            const uint8_t a = e.ld_v(ins.lhs, 14u), b = e.ld_v(ins.rhs, 15u), d = dst_v(14u);
            emit_x64_bin_vec(e, avx2, 0xEDu, d, a, b, avx2 ? "vpaddsw" : "paddsw");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecWidenSumI64: {
            // Pure 2-operand SSA `dst = widen_sum_i64(lhs)` in 2 scratch regs (ymm14/15),
            // zero `vextracti128`, zero SSE4.1 `pmovsxdq`, exact per-64-bit-chunk sums!
            const uint8_t a = e.ld_v(ins.lhs, 14u), d = dst_v(14u);
            if (elem == VecElem::U8) {
                if (avx2) {
                    e.vex_rr(true, 1u, 1u, false, 0xEFu, 15u, 15u, 15u, "vpxor zero");
                    e.vex_rr(true, 1u, 1u, false, 0xF6u, d, a, 15u, "vpsadbw");
                } else {
                    e.sse_rr(0x66u, false, 0xEFu, 15u, 15u, "pxor zero");
                    if (d != a) e.mov_v(d, a);
                    e.sse_rr(0x66u, false, 0xF6u, d, 15u, "psadbw");
                }
            } else {
                // `I16`: `pmaddwd(a, 1_i16)` -> 4x i32 pairwise sums; `I32`: already 4x i32.
                // In-lane `pshufd 0xD8` reorders `[s0,s1,s2,s3] -> [s0,s2,s1,s3]` so
                // `punpckldq + punpckhdq + paddq` gives exact `[s0+s1, s2+s3]` matching NEON!
                if (avx2) {
                    if (elem == VecElem::I16) {
                        e.vex_rr(true, 1u, 1u, false, 0x75u, 15u, 15u, 15u, "vpcmpeqw ones");
                        e.vex_rri(true, 1u, 1u, false, 0x71u, 2u, 15u, 15u, 15u, "vpsrlw 15");
                        e.vex_rr(true, 1u, 1u, false, 0xF5u, 14u, a, 15u, "vpmaddwd");
                        e.vex_rri(true, 1u, 1u, false, 0x70u, 14u, 0u, 14u, 0xD8u, "vpshufd 0xD8");
                    } else {
                        e.vex_rri(true, 1u, 1u, false, 0x70u, 14u, 0u, a, 0xD8u, "vpshufd 0xD8");
                    }
                    e.vex_rri(true, 1u, 1u, false, 0x72u, 4u, 15u, 14u, 31u, "vpsrad 31");
                    if (e.plan.vregs[ins.dst].spilled) {
                        // `d == 14u` and `ins.lhs` is already consumed into `14u`: stage sign mask `15u`
                        // in `dst`'s aligned spill slot so `lo` and `hi` never clobber `14u`!
                        const int32_t dst_off = int32_t(e.vec_spill_base) + e.plan.vregs[ins.dst].spill_offset;
                        e.store_v_aligned(15u, 4u, dst_off, "st widen sign");
                        e.vex_mem(true, 1u, 1u, false, 0x6Au, 15u, 14u, 4u, dst_off, "vpunpckhdq mem");
                        e.vex_mem(true, 1u, 1u, false, 0x62u, 14u, 14u, 4u, dst_off, "vpunpckldq mem");
                        e.vex_rr(true, 1u, 1u, false, 0xD4u, 14u, 14u, 15u, "vpaddq");
                    } else {
                        e.vex_rr(true, 1u, 1u, false, 0x62u, d, 14u, 15u, "vpunpckldq");
                        e.vex_rr(true, 1u, 1u, false, 0x6Au, 14u, 14u, 15u, "vpunpckhdq");
                        e.vex_rr(true, 1u, 1u, false, 0xD4u, d, d, 14u, "vpaddq");
                    }
                } else {
                    if (elem == VecElem::I16) {
                        e.sse_rr(0x66u, false, 0x75u, 15u, 15u, "pcmpeqw ones");
                        e.sse_rri(0x66u, false, 0x71u, 2u, 15u, 15u, "psrlw 15");
                        if (a != 14u) e.mov_v(14u, a);
                        e.sse_rr(0x66u, false, 0xF5u, 14u, 15u, "pmaddwd");
                        e.sse_rri(0x66u, false, 0x70u, 14u, 14u, 0xD8u, "pshufd 0xD8");
                    } else {
                        e.sse_rri(0x66u, false, 0x70u, 14u, a, 0xD8u, "pshufd 0xD8");
                    }
                    e.mov_v(15u, 14u);
                    e.sse_rri(0x66u, false, 0x72u, 4u, 15u, 31u, "psrad 31");
                    if (e.plan.vregs[ins.dst].spilled) {
                        const int32_t dst_off = int32_t(e.vec_spill_base) + e.plan.vregs[ins.dst].spill_offset;
                        e.store_v_aligned(15u, 4u, dst_off, "st widen sign");
                        e.mov_v(15u, 14u);
                        e.emit_mem(0x66u, false, false, 0x0F, 0x6Au, true, 15u, 4u, dst_off, "punpckhdq mem");
                        e.emit_mem(0x66u, false, false, 0x0F, 0x62u, true, 14u, 4u, dst_off, "punpckldq mem");
                        e.sse_rr(0x66u, false, 0xD4u, 14u, 15u, "paddq");
                    } else {
                        e.mov_v(d, 14u);
                        e.sse_rr(0x66u, false, 0x62u, d, 15u, "punpckldq");
                        e.sse_rr(0x66u, false, 0x6Au, 14u, 15u, "punpckhdq");
                        e.sse_rr(0x66u, false, 0xD4u, d, 14u, "paddq");
                    }
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecBranchAnyMsb: {
            const uint8_t a = e.ld_v(ins.lhs, 14u);
            if (elem == VecElem::I64) {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0x50u, 10u, 0u, a, "vmovmskpd");
                else      e.sse_rr(0x66u, false, 0x50u, 10u, a, "movmskpd");
                e.emit_b({0x45, 0x85, 0xD2}, "test r10d, r10d");
            } else if (elem == VecElem::I32) {
                if (avx2) e.vex_rr(true, 0u, 1u, false, 0x50u, 10u, 0u, a, "vmovmskps");
                else      e.sse_rr(0u, false, 0x50u, 10u, a, "movmskps");
                e.emit_b({0x45, 0x85, 0xD2}, "test r10d, r10d");
            } else if (elem == VecElem::I16) {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0xD7u, 10u, 0u, a, "vpmovmskb");
                else      e.sse_rr(0x66u, false, 0xD7u, 10u, a, "pmovmskb");
                // Odd bytes hold bit 15 (MSB) of each int16 lane!
                e.emit_b({0x41, 0xF7, 0xC2, 0xAA, 0xAA, 0xAA, 0xAA}, "test r10d, 0xaaaaaaaa");
            } else {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0xD7u, 10u, 0u, a, "vpmovmskb");
                else      e.sse_rr(0x66u, false, 0xD7u, 10u, a, "pmovmskb");
                e.emit_b({0x45, 0x85, 0xD2}, "test r10d, r10d");
            }
            e.jcc32(0x85u, ins.target_label, "jnz");
            break;
        }
        case MachOp::VecMaskToBits: {
            const uint8_t a = e.ld_v(ins.lhs, 14u);
            const uint8_t d = e.plan.vregs[ins.dst].spilled ? 10u : e.plan.vregs[ins.dst].phys_reg;
            if (elem == VecElem::U8) {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0xD7u, d, 0u, a, "vpmovmskb");
                else      e.sse_rr(0x66u, false, 0xD7u, d, a, "pmovmskb");
            } else if (elem == VecElem::I16) {
                if (avx2) {
                    // Exact LSB-first 16-bit mask: `vextracti128 + vpacksswb + vpmovmskb`.
                    e.vex_rri(true, 1u, 3u, false, 0x39u, a, 0u, 15u, 1u, "vextracti128");
                    e.vex_rr(false, 1u, 1u, false, 0x63u, 14u, a, 15u, "vpacksswb");
                    e.vex_rr(false, 1u, 1u, false, 0xD7u, d, 0u, 14u, "vpmovmskb");
                } else {
                    if (a != 14u) e.mov_v(14u, a);
                    e.sse_rr(0x66u, false, 0xEFu, 15u, 15u, "pxor zero");
                    e.sse_rr(0x66u, false, 0x63u, 14u, 15u, "packsswb");
                    e.sse_rr(0x66u, false, 0xD7u, d, 14u, "pmovmskb");
                }
            } else if (elem == VecElem::I32) {
                if (avx2) e.vex_rr(true, 0u, 1u, false, 0x50u, d, 0u, a, "vmovmskps");
                else      e.sse_rr(0u, false, 0x50u, d, a, "movmskps");
            } else {
                if (avx2) e.vex_rr(true, 1u, 1u, false, 0x50u, d, 0u, a, "vmovmskpd");
                else      e.sse_rr(0x66u, false, 0x50u, d, a, "movmskpd");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
            break;
        }
        case MachOp::VecReduceAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 14u);
            if (elem == VecElem::F64) {
                const uint8_t d = e.plan.vregs[ins.dst].spilled ? 14u : e.plan.vregs[ins.dst].phys_reg;
                if (avx2) {
                    // Deterministic tree reduction `(e0 + e2) + (e1 + e3)`.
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
                const uint8_t d = e.plan.vregs[ins.dst].spilled ? 10u : e.plan.vregs[ins.dst].phys_reg;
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
