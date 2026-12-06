// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

namespace v16::substrate::detail {

namespace {

constexpr uint32_t neon_size_bits(VecElem elem) noexcept {
    switch (elem) {
        case VecElem::U8:  return 0u;
        case VecElem::I16: return 1u;
        case VecElem::I32: return 2u;
        case VecElem::I64: return 3u;
        case VecElem::F64: return 3u;
    }
    return 0u;
}

inline void emit_neon_select(Arm64Emitter& e, uint8_t d, uint8_t mask, uint8_t a, uint8_t b) noexcept {
    if (d == mask) {
        // bsl Vd.16b, Va.16b, Vb.16b: Vd = (Vd & Va) | (~Vd & Vb)
        e.emit32(0x6E601C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "bsl.16b");
    } else if (d == b) {
        // bit Vd.16b, Va.16b, Vmask.16b: insert Va where Vmask==1, keep Vd(b) where Vmask==0
        e.emit32(0x6EA01C00u | (uint32_t(mask) << 16) | (uint32_t(a) << 5) | d, "bit.16b");
    } else if (d == a) {
        // bif Vd.16b, Vb.16b, Vmask.16b: insert Vb where Vmask==0, keep Vd(a) where Vmask==1
        e.emit32(0x6EE01C00u | (uint32_t(mask) << 16) | (uint32_t(b) << 5) | d, "bif.16b");
    } else {
        e.mov_v(d, mask);
        e.emit32(0x6E601C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "bsl.16b");
    }
}

} // namespace

void emit_vec_arm64(Arm64Emitter& e, const MachInst& ins) noexcept {
    const auto elem = static_cast<VecElem>(ins.aux);
    const uint32_t sz = neon_size_bits(elem);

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
            if (ins.lhs == kInvalidVReg) {
                e.emit32(0x6E201C00u | (uint32_t(d) << 16) | (uint32_t(d) << 5) | d, "eor.16b zero");
            } else if (elem == VecElem::F64) {
                const uint8_t fa = e.ld_f(ins.lhs, 16u);
                e.emit32(0x4E080400u | (uint32_t(fa) << 5) | d, "dup.2d v[0]");
            } else {
                const uint8_t ga = e.ld_g(ins.lhs, 16u);
                const uint32_t imm5 = 1u << sz; // 1=16b, 2=8h, 4=4s, 8=2d
                e.emit32(0x4E000C00u | (imm5 << 16) | (uint32_t(ga) << 5) | d, "dup gpr");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x4E60D400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fadd.2d");
            } else {
                e.emit32(0x4E208400u | (sz << 22) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "add.v");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSub: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x4EE0D400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fsub.2d");
            } else {
                e.emit32(0x6E208400u | (sz << 22) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "sub.v");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMul: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x6E60DC00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fmul.2d");
            } else {
                e.emit32(0x4E209C00u | (sz << 22) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "mul.v");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecDiv: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            e.emit32(0x6E60FC00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fdiv.2d");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecMin:
        case MachOp::VecMax: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            const bool is_min = (ins.op == MachOp::VecMin);
            if (elem == VecElem::U8) {
                e.emit32((is_min ? 0x6E206C00u : 0x6E206400u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d,
                         is_min ? "umin.16b" : "umax.16b");
            } else if (elem == VecElem::I16) {
                e.emit32((is_min ? 0x4E606C00u : 0x4E606400u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d,
                         is_min ? "smin.8h" : "smax.8h");
            } else if (e.opts.allow_fp_reassoc) {
                e.emit32((is_min ? 0x4EE0C400u : 0x4E60C400u) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d,
                         is_min ? "fminnm.2d" : "fmaxnm.2d");
            } else {
                // Strict IEEE-754 parity with x86 minpd/maxpd: `(a < b) ? a : b` / `(a > b) ? a : b`.
                const uint8_t cmp_l = is_min ? b : a;
                const uint8_t cmp_r = is_min ? a : b;
                if (d != a && d != b) {
                    e.emit32(0x6EE0E400u | (uint32_t(cmp_r) << 16) | (uint32_t(cmp_l) << 5) | d, "fcmgt.2d");
                    e.emit32(0x6E601C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "bsl.16b");
                } else if (a == 16u || b == 16u) {
                    // Use unallocated caller-saved scratch `v26` (`alloc_fprs` ends at `v25`) for the mask
                    // when `v16` already holds a spilled operand.
                    const uint8_t mreg = 26u;
                    e.emit32(0x6EE0E400u | (uint32_t(cmp_r) << 16) | (uint32_t(cmp_l) << 5) | mreg, "fcmgt.2d");
                    emit_neon_select(e, d, mreg, a, b);
                } else {
                    e.emit32(0x6EE0E400u | (uint32_t(cmp_r) << 16) | (uint32_t(cmp_l) << 5) | 16u, "fcmgt.2d");
                    emit_neon_select(e, d, 16u, a, b);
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
            if (d == acc) {
                e.emit32(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, mn);
            } else if (d != a && d != b) {
                e.mov_v(d, acc);
                e.emit32(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, mn);
            } else {
                e.mov_v(26u, acc);
                e.emit32(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | 26u, mn);
                e.mov_v(d, 26u);
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecBitAnd:
        case MachOp::VecBitOr:
        case MachOp::VecBitXor: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            const uint32_t opc = (ins.op == MachOp::VecBitAnd) ? 0x4E201C00u
                               : ((ins.op == MachOp::VecBitOr) ? 0x4EA01C00u : 0x6E201C00u);
            e.emit32(opc | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d,
                     ins.op == MachOp::VecBitAnd ? "and.16b" : (ins.op == MachOp::VecBitOr ? "orr.16b" : "eor.16b"));
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecShlImm:
        case MachOp::VecShrImm:
        case MachOp::VecSarImm: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), d = dst_v(16u);
            const uint32_t sh = static_cast<uint32_t>(ins.imm32);
            if (sh == 0u) {
                e.mov_v(d, a);
            } else {
                const uint32_t ebits = vec_elem_bytes(elem) * 8u;
                if (ins.op == MachOp::VecShlImm) {
                    const uint32_t imm7 = ebits + sh;
                    e.emit32(0x4F005400u | (imm7 << 16) | (uint32_t(a) << 5) | d, "shl.v");
                } else {
                    const uint32_t imm7 = 2u * ebits - sh;
                    const uint32_t opc = (ins.op == MachOp::VecShrImm) ? 0x6F000400u : 0x4F000400u;
                    e.emit32(opc | (imm7 << 16) | (uint32_t(a) << 5) | d,
                             ins.op == MachOp::VecShrImm ? "ushr.v" : "sshr.v");
                }
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecCmpEq: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            if (elem == VecElem::F64) {
                e.emit32(0x4E60E400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fcmeq.2d");
            } else {
                e.emit32(0x6E208C00u | (sz << 22) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "cmeq.v");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecCmpLt:
        case MachOp::VecCmpGt: {
            const uint8_t a_raw = e.ld_v(ins.lhs, 16u), b_raw = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            const uint8_t a = (ins.op == MachOp::VecCmpGt) ? a_raw : b_raw;
            const uint8_t b = (ins.op == MachOp::VecCmpGt) ? b_raw : a_raw;
            if (elem == VecElem::F64) {
                e.emit32(0x6EE0E400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "fcmgt.2d");
            } else if (elem == VecElem::U8) {
                e.emit32(0x6E203400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "cmhi.16b");
            } else {
                e.emit32(0x4E203400u | (sz << 22) | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "cmgt.v");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecSelect: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            const uint8_t b = e.ld_v(ins.rhs, 17u);
            const uint8_t mask = e.ld_v(ins.fn_vreg, 26u);
            const uint8_t d = dst_v(26u);
            emit_neon_select(e, d, mask, a, b);
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAvgU8: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            e.emit32(0x6E201400u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "urhadd.16b");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecAddSatI16: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), b = e.ld_v(ins.rhs, 17u), d = dst_v(16u);
            e.emit32(0x4E600C00u | (uint32_t(b) << 16) | (uint32_t(a) << 5) | d, "sqadd.8h");
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecWidenSumI64: {
            const uint8_t a = e.ld_v(ins.lhs, 16u), d = dst_v(16u);
            if (elem == VecElem::U8) {
                e.emit32(0x6E202800u | (uint32_t(a) << 5) | 16u, "uaddlp.8h");
                e.emit32(0x6E602800u | (16u << 5) | 16u, "uaddlp.4s");
                e.emit32(0x6EA02800u | (16u << 5) | d, "uaddlp.2d");
            } else if (elem == VecElem::I16) {
                e.emit32(0x4E602800u | (uint32_t(a) << 5) | 16u, "saddlp.4s");
                e.emit32(0x4EA02800u | (16u << 5) | d, "saddlp.2d");
            } else {
                e.emit32(0x4EA02800u | (uint32_t(a) << 5) | d, "saddlp.2d");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_v(ins.dst, d);
            break;
        }
        case MachOp::VecBranchAnyMsb: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            if (elem == VecElem::I64) {
                e.emit32(0x9E660000u | (uint32_t(a) << 5) | 16u, "fmov x16, d");
                e.emit32(0x4E183C00u | (uint32_t(a) << 5) | 17u, "umov x17, v.d[1]");
                e.emit32(0xAA110210u, "orr x16, x16, x17");
                e.emit32(0xF100021Fu, "cmp x16, #0");
                e.bcond(0xBu, ins.target_label, "b.lt");
            } else {
                e.emit32(0x4E20A800u | (sz << 22) | (uint32_t(a) << 5) | 16u, "cmlt #0");
                e.emit32(0x9E660000u | (16u << 5) | 16u, "fmov x16, d16");
                e.emit32(0x4E183C00u | (16u << 5) | 17u, "umov x17, v16.d[1]");
                e.emit32(0xAA110210u, "orr x16, x16, x17");
                e.emit_cbnz(16u, ins.target_label, "cbnz");
            }
            break;
        }
        case MachOp::VecMaskToBits: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            const uint8_t d = e.plan.vregs[ins.dst].spilled ? 16u : e.plan.vregs[ins.dst].phys_reg;
            if (elem == VecElem::I64) {
                e.emit32(0x9E660000u | (uint32_t(a) << 5) | 16u, "fmov x16, d");
                e.emit32(0x4E183C00u | (uint32_t(a) << 5) | 17u, "umov x17, v.d[1]");
                e.emit32(0xD37FFC00u | (16u << 5) | 16u, "lsr x16, x16, #63");
                e.emit32(0xD37FFC00u | (17u << 5) | 17u, "lsr x17, x17, #63");
                e.emit32(0xAA110600u | d, "orr d, x16, x17, lsl #1");
            } else if (elem == VecElem::I32) {
                e.emit32(0x4F210400u | (uint32_t(a) << 5) | 16u, "sshr.4s #31");
                e.mov_imm(16u, 0x0000000200000001LL);
                e.mov_imm(17u, 0x0000000800000004LL);
                e.emit32(0x9E670000u | (16u << 5) | 17u, "fmov d17, x16");
                e.emit32(0x4E181C00u | (17u << 5) | 17u, "ins v17.d[1], x17");
                e.emit32(0x4E201C00u | (17u << 16) | (16u << 5) | 16u, "and.16b");
                e.emit32(0x4EB1B800u | (16u << 5) | 16u, "addv.4s");
                e.emit32(0x0E043C00u | (16u << 5) | d, "umov w, v16.s[0]");
            } else if (elem == VecElem::I16) {
                e.emit32(0x4F110400u | (uint32_t(a) << 5) | 16u, "sshr.8h #15");
                e.mov_imm(16u, 0x0008000400020001LL);
                e.mov_imm(17u, 0x0080004000200010LL);
                e.emit32(0x9E670000u | (16u << 5) | 17u, "fmov d17, x16");
                e.emit32(0x4E181C00u | (17u << 5) | 17u, "ins v17.d[1], x17");
                e.emit32(0x4E201C00u | (17u << 16) | (16u << 5) | 16u, "and.16b");
                e.emit32(0x4E71B800u | (16u << 5) | 16u, "addv.8h");
                e.emit32(0x0E023C00u | (16u << 5) | d, "umov w, v16.h[0]");
            } else {
                // U8: split low 8B and high 8B before `addv.8b` so sums stay in [0..255] (zero 8-bit overflow!).
                e.emit32(0x4F090400u | (uint32_t(a) << 5) | 16u, "sshr.16b #7");
                e.mov_imm(16u, static_cast<int64_t>(0x8040201008040201ULL));
                e.emit32(0x4E080C00u | (16u << 5) | 17u, "dup.2d v17, x16");
                e.emit32(0x4E201C00u | (17u << 16) | (16u << 5) | 16u, "and.16b");
                e.emit32(0x6E004000u | (16u << 16) | (16u << 5) | 17u, "ext.16b #8");
                e.emit32(0x0E31B800u | (16u << 5) | 16u, "addv.8b lo");
                e.emit32(0x0E31B800u | (17u << 5) | 17u, "addv.8b hi");
                e.emit32(0x0E013C00u | (16u << 5) | 16u, "umov w16, v16.b[0]");
                e.emit32(0x0E013C00u | (17u << 5) | 17u, "umov w17, v17.b[0]");
                e.emit32(0xAA112200u | d, "orr d, x16, x17, lsl #8");
            }
            if (e.plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
            break;
        }
        case MachOp::VecReduceAdd: {
            const uint8_t a = e.ld_v(ins.lhs, 16u);
            if (elem == VecElem::F64) {
                const uint8_t d = e.plan.vregs[ins.dst].spilled ? 16u : e.plan.vregs[ins.dst].phys_reg;
                e.emit32(0x7E70D800u | (uint32_t(a) << 5) | d, "faddp d, v.2d");
                if (e.plan.vregs[ins.dst].spilled) e.st_f(ins.dst, d);
            } else {
                const uint8_t d = e.plan.vregs[ins.dst].spilled ? 16u : e.plan.vregs[ins.dst].phys_reg;
                e.emit32(0x5EF1B800u | (uint32_t(a) << 5) | 16u, "addp d16, v.2d");
                e.emit32(0x9E660000u | (16u << 5) | d, "fmov x, d16");
                if (e.plan.vregs[ins.dst].spilled) e.st_g(ins.dst, d);
            }
            break;
        }
        default: break;
    }
}

} // namespace v16::substrate::detail
