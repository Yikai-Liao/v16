// SPDX-License-Identifier: MIT
#include "substrate/hwy_splice.hpp"

#include <cstring>

#include "substrate/hwy_stencils_gen.hpp"

namespace v16::substrate {
namespace {

using stencils::StencilId;
using stencils::StencilSpan;

bool resolve_stencil(const VecStep& s, StencilId& out) noexcept {
    if (s.dst > 3 || s.lhs > 3 || s.rhs > 3) return false;
    auto bin_lookup = [&](const StencilId (&tbl)[12], uint8_t d, uint8_t a, uint8_t b, StencilId& r) -> bool {
        // Order matches FOR_BIN in tools/extract_hwy_stencils.py:
        // (0,0,1),(0,1,0),(0,0,2),(0,2,0),(0,0,3),(0,3,0),(1,1,2),(1,2,1),(1,1,3),(1,3,1),(2,2,3),(2,3,2)
        struct Key { uint8_t d, a, b; };
        static constexpr Key kKeys[12] = {
            {0,0,1},{0,1,0},{0,0,2},{0,2,0},{0,0,3},{0,3,0},
            {1,1,2},{1,2,1},{1,1,3},{1,3,1},{2,2,3},{2,3,2}
        };
        for (int i = 0; i < 12; ++i)
            if (kKeys[i].d == d && kKeys[i].a == a && kKeys[i].b == b) { r = tbl[i]; return true; }
        return false;
    };

    switch (s.op) {
        case VecOp::LoadF64: {
            static constexpr StencilId k[4] = {StencilId::st_load_f64_0, StencilId::st_load_f64_1, StencilId::st_load_f64_2, StencilId::st_load_f64_3};
            out = k[s.dst]; return true;
        }
        case VecOp::BcastF64: {
            static constexpr StencilId k[4] = {StencilId::st_bcast_f64_0, StencilId::st_bcast_f64_1, StencilId::st_bcast_f64_2, StencilId::st_bcast_f64_3};
            out = k[s.dst]; return true;
        }
        case VecOp::StoreF64: {
            static constexpr StencilId k[4] = {StencilId::st_store_f64_0, StencilId::st_store_f64_1, StencilId::st_store_f64_2, StencilId::st_store_f64_3};
            out = k[s.dst]; return true;
        }
        case VecOp::MovF64: {
            if (s.dst == s.lhs) return false;
            struct MK { uint8_t d, a; StencilId id; };
            static constexpr MK k[12] = {
                {0,1,StencilId::st_mov_0_1},{0,2,StencilId::st_mov_0_2},{0,3,StencilId::st_mov_0_3},
                {1,0,StencilId::st_mov_1_0},{1,2,StencilId::st_mov_1_2},{1,3,StencilId::st_mov_1_3},
                {2,0,StencilId::st_mov_2_0},{2,1,StencilId::st_mov_2_1},{2,3,StencilId::st_mov_2_3},
                {3,0,StencilId::st_mov_3_0},{3,1,StencilId::st_mov_3_1},{3,2,StencilId::st_mov_3_2},
            };
            for (const auto& m : k) if (m.d == s.dst && m.a == s.lhs) { out = m.id; return true; }
            return false;
        }
        case VecOp::NegF64: {
            static constexpr StencilId k[4] = {StencilId::st_neg_0, StencilId::st_neg_1, StencilId::st_neg_2, StencilId::st_neg_3};
            out = k[s.dst]; return true;
        }
        case VecOp::AbsF64: {
            static constexpr StencilId k[4] = {StencilId::st_abs_0, StencilId::st_abs_1, StencilId::st_abs_2, StencilId::st_abs_3};
            out = k[s.dst]; return true;
        }
        case VecOp::SqrtF64: {
            static constexpr StencilId k[4] = {StencilId::st_sqrt_0, StencilId::st_sqrt_1, StencilId::st_sqrt_2, StencilId::st_sqrt_3};
            out = k[s.dst]; return true;
        }
        case VecOp::AddF64: {
            static constexpr StencilId k[12] = {
                StencilId::st_add_0_0_1, StencilId::st_add_0_1_0, StencilId::st_add_0_0_2, StencilId::st_add_0_2_0,
                StencilId::st_add_0_0_3, StencilId::st_add_0_3_0, StencilId::st_add_1_1_2, StencilId::st_add_1_2_1,
                StencilId::st_add_1_1_3, StencilId::st_add_1_3_1, StencilId::st_add_2_2_3, StencilId::st_add_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::SubF64: {
            static constexpr StencilId k[12] = {
                StencilId::st_sub_0_0_1, StencilId::st_sub_0_1_0, StencilId::st_sub_0_0_2, StencilId::st_sub_0_2_0,
                StencilId::st_sub_0_0_3, StencilId::st_sub_0_3_0, StencilId::st_sub_1_1_2, StencilId::st_sub_1_2_1,
                StencilId::st_sub_1_1_3, StencilId::st_sub_1_3_1, StencilId::st_sub_2_2_3, StencilId::st_sub_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::MulF64: {
            if (s.dst == s.lhs && s.lhs == s.rhs) {
                static constexpr StencilId sq[4] = {StencilId::st_mul_0_0_0, StencilId::st_mul_1_1_1, StencilId::st_mul_2_2_2, StencilId::st_mul_3_3_3};
                out = sq[s.dst]; return true;
            }
            static constexpr StencilId k[12] = {
                StencilId::st_mul_0_0_1, StencilId::st_mul_0_1_0, StencilId::st_mul_0_0_2, StencilId::st_mul_0_2_0,
                StencilId::st_mul_0_0_3, StencilId::st_mul_0_3_0, StencilId::st_mul_1_1_2, StencilId::st_mul_1_2_1,
                StencilId::st_mul_1_1_3, StencilId::st_mul_1_3_1, StencilId::st_mul_2_2_3, StencilId::st_mul_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::DivF64: {
            static constexpr StencilId k[12] = {
                StencilId::st_div_0_0_1, StencilId::st_div_0_1_0, StencilId::st_div_0_0_2, StencilId::st_div_0_2_0,
                StencilId::st_div_0_0_3, StencilId::st_div_0_3_0, StencilId::st_div_1_1_2, StencilId::st_div_1_2_1,
                StencilId::st_div_1_1_3, StencilId::st_div_1_3_1, StencilId::st_div_2_2_3, StencilId::st_div_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::MinF64: {
            static constexpr StencilId k[12] = {
                StencilId::st_min_0_0_1, StencilId::st_min_0_1_0, StencilId::st_min_0_0_2, StencilId::st_min_0_2_0,
                StencilId::st_min_0_0_3, StencilId::st_min_0_3_0, StencilId::st_min_1_1_2, StencilId::st_min_1_2_1,
                StencilId::st_min_1_1_3, StencilId::st_min_1_3_1, StencilId::st_min_2_2_3, StencilId::st_min_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::MaxF64: {
            static constexpr StencilId k[12] = {
                StencilId::st_max_0_0_1, StencilId::st_max_0_1_0, StencilId::st_max_0_0_2, StencilId::st_max_0_2_0,
                StencilId::st_max_0_0_3, StencilId::st_max_0_3_0, StencilId::st_max_1_1_2, StencilId::st_max_1_2_1,
                StencilId::st_max_1_1_3, StencilId::st_max_1_3_1, StencilId::st_max_2_2_3, StencilId::st_max_2_3_2
            };
            return bin_lookup(k, s.dst, s.lhs, s.rhs, out);
        }
        case VecOp::FmaF64: {
            uint8_t a = s.lhs, b = s.rhs;
            if (a > b) { uint8_t t = a; a = b; b = t; }
            if (s.dst == 0 && a == 1 && b == 2) { out = StencilId::st_fma_0_1_2; return true; }
            if (s.dst == 0 && a == 1 && b == 1) { out = StencilId::st_fma_0_1_1; return true; }
            if (s.dst == 0 && a == 2 && b == 3) { out = StencilId::st_fma_0_2_3; return true; }
            if (s.dst == 1 && a == 2 && b == 3) { out = StencilId::st_fma_1_2_3; return true; }
            if (s.dst == 1 && a == 2 && b == 2) { out = StencilId::st_fma_1_2_2; return true; }
            return false;
        }
        case VecOp::FnmaF64: {
            uint8_t a = s.lhs, b = s.rhs;
            if (a > b) { uint8_t t = a; a = b; b = t; }
            if (s.dst == 0 && a == 1 && b == 2) { out = StencilId::st_fnma_0_1_2; return true; }
            if (s.dst == 0 && a == 1 && b == 1) { out = StencilId::st_fnma_0_1_1; return true; }
            if (s.dst == 0 && a == 2 && b == 3) { out = StencilId::st_fnma_0_2_3; return true; }
            if (s.dst == 1 && a == 2 && b == 3) { out = StencilId::st_fnma_1_2_3; return true; }
            return false;
        }
    }
    return false;
}

inline void emit_u32(ArenaVec<uint8_t>& buf, uint32_t w) noexcept {
    uint8_t b[4];
    std::memcpy(b, &w, 4);
    (void)buf.append(b, 4);
}

inline void emit_bytes(ArenaVec<uint8_t>& buf, const uint8_t* p, size_t n) noexcept {
    (void)buf.append(p, n);
}

CompiledArtifact splice_impl(CompileArena& arena, std::span<const VecStep> body,
                             const HostSimdWitness& witness, bool is_reduce) noexcept {
    CompiledArtifact art;
    art.arch = witness.arch;
    if (arena.oom()) {
        art.error = "COMPILE_ARENA_OOM";
        return art;
    }
    if (!witness.can_splice_f64()) {
        art.error = "WITNESS_SCALAR_ONLY";
        return art;
    }
    if (body.empty()) {
        art.error = "EMPTY_VEC_BODY";
        return art;
    }

    const StencilSpan* tbl = witness.select_stencils();
    ArenaVec<StencilSpan> spans(arena);
    if (!spans.reserve(body.size())) {
        art.error = "COMPILE_ARENA_OOM";
        return art;
    }
    for (const auto& step : body) {
        if (step.op == VecOp::MovF64 && step.dst == step.lhs) continue;
        StencilId sid{};
        if (!resolve_stencil(step, sid)) {
            art.error = "UNSUPPORTED_VEC_STEP";
            return art;
        }
        if (!spans.push_back(tbl[static_cast<uint16_t>(sid)])) {
            art.error = "COMPILE_ARENA_OOM";
            return art;
        }
    }

    const size_t passes = witness.step_f64() / 4; // 1 for 4-lane, 2 for 8-lane (64B cache line), 4 for 16-lane
    ArenaVec<uint8_t> code(arena);
    if (!code.reserve(128 + spans.size() * passes * 12)) {
        art.error = "COMPILE_ARENA_OOM";
        return art;
    }

    if (witness.arch == TargetArch::ARM64) {
        emit_u32(code, 0xF100001Fu); // cmp x0, #0
        size_t br_exit_off = code.size();
        emit_u32(code, 0x5400000Du); // b.le exit (patched below)

        if (is_reduce) {
            // IEEE-754 additive identity is `-0.0` (0x8000'0000'0000'0000): preserves `-0.0 + (-0.0) == -0.0`.
            emit_u32(code, 0xD2F00010u); // movz x16, #0x8000, lsl #48 (-0.0 bits)
            emit_u32(code, 0x4E181E00u); // ins v0.d[1], x16 (keep init_acc in d0 = v0.d[0])
            emit_u32(code, 0x4E080E01u); // dup v1.2d, x16 (v1 = [-0.0, -0.0])
        }
        emit_u32(code, 0xAA0103E3u); // mov x3, x1 (tape_base)
        emit_u32(code, 0xAA0003E1u); // mov x1, x0 (end_bytes)
        emit_u32(code, 0xD2800000u); // mov x0, #0 (off = 0)

        const size_t loop_top = code.size();
        for (size_t p = 0; p < passes; ++p) {
            emit_u32(code, 0xAA0303E2u); // mov x2, x3 (tape = tape_base)
            for (const auto& sp : spans) emit_bytes(code, sp.ptr, sp.len);
            emit_u32(code, 0x91008000u); // add x0, x0, #32
        }
        emit_u32(code, 0xEB01001Fu); // cmp x0, x1
        const int32_t back_words = static_cast<int32_t>(intptr_t(loop_top) - intptr_t(code.size())) / 4;
        emit_u32(code, 0x5400000Bu | ((static_cast<uint32_t>(back_words) & 0x7FFFFu) << 5)); // b.lt loop_top

        if (is_reduce) {
            emit_u32(code, 0x4E61D400u); // fadd v0.2d, v0.2d, v1.2d
            emit_u32(code, 0x7E70D800u); // faddp d0, v0.2d
        }
        const size_t exit_pos = code.size();
        emit_u32(code, 0xD65F03C0u); // ret
        if (arena.oom() || br_exit_off + 4u > code.size()) {
            art.error = "COMPILE_ARENA_OOM";
            return art;
        }
        const int32_t exit_words = static_cast<int32_t>(intptr_t(exit_pos) - intptr_t(br_exit_off)) / 4;
        uint32_t patched_ble = 0x5400000Du | ((static_cast<uint32_t>(exit_words) & 0x7FFFFu) << 5);
        std::memcpy(code.data() + br_exit_off, &patched_ble, 4);
        art.raw_buffer = code.span();
        return art;
    }

    if (witness.arch == TargetArch::X86_64) {
        const uint8_t test_rdi[] = {0x48, 0x85, 0xFF}; // testq %rdi, %rdi
        emit_bytes(code, test_rdi, sizeof(test_rdi));
        const uint8_t jle_placeholder[] = {0x0F, 0x8E, 0, 0, 0, 0}; // jle exit
        const size_t jle_disp_off = code.size() + 2;
        emit_bytes(code, jle_placeholder, sizeof(jle_placeholder));

        if (is_reduce) {
            // IEEE-754 additive identity is `-0.0` (0x8000'0000'0000'0000) in non-primary lanes 1..3.
            const uint8_t init_neg_zero[] = {
                0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, // movabs rax, -0.0
                0xC4, 0xE1, 0xF9, 0x6E, 0xC8,                               // vmovq xmm1, rax
                0xC4, 0xE2, 0x7D, 0x59, 0xC9,                               // vpbroadcastq ymm1, xmm1
                0xC4, 0xE3, 0x75, 0x0D, 0xC0, 0x01,                         // vblendpd ymm0, ymm1, ymm0, 0x1
            };
            emit_bytes(code, init_neg_zero, sizeof(init_neg_zero));
        }
        const uint8_t setup_regs[] = {
            0x48, 0x89, 0xF1, // movq %rsi, %rcx
            0x48, 0x89, 0xFE, // movq %rdi, %rsi
            0x31, 0xFF        // xorl %edi, %edi
        };
        emit_bytes(code, setup_regs, sizeof(setup_regs));

        const size_t loop_top = code.size();
        const uint8_t reset_tape[] = {0x48, 0x89, 0xCA}; // movq %rcx, %rdx
        const uint8_t add_32[] = {0x48, 0x83, 0xC7, 0x20}; // addq $32, %rdi
        for (size_t p = 0; p < passes; ++p) {
            emit_bytes(code, reset_tape, sizeof(reset_tape));
            for (const auto& sp : spans) emit_bytes(code, sp.ptr, sp.len);
            emit_bytes(code, add_32, sizeof(add_32));
        }
        const uint8_t cmp_rsi[] = {0x48, 0x39, 0xF7}; // cmpq %rsi, %rdi
        emit_bytes(code, cmp_rsi, sizeof(cmp_rsi));
        const uint8_t jl_hdr[] = {0x0F, 0x8C};
        emit_bytes(code, jl_hdr, 2);
        const int32_t back_disp = static_cast<int32_t>(intptr_t(loop_top) - intptr_t(code.size() + 4));
        uint8_t bd[4];
        std::memcpy(bd, &back_disp, 4);
        emit_bytes(code, bd, 4);

        if (is_reduce) {
            const uint8_t hsum[] = {
                0xC4, 0xE3, 0x7D, 0x19, 0xC1, 0x01, // vextractf128 $1, %ymm0, %xmm1
                0xC5, 0xF9, 0x58, 0xC1,             // vaddpd %xmm1, %xmm0, %xmm0
                0xC5, 0xF9, 0x7C, 0xC0              // vhaddpd %xmm0, %xmm0, %xmm0
            };
            emit_bytes(code, hsum, sizeof(hsum));
        }
        if (witness.needs_vzeroupper) {
            const uint8_t vzu[] = {0xC5, 0xF8, 0x77}; // vzeroupper
            emit_bytes(code, vzu, sizeof(vzu));
        }

        const size_t exit_pos = code.size();
        (void)code.push_back(0xC3); // ret
        if (arena.oom() || jle_disp_off + 4u > code.size()) {
            art.error = "COMPILE_ARENA_OOM";
            return art;
        }
        const int32_t fwd_disp = static_cast<int32_t>(intptr_t(exit_pos) - intptr_t(jle_disp_off + 4));
        std::memcpy(code.data() + jle_disp_off, &fwd_disp, 4);
        art.raw_buffer = code.span();
        return art;
    }

    art.error = "UNSUPPORTED_ARCH";
    return art;
}

} // namespace

CompiledArtifact splice_vec_loop(CompileArena& arena, std::span<const VecStep> body,
                                 const HostSimdWitness& witness) noexcept {
    return splice_impl(arena, body, witness, false);
}

CompiledArtifact splice_vec_reduce_f64(CompileArena& arena, std::span<const VecStep> body,
                                       const HostSimdWitness& witness) noexcept {
    return splice_impl(arena, body, witness, true);
}

} // namespace v16::substrate
