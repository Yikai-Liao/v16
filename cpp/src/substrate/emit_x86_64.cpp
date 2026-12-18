// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <cstdio>
#include <cstring>

namespace v16::substrate::detail {
namespace {

void append_modrm(uint8_t* buf, size_t& n, uint8_t rf, uint8_t base, int32_t disp) noexcept {
    if (disp == 0 && (base & 7u) != 5u) {
        buf[n++] = uint8_t(((rf & 7u) << 3) | (base & 7u));
        if ((base & 7u) == 4u) buf[n++] = 0x24u;
    } else if (disp >= -128 && disp <= 127) {
        buf[n++] = uint8_t(0x40u | ((rf & 7u) << 3) | (base & 7u));
        if ((base & 7u) == 4u) buf[n++] = 0x24u;
        buf[n++] = uint8_t(int8_t(disp));
    } else {
        buf[n++] = uint8_t(0x80u | ((rf & 7u) << 3) | (base & 7u));
        if ((base & 7u) == 4u) buf[n++] = 0x24u;
        std::memcpy(buf + n, &disp, 4);
        n += 4;
    }
}

struct X64Emitter {
    const MachProgram&       prog;
    const RuntimeArchSpec&   spec;
    const AllocPlan&         plan;
    CompiledArtifact&        out;
    InspectArtifact*         inspect_out;
    arena_vec<uint8_t>&      raw;
    arena_vec<Fixup>&        fxs;
    arena_vec<mach_pc_mark>& pc_marks;
    bool                     use_vex    = false;
    uint32_t                 cp_bytes   = 0;
    int32_t                  spill_base = 0, scratch_low = 0, save_base = 0;
    uint32_t                 ssa = 0, line = 0;

    [[nodiscard]] uint32_t code_pos() const noexcept { return uint32_t(raw.size() - cp_bytes); }
    [[nodiscard]] static constexpr uint8_t rex(bool w, uint8_t r, uint8_t b) noexcept {
        return uint8_t(0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | ((b >> 3) & 1u));
    }
    static size_t vex_hdr(
        uint8_t* buf, uint8_t pp, bool w, uint8_t r, uint8_t v, uint8_t b
    ) noexcept {
        const uint8_t ri = uint8_t((~(r >> 3) & 1u) << 7), bi = uint8_t((~(b >> 3) & 1u) << 5);
        const uint8_t vi = uint8_t((~v & 0xFu) << 3);
        if (!w && bi != 0u) {
            buf[0] = 0xC5u;
            buf[1] = uint8_t(ri | vi | (pp & 3u));
            return 2u;
        }
        buf[0] = 0xC4u;
        buf[1] = uint8_t(ri | 0x40u | bi | 1u);
        buf[2] = uint8_t((w ? 0x80u : 0u) | vi | (pp & 3u));
        return 3u;
    }

    void push_disasm(uint32_t off, const uint8_t* p, size_t n, std::string m) noexcept {
        if (!inspect_out) return;
        try {
            inspect_out->disasm.push_back({off, ssa, line, hex_enc(p, n), std::move(m)});
        } catch (...) { out.error = "INSPECT_ALLOC_FAILED"; }
    }

    uint32_t emit_v(const uint8_t* p, size_t n, const char* m) noexcept {
        const uint32_t off = code_pos();
        (void)raw.append(p, n);
        (void)pc_marks.push_back({off, ssa});
        if (inspect_out) push_disasm(off, p, n, std::string(m));
        return off;
    }
    uint32_t emit_b(std::initializer_list<uint8_t> bs, const char* m) noexcept {
        return emit_v(bs.begin(), bs.size(), m);
    }
    uint32_t emit_i32(std::initializer_list<uint8_t> pfx, int32_t v, const char* m) noexcept {
        uint8_t buf[16];
        std::memcpy(buf, pfx.begin(), pfx.size());
        std::memcpy(buf + pfx.size(), &v, 4);
        return emit_v(buf, pfx.size() + 4u, m);
    }
    uint32_t emit_lbl(std::initializer_list<uint8_t> bs, const char* nm, uint16_t lbl) noexcept {
        const uint32_t off = code_pos();
        (void)raw.append(bs.begin(), bs.size());
        (void)pc_marks.push_back({off, ssa});
        if (inspect_out) {
            char mb[48];
            std::snprintf(mb, sizeof(mb), "%s L%u", nm, unsigned(lbl));
            push_disasm(off, bs.begin(), bs.size(), std::string(mb));
        }
        return off;
    }

    void rex_rr(uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        emit_b({rex(true, rf, rmf), op, uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u))}, m);
    }
    void mov_r(uint8_t d, uint8_t s, const char* m = "mov") noexcept {
        if (d != s) rex_rr(0x89, s, d, m);
    }
    void sse_rr(uint8_t pfx, bool w, uint8_t op, uint8_t rf, uint8_t rmf, const char* m) noexcept {
        uint8_t       buf[6];
        size_t        n  = 0;
        const uint8_t rx = rex(w, rf, rmf);
        if (pfx) buf[n++] = pfx;
        if (rx != 0x40u) buf[n++] = rx;
        buf[n++] = 0x0Fu;
        buf[n++] = op;
        buf[n++] = uint8_t(0xC0u | ((rf & 7u) << 3) | (rmf & 7u));
        emit_v(buf, n, m);
    }
    void vex_rr(
        uint8_t pp, bool w, uint8_t op, uint8_t r, uint8_t v, uint8_t rm, const char* m
    ) noexcept {
        uint8_t buf[8];
        size_t  n = vex_hdr(buf, pp, w, r, v, rm);
        buf[n++]  = op;
        buf[n++]  = uint8_t(0xC0u | ((r & 7u) << 3) | (rm & 7u));
        emit_v(buf, n, m);
    }
    void vex_sd(uint8_t op, uint8_t d, uint8_t v, uint8_t rm, const char* m) noexcept {
        vex_rr(3u, false, op, d, v, rm, m);
    }
    void sse_sd(uint8_t op, uint8_t d, uint8_t rm, const char* m) noexcept {
        sse_rr(0xF2u, false, op, d, rm, m);
    }

    void emit_mem(
        uint8_t     pfx,
        bool        w,
        bool        frex,
        uint8_t     op1,
        uint8_t     op2,
        bool        two,
        uint8_t     rf,
        uint8_t     base,
        int32_t     disp,
        const char* m
    ) noexcept {
        uint8_t buf[16];
        size_t  n = 0;
        if (pfx) buf[n++] = pfx;
        const uint8_t rx = rex(w, rf, base);
        if (rx != 0x40u || frex) buf[n++] = rx;
        buf[n++] = op1;
        if (two) buf[n++] = op2;
        append_modrm(buf, n, rf, base, disp);
        emit_v(buf, n, m);
    }
    void vex_mem(
        uint8_t pp, uint8_t op, uint8_t rf, uint8_t v, uint8_t base, int32_t disp, const char* m
    ) noexcept {
        uint8_t buf[16];
        size_t  n = vex_hdr(buf, pp, false, rf, v, base);
        buf[n++]  = op;
        append_modrm(buf, n, rf, base, disp);
        emit_v(buf, n, m);
    }
    void mem64(uint8_t op, uint8_t r, uint8_t base, int32_t disp, const char* m) noexcept {
        emit_mem(0, true, true, op, 0, false, r, base, disp, m);
    }

    void mov_imm64(uint8_t d, int32_t imm, bool keep_flags = false) noexcept {
        if (imm == 0 && !keep_flags) {
            const uint8_t mr = uint8_t(0xC0u | ((d & 7u) << 3) | (d & 7u));
            if (d >= 8)
                emit_b({0x45, 0x31, mr}, "xor r32,r32");
            else
                emit_b({0x31, mr}, "xor r32,r32");
        } else if (imm >= 0) {
            if (d >= 8)
                emit_i32({0x41, uint8_t(0xB8u + (d & 7u))}, imm, "mov r32, imm");
            else
                emit_i32({uint8_t(0xB8u + d)}, imm, "mov r32, imm");
        } else {
            emit_i32({rex(true, 0, d), 0xC7, uint8_t(0xC0u | (d & 7u))}, imm, "mov r64, imm32");
        }
    }

    void ld_cp(uint8_t d, uint16_t ci) noexcept {
        const int32_t disp = int32_t(ci * 8u) - int32_t(raw.size() + 7u);
        emit_i32({rex(true, d, 0), 0x8B, uint8_t(0x05u | ((d & 7u) << 3))}, disp, "mov [rip]");
    }
    void ld_cp_f64(uint8_t d, uint16_t ci) noexcept {
        const uint8_t mr = uint8_t(0x05u | ((d & 7u) << 3));
        if (use_vex) {
            const int32_t disp = int32_t(ci * 8u) - int32_t(raw.size() + 8u);
            emit_i32(
                {0xC5u, uint8_t(((~(d >> 3) & 1u) << 7) | 0x7Bu), 0x10u, mr}, disp, "vmovsd [rip]"
            );
        } else if (d >= 8) {
            emit_i32(
                {0xF2, 0x44, 0x0F, 0x10, mr},
                int32_t(ci * 8u) - int32_t(raw.size() + 9u),
                "movsd [rip]"
            );
        } else {
            emit_i32(
                {0xF2, 0x0F, 0x10, mr}, int32_t(ci * 8u) - int32_t(raw.size() + 8u), "movsd [rip]"
            );
        }
    }
    void slot_addr(uint8_t d, int32_t sym_off) noexcept {
        mem64(0x8D, d, 5, -scratch_low + prog.resolve_slot_offset(sym_off), "lea slot_addr");
    }

    void mov_f(uint8_t d, uint8_t s) noexcept {
        if (d != s)
            use_vex ? vex_rr(1u, false, 0x28u, d, 0u, s, "vmovapd") : sse_sd(0x10, d, s, "movsd");
    }
    void load_f_mem(uint8_t d, uint8_t base, int32_t disp, const char* m) noexcept {
        use_vex ? vex_mem(3u, 0x10u, d, 0u, base, disp, m) :
                  emit_mem(0xF2, false, false, 0x0F, 0x10, true, d, base, disp, m);
    }
    void store_f_mem(uint8_t v, uint8_t base, int32_t disp, const char* m) noexcept {
        use_vex ? vex_mem(3u, 0x11u, v, 0u, base, disp, m) :
                  emit_mem(0xF2, false, false, 0x0F, 0x11, true, v, base, disp, m);
    }

    void emit_remat_g(uint16_t v, uint8_t d, bool keep_flags = false) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::MovImm64)
            mov_imm64(d, def.imm64, keep_flags);
        else if (def.op == MachOp::LoadConstPool)
            ld_cp(d, def.const_idx);
        else if (def.op == MachOp::StackSlotAddr)
            slot_addr(d, def.imm32);
    }
    void emit_remat_f(uint16_t v, uint8_t d) noexcept {
        const auto& def = prog.insts[plan.remat_def[v]];
        if (def.op == MachOp::LoadConstF64) ld_cp_f64(d, def.const_idx);
    }

    uint8_t ld_g(uint16_t v, uint8_t sc, bool keep_flags = false) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_g(v, sc, keep_flags), sc;
        return mem64(0x8B, sc, 5, -(spill_base + vi.spill_offset), "ld spill gpr"), sc;
    }
    void st_g(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_r(vi.phys_reg, s);
        if (!plan.is_remat(v)) mem64(0x89, s, 5, -(spill_base + vi.spill_offset), "st spill gpr");
    }
    uint8_t ld_f(uint16_t v, uint8_t sc) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return vi.phys_reg;
        if (plan.is_remat(v)) return emit_remat_f(v, sc), sc;
        return load_f_mem(sc, 5, -(spill_base + vi.spill_offset), "ld spill fpr"), sc;
    }
    void st_f(uint16_t v, uint8_t s) noexcept {
        const auto& vi = plan.vregs[v];
        if (!vi.spilled) return mov_f(vi.phys_reg, s);
        if (!plan.is_remat(v)) store_f_mem(s, 5, -(spill_base + vi.spill_offset), "st spill fpr");
    }

    void jcc32(uint8_t cc2, uint16_t lbl, const char* nm) noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        (void)fxs.push_back({emit_lbl({0x0F, cc2, 0, 0, 0, 0}, nm, lbl), di, lbl, 1});
    }
    void jmp(uint16_t lbl, uint8_t op = 0xE9, const char* nm = "jmp") noexcept {
        const uint32_t di = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
        (void)fxs.push_back({emit_lbl({op, 0, 0, 0, 0}, nm, lbl), di, lbl, 0});
    }
};

}   // namespace

/// Lower register-allocated Unified64 MachProgram into System V / Win64 x86-64 machine code.
void compile_x86_64(
    const MachProgram&     prog,
    const RuntimeArchSpec& spec,
    const AllocPlan&       plan,
    CompileOptions         opts,
    CompiledArtifact&      out,
    InspectArtifact*       inspect_out
) noexcept {
    compile_arena& arena = prog.arena();
    const uint32_t cpb   = uint32_t(prog.const_pool.size() * 8u);
    out.const_pool_bytes = out.entry_offset = cpb;

    arena_vec<uint8_t>      raw(arena);
    arena_vec<Fixup>        fxs(arena);
    arena_vec<uint32_t>     loff(arena), trelocs(arena);
    arena_vec<mach_pc_mark> marks(arena);
    const uint16_t          deopt_lbl = prog.num_labels;
    if (!raw.reserve(size_t(cpb) + prog.insts.size() * 8u + 128u) || !raw.resize_uninit(cpb)
        || !marks.reserve(prog.insts.size() * 2u + 16u)
        || !loff.resize(size_t(prog.num_labels) + 1u, 0xFFFFFFFFu)) {
        out.error = "COMPILE_ARENA_OOM";
        return;
    }
    for (size_t i = 0; i < prog.const_pool.size(); ++i)
        std::memcpy(raw.data() + i * 8u, &prog.const_pool[i].raw_bits, 8u);

    uint8_t sg[5], nsg = 0;
    for (uint8_t r : {uint8_t(3), uint8_t(12), uint8_t(13), uint8_t(14), uint8_t(15)})
        if ((plan.used_callee_gpr >> r) & 1u) sg[nsg++] = r;

    const int32_t  spill_base  = int32_t(nsg * 8u + 8u);
    const int32_t  scratch_low = spill_base + int32_t(plan.num_spill_slots * 8u)
                                 + int32_t((prog.scratch_bytes() + 7u) & ~7u);
    const int32_t  save_base   = scratch_low + 8;
    const uint32_t rbp_zone
        = (uint32_t(save_base + int32_t(plan.max_call_save_slots) * 8) + 15u) & ~15u;
    const uint32_t fb = (rbp_zone + (((plan.max_out_stack_args * 8u) + 15u) & ~15u) + 15u) & ~15u;
    serialize_deopt_meta(prog, plan, true, spill_base, -scratch_low, raw.data());

    const bool use_vex = opts.simd_mode == SimdMode::Avx2_256;
    X64Emitter e{
        prog,
        spec,
        plan,
        out,
        inspect_out,
        raw,
        fxs,
        marks,
        use_vex,
        cpb,
        spill_base,
        scratch_low,
        save_base,
        0,
        0
    };

    auto alu_imm = [&](uint8_t ext, uint8_t reg, int32_t imm, const char* m) noexcept {
        if (imm >= -128 && imm <= 127)
            e.emit_b(
                {X64Emitter::rex(true, 0, reg),
                 0x83,
                 uint8_t(ext | (reg & 7u)),
                 uint8_t(int8_t(imm))},
                m
            );
        else
            e.emit_i32({X64Emitter::rex(true, 0, reg), 0x81, uint8_t(ext | (reg & 7u))}, imm, m);
    };
    auto ucomisd = [&](uint8_t rf, uint8_t rmf, const char* m) noexcept {
        use_vex ? e.vex_rr(1u, false, 0x2Eu, rf, 0u, rmf, m) :
                  e.sse_rr(0x66u, false, 0x2Eu, rf, rmf, m);
    };

    e.emit_b({0x55}, "push rbp");
    e.emit_b({0x48, 0x89, 0xE5}, "mov rbp, rsp");
    if (fb > 0) alu_imm(0xE8u, 4, int32_t(fb), "sub rsp, fb");
    for (uint8_t i = 0; i < nsg; ++i)
        e.mem64(0x89, sg[i], 5, -int32_t((i + 1u) * 8u), "save callee");

    auto pmove = [&](bool flt, const MoveLoc& dst, const MoveLoc& src) noexcept {
        auto base_of = [&](const MoveLoc& m) noexcept -> uint8_t { return m.tag == 2u ? 4u : 5u; };
        auto off_of  = [&](const MoveLoc& m) noexcept -> int32_t {
            return m.tag == 2u ? m.offset :
                                 (m.tag == 1u ? 16 + m.offset : -(spill_base + m.offset));
        };
        auto ld_to = [&](uint8_t r) noexcept {
            if (src.kind == MoveLoc::Kind::Reg)
                flt ? e.mov_f(r, src.reg) : e.mov_r(r, src.reg, "mov pmove");
            else if (src.kind == MoveLoc::Kind::Remat)
                flt ? e.emit_remat_f(uint16_t(src.offset), r) :
                      e.emit_remat_g(uint16_t(src.offset), r);
            else
                flt ? e.load_f_mem(r, base_of(src), off_of(src), "ld pmove_xmm") :
                      e.mem64(0x8Bu, r, base_of(src), off_of(src), "ld pmove_gpr");
        };
        if (dst.kind == MoveLoc::Kind::Reg) return ld_to(dst.reg);
        const uint8_t sc = flt ? 14u : 10u;
        const uint8_t sr = (src.kind == MoveLoc::Kind::Reg) ? src.reg : (ld_to(sc), sc);
        flt ? e.store_f_mem(sr, base_of(dst), off_of(dst), "st pmove_xmm") :
              e.mem64(0x89u, sr, base_of(dst), off_of(dst), "st pmove_gpr");
    };
    auto xfer_saves = [&](bool ld, const CallSaveMasks& sv) noexcept {
        int32_t sl = 0;
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.gpr >> r) & 1u)
                e.mem64(
                    ld ? 0x8Bu : 0x89u,
                    r,
                    5,
                    -(save_base + (sl++) * 8),
                    ld ? "rest caller_gpr" : "save caller_gpr"
                );
        for (uint8_t r = 0; r < 16; ++r)
            if ((sv.fpr64 >> r) & 1u) {
                const int32_t o = -(save_base + (sl++) * 8);
                ld ? e.load_f_mem(r, 5, o, "rest caller_xmm") :
                     e.store_f_mem(r, 5, o, "save caller_xmm");
            }
    };
    auto epilogue = [&]() noexcept {
        for (uint8_t i = 0; i < nsg; ++i)
            e.mem64(0x8B, sg[i], 5, -int32_t((i + 1u) * 8u), "rest callee");
        e.emit_b({0x48, 0x89, 0xEC, 0x5D, 0xC3}, "leave; ret");
    };

    emit_abi_moves(AbiMoveDir::Params, e, {}, 10u, 14u, pmove);

    static constexpr uint8_t kJcc[10]
        = {0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83};
    static constexpr uint8_t kSetcc[10]
        = {0x94, 0x95, 0x9C, 0x9E, 0x9F, 0x9D, 0x92, 0x96, 0x97, 0x93};

    bool hot_done = false;
    for (const auto& blk : plan.layout) {
        if (blk.is_cold && !hot_done) {
            out.hot_code_bytes = e.code_pos();
            hot_done           = true;
        }
        for (uint32_t idx = blk.start; idx < blk.end; ++idx) {
            if (arena.oom()) return void(out.error = "COMPILE_ARENA_OOM");
            const auto& ins = prog.insts[idx];
            e.ssa           = ins.ssa_id;
            e.line          = ins.py_line;
            switch (ins.op) {
            case MachOp::Label:
                if (ins.target_label < loff.size()) loff[ins.target_label] = e.code_pos();
                break;
            case MachOp::MovImm64:
            case MachOp::LoadConstPool:
            case MachOp::StackSlotAddr: {
                if (plan.is_remat(ins.dst)) break;
                const uint8_t d = plan.dst_reg(ins.dst, 10);
                if (ins.op == MachOp::MovImm64)
                    e.mov_imm64(d, ins.imm64);
                else if (ins.op == MachOp::LoadConstPool)
                    e.ld_cp(d, ins.const_idx);
                else
                    e.slot_addr(d, ins.imm32);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::LoadConstF64:
                if (!plan.is_remat(ins.dst)) {
                    const uint8_t d = plan.dst_reg(ins.dst, 14);
                    e.ld_cp_f64(d, ins.const_idx);
                    e.st_f(ins.dst, d);
                }
                break;
            case MachOp::MovReg: e.st_g(ins.dst, e.ld_g(ins.lhs, 10)); break;
            case MachOp::MovF64: e.st_f(ins.dst, e.ld_f(ins.lhs, 14)); break;
            case MachOp::LoadI64:
            case MachOp::LoadU32:
            case MachOp::LoadS32:
            case MachOp::LoadU16:
            case MachOp::LoadS16:
            case MachOp::LoadU8:
            case MachOp::LoadS8: {
                const uint8_t                k      = uint8_t(ins.op) - uint8_t(MachOp::LoadI64);
                static constexpr uint8_t     kO1[7] = {0x8B, 0x8B, 0x63, 0x0F, 0x0F, 0x0F, 0x0F};
                static constexpr uint8_t     kO2[7] = {0, 0, 0, 0xB7, 0xBF, 0xB6, 0xBE};
                static constexpr const char* kMn[7]
                    = {"mov r64,[m]",
                       "mov r32,[m]",
                       "movsxd",
                       "movzx u16",
                       "movsx s16",
                       "movzx u8",
                       "movsx s8"};
                const uint8_t b = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 11);
                const bool    w64 = ins.op != MachOp::LoadU32;
                e.emit_mem(0, w64, w64, kO1[k], kO2[k], k >= 3u, d, b, ins.imm32, kMn[k]);
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::StoreI64:
            case MachOp::StoreI32:
            case MachOp::StoreI16:
            case MachOp::StoreU8: {
                const bool  is64 = ins.op == MachOp::StoreI64, is16 = ins.op == MachOp::StoreI16,
                            is8 = ins.op == MachOp::StoreU8;
                const char* mn  = is64 ?
                                      "mov [m],r64" :
                                      (is16 ? "mov [m],r16" : (is8 ? "mov [m],r8" : "mov [m],r32"));
                e.emit_mem(
                    is16 ? 0x66u : 0u,
                    is64,
                    is64 || is8,
                    is8 ? 0x88u : 0x89u,
                    0,
                    false,
                    e.ld_g(ins.rhs, 11),
                    e.ld_g(ins.lhs, 10),
                    ins.imm32,
                    mn
                );
                break;
            }
            case MachOp::LoadF64: {
                const uint8_t b = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
                e.load_f_mem(d, b, ins.imm32, use_vex ? "vmovsd xmm,[m]" : "movsd xmm,[m]");
                e.st_f(ins.dst, d);
                break;
            }
            case MachOp::LoadF32AsF64: {
                const uint8_t b = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
                if (use_vex) {
                    e.vex_rr(1u, false, 0x57u, d, d, d, "vxorpd");
                    e.vex_mem(2u, 0x5Au, d, d, b, ins.imm32, "vcvtss2sd xmm,[m]");
                } else {
                    e.emit_mem(
                        0xF3u, false, false, 0x0Fu, 0x5Au, true, d, b, ins.imm32, "cvtss2sd xmm,[m]"
                    );
                }
                e.st_f(ins.dst, d);
                break;
            }
            case MachOp::StoreF64:
                e.store_f_mem(
                    e.ld_f(ins.rhs, 14),
                    e.ld_g(ins.lhs, 10),
                    ins.imm32,
                    use_vex ? "vmovsd [m],xmm" : "movsd [m],xmm"
                );
                break;
            case MachOp::StoreF64AsF32: {
                const uint8_t b = e.ld_g(ins.lhs, 10), v = e.ld_f(ins.rhs, 15);
                if (use_vex) {
                    e.vex_sd(0x5Au, 14u, v, v, "vcvtsd2ss");
                    e.vex_mem(2u, 0x11u, 14u, 0u, b, ins.imm32, "vmovss [m],xmm");
                } else {
                    e.sse_sd(0x5Au, 14u, v, "cvtsd2ss");
                    e.emit_mem(
                        0xF3u, false, false, 0x0Fu, 0x11u, true, 14u, b, ins.imm32, "movss [m],xmm"
                    );
                }
                break;
            }
            case MachOp::AddImmI64:
            case MachOp::AndImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
                e.mov_r(d, a);
                const bool is_and = ins.op == MachOp::AndImmI64;
                alu_imm(is_and ? 0xE0u : 0xC0u, d, ins.imm32, is_and ? "and imm" : "add imm");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::ShiftImmI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10),
                              sh = uint8_t(ins.imm32 & 63);
                e.mov_r(d, a);
                if (sh != 0) {
                    const uint8_t ext = ins.aux == uint8_t(ShiftKind::Shl) ?
                                            0xE0u :
                                            (ins.aux == uint8_t(ShiftKind::ShrU) ? 0xE8u : 0xF8u);
                    e.emit_b(
                        {X64Emitter::rex(true, 0, d), 0xC1, uint8_t(ext | (d & 7u)), sh},
                        "shift imm"
                    );
                }
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddI64:
            case MachOp::SubI64:
            case MachOp::AndI64:
            case MachOp::OrI64:
            case MachOp::XorI64:
            case MachOp::AddI64Ovf:
            case MachOp::SubI64Ovf:
            case MachOp::MulI64:
            case MachOp::MulI64Ovf: {
                const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
                uint8_t       b = e.ld_g(ins.rhs, 11);
                if (d != a) {
                    if (d == b) {
                        e.mov_r(11, b, "mov r11");
                        b = 11;
                    }
                    e.mov_r(d, a);
                }
                if (ins.op == MachOp::MulI64 || ins.op == MachOp::MulI64Ovf) {
                    e.sse_rr(0, true, 0xAF, d, b, "imul");
                } else {
                    const uint8_t op = (ins.op == MachOp::SubI64 || ins.op == MachOp::SubI64Ovf) ?
                                           0x29 :
                                       ins.op == MachOp::AndI64 ? 0x21 :
                                       ins.op == MachOp::OrI64  ? 0x09 :
                                       ins.op == MachOp::XorI64 ? 0x31 :
                                                                  0x01;
                    e.rex_rr(op, b, d, "alu64");
                }
                e.st_g(ins.dst, d);
                if (ins.op == MachOp::AddI64Ovf || ins.op == MachOp::SubI64Ovf
                    || ins.op == MachOp::MulI64Ovf)
                    e.jcc32(0x80, ins.target_label, "jo");
                break;
            }
            case MachOp::ShlI64:
            case MachOp::SarI64: {
                uint8_t       a = e.ld_g(ins.lhs, 10);
                const uint8_t b = e.ld_g(ins.rhs, 11), d = plan.dst_reg(ins.dst, 10);
                if (a == 1) {
                    e.mov_r(10, 1, "mov r10, rcx");
                    a = 10;
                }
                e.mov_r(1, b, "mov rcx");
                e.mov_r(d, a);
                const bool shl = ins.op == MachOp::ShlI64;
                e.emit_b(
                    {X64Emitter::rex(true, 0, d), 0xD3, uint8_t((shl ? 0xE0u : 0xF8u) | (d & 7u))},
                    shl ? "shl cl" : "sar cl"
                );
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::NegI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 10);
                e.mov_r(d, a);
                e.emit_b({X64Emitter::rex(true, 0, d), 0xF7, uint8_t(0xD8u | (d & 7u))}, "neg");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::SelectI64: {
                const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                e.rex_rr(0x85, rc, rc, "test cond");
                uint8_t       a = e.ld_g(ins.lhs, 10, true);
                const uint8_t b = e.ld_g(ins.rhs, 11, true), d = plan.dst_reg(ins.dst, 11);
                if (d != b) {
                    if (d == a) {
                        e.mov_r(10, a, "mov r10");
                        a = 10;
                    }
                    e.mov_r(d, b);
                }
                e.sse_rr(0, true, 0x45, d, a, "cmovnz");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::CvtI64ToF64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), d = plan.dst_reg(ins.dst, 14);
                if (use_vex) {
                    e.vex_rr(1u, false, 0x57u, d, d, d, "vxorpd");
                    e.vex_rr(3u, true, 0x2Au, d, d, a, "vcvtsi2sd");
                } else {
                    e.sse_rr(0xF2, true, 0x2A, d, a, "cvtsi2sd");
                }
                e.st_f(ins.dst, d);
                break;
            }
            case MachOp::BitcastF64ToI64: {
                const uint8_t a = e.ld_f(ins.lhs, 14), d = plan.dst_reg(ins.dst, 10);
                use_vex ? e.vex_rr(1u, true, 0x7Eu, a, 0u, d, "vmovq r64, xmm") :
                          e.sse_rr(0x66, true, 0x7E, a, d, "movq r64, xmm");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::AddF64:
            case MachOp::SubF64:
            case MachOp::MulF64:
            case MachOp::DivF64: {
                static constexpr uint8_t kOp[4] = {0x58, 0x5C, 0x59, 0x5E};
                const uint8_t            fa = e.ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
                uint8_t                  fb_r = e.ld_f(ins.rhs, 15);
                const uint8_t            op   = kOp[uint8_t(ins.op) - uint8_t(MachOp::AddF64)];
                if (use_vex) {
                    e.vex_sd(op, fd, fa, fb_r, "vfop_sd");
                } else {
                    if (fd != fa) {
                        if (fd == fb_r) {
                            e.sse_sd(0x10, 15, fb_r, "movsd xmm15");
                            fb_r = 15;
                        }
                        e.sse_sd(0x10, fd, fa, "movsd");
                    }
                    e.sse_sd(op, fd, fb_r, "fop_sd");
                }
                e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::SqrtF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
                use_vex ? e.vex_sd(0x51u, fd, fa, fa, "vsqrtsd") : e.sse_sd(0x51, fd, fa, "sqrtsd");
                e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::NegF64:
            case MachOp::AbsF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fd = plan.dst_reg(ins.dst, 14);
                use_vex ? e.vex_rr(1u, true, 0x7Eu, fa, 0u, 10u, "vmovq r10, xmm") :
                          e.sse_rr(0x66, true, 0x7E, fa, 10, "movq r10, xmm");
                const bool neg = ins.op == MachOp::NegF64;
                e.emit_b(
                    {0x49, 0x0F, 0xBA, uint8_t(neg ? 0xFAu : 0xF2u), 0x3F},
                    neg ? "btc r10,63" : "btr r10,63"
                );
                use_vex ? e.vex_rr(1u, true, 0x6Eu, fd, 0u, 10u, "vmovq xmm, r10") :
                          e.sse_rr(0x66, true, 0x6E, fd, 10, "movq xmm, r10");
                e.st_f(ins.dst, fd);
                break;
            }
            case MachOp::SelectF64: {
                e.mov_f(14, e.ld_f(ins.lhs, 14));
                e.mov_f(15, e.ld_f(ins.rhs, 15));
                const uint8_t rc = e.ld_g(ins.fn_vreg, 10);
                e.rex_rr(0x85, rc, rc, "test cond");
                const uint32_t di  = inspect_out ? uint32_t(inspect_out->disasm.size()) : 0u;
                const uint32_t off = e.emit_b({0x75, 0x00}, "jnz +skip");
                e.mov_f(14, 15);
                raw[size_t(cpb) + off + 1u] = uint8_t(e.code_pos() - (off + 2u));
                if (inspect_out && di < inspect_out->disasm.size()) {
                    try {
                        inspect_out->disasm[di].hex_bytes = hex_enc(raw.data() + cpb + off, 2);
                    } catch (...) { return void(out.error = "INSPECT_ALLOC_FAILED"); }
                }
                e.st_f(ins.dst, 14);
                break;
            }
            case MachOp::CmpI64: {
                const uint8_t a = e.ld_g(ins.lhs, 10), b = e.ld_g(ins.rhs, 11),
                              d = plan.dst_reg(ins.dst, 10);
                e.rex_rr(0x39, b, a, "cmp");
                e.emit_b({0x41, 0x0F, kSetcc[uint8_t(ins.cond)], 0xC2}, "setcc r10b");
                e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::CmpF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15),
                              d    = plan.dst_reg(ins.dst, 10);
                const bool    swap = ins.cond == CondCode::Lt || ins.cond == CondCode::Le;
                ucomisd(swap ? fb_r : fa, swap ? fa : fb_r, swap ? "ucomisd b, a" : "ucomisd a, b");
                if (swap || ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                    const bool strict = ins.cond == CondCode::Lt || ins.cond == CondCode::Gt;
                    e.emit_b({0x41, 0x0F, uint8_t(strict ? 0x97u : 0x93u), 0xC2}, "seta/ae r10b");
                } else if (ins.cond == CondCode::Eq) {
                    e.emit_b(
                        {0x41, 0x0F, 0x94, 0xC2, 0x41, 0x0F, 0x9B, 0xC3, 0x45, 0x20, 0xDA},
                        "sete&setnp"
                    );
                } else {
                    e.emit_b(
                        {0x41, 0x0F, 0x95, 0xC2, 0x41, 0x0F, 0x9A, 0xC3, 0x45, 0x08, 0xDA},
                        "setne|setp"
                    );
                }
                e.sse_rr(0, true, 0xB6, d, 10, "movzx r64, r10b");
                e.st_g(ins.dst, d);
                break;
            }
            case MachOp::Jump: e.jmp(ins.target_label); break;
            case MachOp::BranchZero:
            case MachOp::BranchNonZero: {
                const uint8_t r = e.ld_g(ins.lhs, 10);
                e.rex_rr(0x85, r, r, "test");
                const bool nz = ins.op == MachOp::BranchNonZero;
                e.jcc32(nz ? 0x85 : 0x84, ins.target_label, nz ? "jnz" : "jz");
                break;
            }
            case MachOp::BranchCmpI64:
                e.rex_rr(0x39, e.ld_g(ins.rhs, 11), e.ld_g(ins.lhs, 10), "cmp");
                e.jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc");
                break;
            case MachOp::BranchCmpImmI64:
                alu_imm(0xF8u, e.ld_g(ins.lhs, 10), ins.imm32, "cmp imm");
                e.jcc32(kJcc[uint8_t(ins.cond)], ins.target_label, "jcc");
                break;
            case MachOp::BranchCmpF64: {
                const uint8_t fa = e.ld_f(ins.lhs, 14), fb_r = e.ld_f(ins.rhs, 15);
                const bool    swap = ins.cond == CondCode::Lt || ins.cond == CondCode::Le;
                ucomisd(swap ? fb_r : fa, swap ? fa : fb_r, swap ? "ucomisd b, a" : "ucomisd a, b");
                if (swap || ins.cond == CondCode::Gt || ins.cond == CondCode::Ge) {
                    const bool strict = ins.cond == CondCode::Lt || ins.cond == CondCode::Gt;
                    e.jcc32(strict ? 0x87 : 0x83, ins.target_label, "ja/ae");
                } else if (ins.cond == CondCode::Eq) {
                    e.emit_b({0x7A, 0x06}, "jp +6");
                    e.jcc32(0x84, ins.target_label, "je");
                } else {
                    e.jcc32(0x8A, ins.target_label, "jp");
                    e.jcc32(0x85, ins.target_label, "jne");
                }
                break;
            }
            case MachOp::CallConstPtrI64:
            case MachOp::CallConstPtrF64:
            case MachOp::CallConstPtrBoxF64:
            case MachOp::CallIndirectI64:
            case MachOp::CallSelfI64: {
                const auto sv  = plan.call_saves[idx];
                const bool flt = mach_op_dst_bank(ins) == OpBank::Fpr64;
                xfer_saves(false, sv);
                if (ins.op == MachOp::CallIndirectI64)
                    e.mov_r(11u, e.ld_g(ins.lhs, 11), "mov r11, target");
                emit_abi_moves(AbiMoveDir::CallArgs, e, prog.call_args_of(ins), 10u, 14u, pmove);
                if (ins.op == MachOp::CallIndirectI64) {
                    e.emit_b({0x41, 0xFF, 0xD3}, "call r11");
                } else if (ins.op == MachOp::CallSelfI64) {
                    const int64_t rel64 = -int64_t(e.code_pos() + 5u);
                    if (rel64 < INT32_MIN || rel64 > INT32_MAX)
                        return void(out.error = "BRANCH_DISP_OVERFLOW_X86_64");
                    e.emit_i32({0xE8}, int32_t(rel64), "call self");
                } else {
                    e.emit_i32(
                        {0xFF, 0x15},
                        int32_t(ins.const_idx * 8u) - int32_t(raw.size() + 6u),
                        "call [rip]"
                    );
                }
                if (ins.dst != kInvalidVReg)
                    flt ? e.mov_f(14, 0) : e.rex_rr(0x89, 0, 10, "mov r10, rax");
                xfer_saves(true, sv);
                if (ins.dst != kInvalidVReg) flt ? e.st_f(ins.dst, 14) : e.st_g(ins.dst, 10);
                break;
            }
            case MachOp::MemBarrier:
                if (ins.aux == 0u || ins.aux >= 3u) e.emit_b({0x0F, 0xAE, 0xF0}, "mfence");
                break;
            case MachOp::DeoptSpill:
                e.emit_i32({0x41, 0xBA}, ins.imm32, "mov r10d, plan_idx");
                e.jmp(deopt_lbl, 0xE8, "call");
                break;
            case MachOp::RetI64:
                if (ins.lhs != kInvalidVReg) e.mov_r(0, e.ld_g(ins.lhs, 10), "mov rax");
                epilogue();
                break;
            case MachOp::RetF64:
                if (ins.lhs != kInvalidVReg) e.mov_f(0, e.ld_f(ins.lhs, 14));
                epilogue();
                break;
            default: break;
            }
        }
        if (blk.fallthrough_lbl != 0xFFFF) e.jmp(blk.fallthrough_lbl);
    }
    if (!prog.deopt_plans.empty()) {
        if (!hot_done) {
            out.hot_code_bytes = e.code_pos();
            hot_done           = true;
        }
        e.ssa = e.line  = 0;
        loff[deopt_lbl] = e.code_pos();
        e.emit_i32(
            {0x4C, 0x8D, 0x1D},
            int32_t(prog.deopt_meta_cp_start * 8u) - int32_t(raw.size() + 7u),
            "lea r11, [rip+meta]"
        );
        (void)trelocs.push_back(e.emit_b({0xE9, 0, 0, 0, 0}, "jmp slab_trampoline") + 1u);
    }
    if (arena.oom()) return void(out.error = "COMPILE_ARENA_OOM");
    if (!hot_done) out.hot_code_bytes = e.code_pos();

    uint8_t* const cb  = raw.data() + cpb;
    const size_t   csz = raw.size() - cpb;
    for (const auto& fx : fxs) {
        if (fx.lbl >= loff.size() || loff[fx.lbl] == 0xFFFFFFFFu)
            return void(out.error = "UNRESOLVED_LABEL_X86_64");
        const uint32_t len = fx.kind == 0 ? 5u : 6u;
        if (size_t(fx.off) + len > csz) return void(out.error = "COMPILE_ARENA_OOM");
        const int64_t rel64 = int64_t(loff[fx.lbl]) - int64_t(fx.off + len);
        if (rel64 < INT32_MIN || rel64 > INT32_MAX)
            return void(out.error = "BRANCH_DISP_OVERFLOW_X86_64");
        const auto rel = int32_t(rel64);
        std::memcpy(cb + fx.off + (len - 4u), &rel, 4);
        if (inspect_out && fx.di < inspect_out->disasm.size()) {
            try {
                inspect_out->disasm[fx.di].hex_bytes = hex_enc(cb + fx.off, len);
            } catch (...) { return void(out.error = "INSPECT_ALLOC_FAILED"); }
        }
    }
    out.raw_buffer   = raw.span();
    out.tramp_relocs = trelocs.span();
    out.pc_marks     = marks.span();
}

}   // namespace v16::substrate::detail
