// SPDX-License-Identifier: MIT
#include "reg_alloc.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace v16::substrate {

/// Select baseline 128-bit SIMD mode for target architecture.
SimdMode default_simd_mode(TargetArch arch) noexcept {
    return arch == TargetArch::ARM64 ? SimdMode::Neon128 : SimdMode::Sse2_128;
}

namespace detail {

/// Encode n machine bytes as lowercase hexadecimal text for inspection disassembly.
std::string hex_enc(const uint8_t* p, size_t n) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string           s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(HEX[p[i] >> 4]);
        s.push_back(HEX[p[i] & 0xF]);
    }
    return s;
}

namespace {

inline constexpr uint32_t INVALID_BB = 0xFFFFFFFFu;
inline constexpr uint32_t LOOP_WT[5] = {1u, 10u, 100u, 1000u, 10000u};
inline constexpr size_t   MAX_SZ     = std::numeric_limits<size_t>::max();

constexpr bool has_flag(MachOp op, uint32_t f) noexcept {
    return (K_MACH_OP_TABLE[uint8_t(op)].flags & f) != 0u;
}
constexpr bool is_call(MachOp op) noexcept { return has_flag(op, mach_op_flags::CALL); }
constexpr bool is_call_args(MachOp op) noexcept {
    return has_flag(op, mach_op_flags::CALL_WITH_ARGS);
}
constexpr bool is_branch(MachOp op) noexcept { return has_flag(op, mach_op_flags::BRANCH); }
constexpr bool is_uncond(MachOp op) noexcept { return has_flag(op, mach_op_flags::UNCOND_TERM); }
constexpr bool is_two_addr(MachOp op) noexcept { return has_flag(op, mach_op_flags::TWO_ADDR_X64); }
constexpr void bset(uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    if (v < nv) r[v >> 6] |= 1ULL << (v & 63);
}
constexpr void bclr(uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    if (v < nv) r[v >> 6] &= ~(1ULL << (v & 63));
}
constexpr bool btst(const uint64_t* r, uint16_t v, uint16_t nv) noexcept {
    return v < nv && ((r[v >> 6] >> (v & 63)) & 1ULL) != 0ULL;
}
constexpr uint16_t aux_vreg(const MachInst& ins) noexcept {
    return K_MACH_OP_TABLE[uint8_t(ins.op)].aux_bank != OpBank::None ? ins.fn_vreg : kInvalidVReg;
}
constexpr bool marks_cold(const MachInst& ins) noexcept {
    return ins.is_cold_call || (ins.op == MachOp::Label && ins.is_cold_label);
}
constexpr uint32_t reg_mask(const uint8_t* regs, uint8_t n) noexcept {
    uint32_t m = 0u;
    for (uint8_t k = 0u; k < n; ++k) m |= 1u << regs[k];
    return m;
}
constexpr bool bank_ok(VRegBank act, OpBank want) noexcept {
    return (want == OpBank::Gpr64 && act == VRegBank::Gpr64)
           || (want == OpBank::Fpr64 && act == VRegBank::Fpr64);
}
constexpr bool is_remat_op(const MachInst& ins) noexcept {
    return ins.op == MachOp::MovImm64 || ins.op == MachOp::LoadConstPool
           || ins.op == MachOp::LoadConstF64 || ins.op == MachOp::StackSlotAddr;
}
constexpr bool is_comm_op(MachOp op) noexcept {
    return op == MachOp::AddI64 || op == MachOp::MulI64 || op == MachOp::AndI64
           || op == MachOp::OrI64 || op == MachOp::XorI64 || op == MachOp::AddI64Ovf
           || op == MachOp::MulI64Ovf || op == MachOp::AddF64 || op == MachOp::MulF64;
}

template<typename Fn>
void each_use(const MachProgram& p, const MachInst& ins, Fn&& fn) noexcept {
    if (ins.lhs != kInvalidVReg) fn(ins.lhs);
    if (ins.rhs != kInvalidVReg) fn(ins.rhs);
    if (const uint16_t a = aux_vreg(ins); a != kInvalidVReg) fn(a);
    for (uint16_t av : p.call_args_of(ins)) fn(av);
    if (ins.op == MachOp::DeoptSpill)
        for (const auto& sp : p.deopt_specs_of(ins)) fn(sp.vreg);
}

template<typename Fn>
void each_live(const uint64_t* row, size_t words, uint16_t nv, uint16_t skip, Fn&& fn) noexcept {
    for (size_t w = 0; w < words; ++w) {
        uint64_t m = row[w];
        if (skip < nv && (skip >> 6) == w) m &= ~(1ULL << (skip & 63));
        for (; m; m &= m - 1ULL) fn(uint16_t(w * 64u + unsigned(std::countr_zero(m))));
    }
}

template<typename... Args>
const char* fmt_err(compile_arena& a, const char* fb, const char* fmt, Args... args) noexcept {
    char      buf[96];
    const int n = std::snprintf(buf, sizeof(buf), fmt, args...);
    if (n <= 0) return fb;
    const char* s = a.dup_cstr({buf, size_t(std::min<int>(n, int(sizeof(buf) - 1)))});
    return s ? s : fb;
}

bool heads_lbl(const MachProgram& p, uint32_t s, uint32_t e, uint16_t lbl) noexcept {
    const uint32_t lim = std::min(e, uint32_t(p.insts.size()));
    for (uint32_t k = s; k < lim && p.insts[k].op == MachOp::Label; ++k)
        if (p.insts[k].target_label == lbl) return true;
    return false;
}

void build_layout(const MachProgram& p, arena_vec<LayoutBlock>& out) noexcept {
    const uint32_t ninst = uint32_t(p.insts.size());
    if (!ninst) return;
    struct Raw {
        uint32_t s, e;
        uint16_t lbl;
        bool     cold, uncond;
    };
    arena_vec<Raw> raw(p.arena());
    auto           push = [&](uint32_t s, uint32_t e) noexcept {
        const uint16_t l
            = p.insts[s].op == MachOp::Label ? p.insts[s].target_label : uint16_t{0xFFFFu};
        bool c = false;
        for (uint32_t k = s; !raw.empty() && k < e && !c; ++k) c = marks_cold(p.insts[k]);
        return raw.push_back({s, e, l, c, is_uncond(p.insts[e - 1u].op)});
    };
    uint32_t cs = 0u;
    for (uint32_t i = 1u; i < ninst; ++i)
        if (p.insts[i].op == MachOp::Label && p.insts[i - 1u].op != MachOp::Label) {
            if (!push(cs, i)) return;
            cs = i;
        }
    if (!push(cs, ninst)) return;

    arena_vec<uint32_t> ord(p.arena());
    if (!ord.reserve(raw.size()) || !out.reserve(raw.size())) return;
    for (int pass = 0; pass < 2; ++pass)
        for (uint32_t b = 0; b < raw.size(); ++b)
            if (raw[b].cold == (pass == 1) && !ord.push_back(b)) return;

    for (size_t i = 0; i < ord.size(); ++i) {
        const size_t b = ord[i];
        uint32_t     e = raw[b].e;
        uint16_t     f = 0xFFFFu;
        if (raw[b].uncond && e > raw[b].s && p.insts[e - 1u].op == MachOp::Jump
            && i + 1u < ord.size()
            && heads_lbl(p, raw[ord[i + 1u]].s, raw[ord[i + 1u]].e, p.insts[e - 1u].target_label))
            --e;
        else if (
            !raw[b].uncond && b + 1u < raw.size() && !(i + 1u < ord.size() && ord[i + 1u] == b + 1u)
        )
            f = raw[b + 1u].lbl;
        if (!out.push_back({raw[b].s, e, f, raw[b].cold})) return;
    }
}

struct CfgBlock {
    uint32_t start = 0, end = 0, succ0 = INVALID_BB, succ1 = INVALID_BB;
    uint8_t  loop_depth = 0;
    bool     is_cold    = false;
};
struct PreCfg {
    std::span<const CfgBlock> bbs{};
    std::span<const uint32_t> calls{};
    uint32_t                  max_out_args = 0u;
};
struct OccNode {
    uint32_t s, e;
    int32_t  next;
};
struct VRegMeta {
    uint32_t ev_s = 0, ev_e = 0, weight = 0, hot_xc = 0, hot_pm = 0, pm_clob = 0, forb = 0;
    uint32_t defs = 0, sdef = K_NO_REMAT, remat = K_NO_REMAT;
    uint16_t csrc = kInvalidVReg, cpeer = kInvalidVReg;
    int8_t   pref = -1;
};

CallSaveMasks abi_saved(
    const MachProgram& p, const RuntimeArchSpec& sp, CompileOptions o, const MachInst& ins
) noexcept {
    if (!(o.allow_pmost_abi && ins.is_pmost_call))
        return {sp.callee_saved_gpr_mask, sp.callee_saved_fpr_mask};
    uint32_t am = 0u;
    uint8_t  gi = 0u;
    for (uint16_t av : p.call_args_of(ins))
        if (p.vreg_bank(av) != VRegBank::Fpr64 && gi < sp.num_arg_gprs)
            am |= 1u << sp.arg_gprs[gi++];
    return {sp.pmost_saved_gpr_mask & ~am, 0u};
}

bool build_cfg(
    const MachProgram&     p,
    const RuntimeArchSpec& sp,
    arena_vec<CfgBlock>&   bbs,
    arena_vec<uint32_t>&   l2b,
    arena_vec<uint32_t>*   calls,
    PreCfg&                out
) noexcept {
    const uint32_t ninst = uint32_t(p.insts.size());
    out                  = {};
    if (!l2b.resize(p.num_labels, INVALID_BB)) return false;
    uint32_t bs = 0u;
    for (uint32_t i = 0u; i < ninst; ++i) {
        const auto& ins = p.insts[i];
        if (i > bs && ins.op == MachOp::Label && p.insts[i - 1u].op != MachOp::Label) {
            if (!bbs.push_back({bs, i})) return false;
            bs = i;
        }
        if (calls && is_call(ins.op) && !calls->push_back(i)) return false;
        if (is_call_args(ins.op) && is_call(ins.op)) {
            uint32_t cg = 0u, cf = 0u;
            for (uint16_t av : p.call_args_of(ins))
                p.vreg_bank(av) == VRegBank::Fpr64 ? ++cf : ++cg;
            const uint32_t sa = (cg > sp.num_arg_gprs ? cg - sp.num_arg_gprs : 0u)
                                + (cf > sp.num_arg_fprs ? cf - sp.num_arg_fprs : 0u);
            out.max_out_args  = std::max(out.max_out_args, sa);
        }
        if (is_branch(ins.op) || is_uncond(ins.op)) {
            if (!bbs.push_back({bs, i + 1u})) return false;
            bs = i + 1u;
        }
    }
    if (bs < ninst && !bbs.push_back({bs, ninst})) return false;

    const uint32_t nb = uint32_t(bbs.size());
    for (uint32_t b = 0u; b < nb; ++b)
        for (uint32_t k = bbs[b].start; k < bbs[b].end; ++k) {
            const auto& ins = p.insts[k];
            if (ins.op == MachOp::Label && ins.target_label < p.num_labels)
                l2b[ins.target_label] = b;
            if (b > 0u && marks_cold(ins)) bbs[b].is_cold = true;
        }
    for (uint32_t b = 0u; b < nb; ++b) {
        auto&       bb   = bbs[b];
        const auto& last = p.insts[bb.end - 1u];
        if (!is_uncond(last.op) && b + 1u < nb) bb.succ0 = b + 1u;
        if (is_branch(last.op) && last.target_label < p.num_labels) {
            const uint32_t tb = l2b[last.target_label];
            if (tb != INVALID_BB)
                (bb.succ0 == INVALID_BB ? bb.succ0 : (bb.succ0 != tb ? bb.succ1 : bb.succ0)) = tb;
        }
        if (calls) {
            for (uint32_t s : {bb.succ0, bb.succ1})
                if (s <= b)
                    for (uint32_t k = s; k <= b; ++k)
                        if (bbs[k].loop_depth < 4u) ++bbs[k].loop_depth;
        }
    }
    out.bbs = bbs.span();
    if (calls) out.calls = calls->span();
    return true;
}

void alloc_bank(
    bool                      fp_pool,
    const uint8_t*            regs,
    uint8_t                   nregs,
    uint32_t                  cmask,
    uint32_t&                 used_c,
    std::span<const uint16_t> order,
    std::span<const VRegMeta> m,
    arena_vec<OccNode>&       occ,
    AllocPlan&                plan
) noexcept {
    const uint32_t pmask = reg_mask(regs, nregs);
    const VRegBank want  = fp_pool ? VRegBank::Fpr64 : VRegBank::Gpr64;
    int32_t        head[32];
    std::fill_n(head, 32, -1);
    occ.clear();

    auto can_use = [&](uint8_t r, uint32_t s, uint32_t e, uint32_t forb) noexcept {
        if (!((pmask >> r) & 1u) || ((forb >> r) & 1u)) return false;
        for (int32_t c = head[r]; c >= 0; c = occ[size_t(c)].next)
            if (!(occ[size_t(c)].e < s || e < occ[size_t(c)].s)) return false;
        return true;
    };
    auto commit = [&](uint16_t v, uint8_t ch) noexcept {
        plan.vregs[v].phys_reg = ch, plan.vregs[v].spilled = false;
        const auto nid = int32_t(occ.size());
        if (!occ.push_back({m[v].ev_s, m[v].ev_e, head[ch]})) return false;
        head[ch] = nid;
        if ((cmask >> ch) & 1u) used_c |= 1u << ch;
        return true;
    };
    auto pick = [&](uint32_t mask, uint32_t s, uint32_t e, uint32_t forb) noexcept -> int {
        if (!(mask & pmask)) return -1;
        for (uint8_t k = 0; k < nregs; ++k)
            if (((mask >> regs[k]) & 1u) && can_use(regs[k], s, e, forb)) return regs[k];
        return -1;
    };

    bool spilled_real = false;
    for (uint16_t v : order) {
        auto& vi = plan.vregs[v];
        if (vi.bank != want) continue;
        const auto&    mv = m[v];
        const uint32_t hc = mv.hot_xc, hp = fp_pool ? 0u : mv.hot_pm;
        const uint32_t clob = fp_pool ? ~0u : mv.pm_clob, safe = ~cmask & ~clob;
        const uint32_t forb = fp_pool ? 0u : mv.forb;
        int            ch = -1, hint = -1;
        for (uint16_t p : {mv.csrc, mv.cpeer})
            if (hint < 0 && p != kInvalidVReg && !plan.vregs[p].spilled
                && plan.vregs[p].phys_reg != 0xFF)
                hint = plan.vregs[p].phys_reg;
        if (hint < 0 && mv.pref >= 0) hint = mv.pref;
        if (hint >= 0) {
            const bool hc_reg = ((cmask >> hint) & 1u) != 0u;
            const bool ok
                = hc ? (hc_reg || !cmask) : (hp ? (!hc_reg && ((safe >> hint) & 1u)) : !hc_reg);
            if (ok && can_use(uint8_t(hint), mv.ev_s, mv.ev_e, forb)) ch = hint;
        }
        if (ch < 0 && hc) ch = pick(cmask, mv.ev_s, mv.ev_e, forb);
        if (ch < 0 && !hc && hp) {
            ch = pick(safe, mv.ev_s, mv.ev_e, forb);
            if (ch < 0) ch = pick(cmask & ~clob, mv.ev_s, mv.ev_e, forb);
        }
        if (ch < 0 && (!hc || mv.weight > hc * 2u)) ch = pick(~cmask, mv.ev_s, mv.ev_e, forb);
        if (ch < 0) ch = pick(cmask, mv.ev_s, mv.ev_e, forb);
        if (ch >= 0) {
            if (!commit(v, uint8_t(ch))) return;
        } else {
            vi.spilled = true;
            if (mv.remat != K_NO_REMAT)
                plan.remat_def[v] = mv.remat, vi.spill_offset = -1;
            else
                spilled_real = true;
        }
    }
    if (!spilled_real) return;
    for (uint16_t v : order) {
        auto& vi = plan.vregs[v];
        if (vi.bank != want || !vi.spilled || plan.is_remat(v)) continue;
        const auto&    mv   = m[v];
        const uint32_t forb = fp_pool ? 0u : mv.forb;
        int            ch   = pick(used_c, mv.ev_s, mv.ev_e, forb);
        if (ch < 0 && (!mv.hot_xc || mv.weight > mv.hot_xc * 2u))
            ch = pick(~cmask, mv.ev_s, mv.ev_e, forb);
        if (ch >= 0 && !commit(v, uint8_t(ch))) return;
    }
}

void alloc_with_cfg(
    const MachProgram&     p,
    const RuntimeArchSpec& sp,
    CompileOptions         o,
    const PreCfg&          pre,
    AllocPlan&             plan
) noexcept {
    compile_arena& a     = p.arena();
    const uint16_t nv    = p.num_vregs;
    const uint32_t ninst = uint32_t(p.insts.size());
    if (!plan.vregs.resize_uninit(nv) || !plan.remat_def.resize(nv, K_NO_REMAT)
        || !plan.call_saves.resize_zeroed(ninst))
        return;
    build_layout(p, plan.layout);
    if (a.oom()) return;
    for (uint16_t v = 0; v < nv; ++v) {
        const VRegBank b = p.vreg_bank(v);
        plan.vregs[v]    = {v, b, b == VRegBank::Fpr64, false, 0xFF, 0, ninst, 0};
    }
    if (!ninst) return;
    plan.max_out_stack_args = pre.max_out_args;
    if (!nv) return;

    const size_t   words = (size_t(nv) + 63u) / 64u, ncalls = pre.calls.size();
    const auto     bbs = pre.bbs;
    const uint32_t nb  = uint32_t(bbs.size());
    if (size_t(nb) > (MAX_SZ - 1u - ncalls) / 3u
        || (3u * size_t(nb) + 1u + ncalls) > MAX_SZ / words)
        return a.mark_oom();
    auto buf = a.alloc_array<uint64_t>((3u * size_t(nb) + 1u + ncalls) * words);
    if (buf.empty()) return;
    std::memset(buf.data(), 0, buf.size_bytes());
    const size_t    grid  = size_t(nb) * words;
    uint64_t* const buse  = buf.data();
    uint64_t* const bkill = buse + grid;
    uint64_t* const bin   = bkill + grid;
    uint64_t* const cur   = bin + grid;
    uint64_t* const clive = cur + words;

    for (uint32_t b = 0; b < nb; ++b) {
        uint64_t *ur = &buse[size_t(b) * words], *kr = &bkill[size_t(b) * words];
        for (uint32_t i = bbs[b].end; i-- > bbs[b].start;) {
            const auto& ins = p.insts[i];
            if (ins.dst != kInvalidVReg) bclr(ur, ins.dst, nv), bset(kr, ins.dst, nv);
            each_use(p, ins, [&](uint16_t u) { bset(ur, u, nv); });
        }
        std::memcpy(&bin[size_t(b) * words], ur, words * 8u);
    }
    auto fill_out = [&](uint32_t b) noexcept {
        std::memset(cur, 0, words * 8u);
        for (uint32_t s : {bbs[b].succ0, bbs[b].succ1})
            if (s != INVALID_BB)
                for (size_t w = 0; w < words; ++w) cur[w] |= bin[size_t(s) * words + w];
    };
    for (bool chg = nb > 1u; chg;) {
        chg = false;
        for (uint32_t b = nb; b-- > 0;) {
            uint64_t*       ir = &bin[size_t(b) * words];
            const uint64_t *ur = &buse[size_t(b) * words], *kr = &bkill[size_t(b) * words];
            fill_out(b);
            for (size_t w = 0; w < words; ++w) {
                const uint64_t ni = ur[w] | (cur[w] & ~kr[w]);
                if (ni != ir[w]) ir[w] = ni, chg = true;
            }
        }
    }

    arena_vec<VRegMeta> m(a);
    arena_vec<uint16_t> order(a);
    if (!m.resize(nv, VRegMeta{ninst * 2u + 2u}) || !order.reserve(nv)) return;
    auto touch = [&](uint16_t v, uint32_t i, uint32_t ev) noexcept {
        if (v < nv) {
            plan.vregs[v].live_start = std::min(plan.vregs[v].live_start, i);
            plan.vregs[v].live_end   = std::max(plan.vregs[v].live_end, i);
            m[v].ev_s                = std::min(m[v].ev_s, ev);
            m[v].ev_e                = std::max(m[v].ev_e, ev);
        }
    };
    auto add_w = [&](uint16_t v, uint32_t w) noexcept {
        if (v < nv && w)
            m[v].weight = std::min<uint64_t>(uint64_t(m[v].weight) + w, UINT32_MAX / 2u);
    };
    for (uint8_t k = 0; k < p.num_params && k < nv; ++k) {
        ++m[k].defs, add_w(k, 1u);
        if (btst(bin, k, nv)) touch(k, 0u, 0u);
    }

    uint32_t cbase = 0u;
    for (uint32_t b = 0; b < nb; ++b) {
        const auto& bb = bbs[b];
        uint32_t    ce = cbase;
        while (ce < ncalls && pre.calls[ce] < bb.end) ++ce;
        uint32_t       cc = ce;
        const uint32_t wb = bb.is_cold ? 0u : LOOP_WT[bb.loop_depth];
        cbase             = ce;
        fill_out(b);
        each_live(&bin[size_t(b) * words], words, nv, kInvalidVReg, [&](uint16_t v) {
            touch(v, bb.start, bb.start * 2u);
        });
        each_live(cur, words, nv, kInvalidVReg, [&](uint16_t v) {
            touch(v, bb.end - 1u, (bb.end - 1u) * 2u + 1u);
        });

        for (uint32_t i = bb.end; i-- > bb.start;) {
            const auto& ins = p.insts[i];
            if (is_call(ins.op)) {
                uint64_t* cr = &clive[size_t(--cc) * words];
                std::memcpy(cr, cur, words * 8u);
                bclr(cr, ins.dst, nv);
                if (!ins.is_cold_call && !bb.is_cold) {
                    if (!(o.allow_pmost_abi && ins.is_pmost_call)) {
                        each_live(cr, words, nv, kInvalidVReg, [&](uint16_t v) { ++m[v].hot_xc; });
                    } else {
                        const uint32_t clob = ~abi_saved(p, sp, o, ins).gpr;
                        each_live(cr, words, nv, kInvalidVReg, [&](uint16_t v) {
                            if (p.vreg_bank(v) == VRegBank::Gpr64)
                                ++m[v].hot_pm, m[v].pm_clob |= clob;
                        });
                    }
                }
            }
            if (sp.arch == TargetArch::X86_64
                && (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64)) {
                if (ins.rhs < nv && m[ins.rhs].pref < 0) m[ins.rhs].pref = 1;
                if (ins.dst < nv) m[ins.dst].forb |= 2u;
                if (ins.lhs < nv && ins.lhs != ins.rhs) m[ins.lhs].forb |= 2u;
                each_live(cur, words, nv, ins.dst, [&](uint16_t v) { m[v].forb |= 2u; });
            }
            if (ins.dst < nv && m[ins.dst].csrc == kInvalidVReg) {
                const bool x2   = sp.arch == TargetArch::X86_64 && is_two_addr(ins.op);
                const bool cp   = ins.op == MachOp::MovReg || ins.op == MachOp::MovF64;
                const bool comm = sp.arch == TargetArch::ARM64 || is_comm_op(ins.op);
                auto       dead = [&](uint16_t c) noexcept {
                    return c < nv && c != ins.dst && p.vreg_bank(c) == p.vreg_bank(ins.dst)
                           && !btst(cur, c, nv);
                };
                const uint16_t cs = ((x2 || cp || comm) && dead(ins.lhs)) ? ins.lhs :
                                    (comm && dead(ins.rhs))               ? ins.rhs :
                                                                            kInvalidVReg;
                if (cs != kInvalidVReg) {
                    m[ins.dst].csrc = cs;
                    if (m[cs].cpeer == kInvalidVReg) m[cs].cpeer = ins.dst;
                }
            }
            if (ins.dst < nv) {
                touch(ins.dst, i, i * 2u + 1u);
                add_w(ins.dst, wb);
                ++m[ins.dst].defs, m[ins.dst].sdef = i;
                bclr(cur, ins.dst, nv);
            }
            each_use(p, ins, [&](uint16_t u) {
                touch(u, i, i * 2u), add_w(u, wb), bset(cur, u, nv);
            });
            if (ins.op == MachOp::RetI64 && ins.lhs < nv && m[ins.lhs].pref < 0)
                m[ins.lhs].pref = int8_t(sp.ret0_gpr);
            if (ins.op == MachOp::RetF64 && ins.lhs < nv && m[ins.lhs].pref < 0)
                m[ins.lhs].pref = int8_t(sp.ret0_fpr);
        }
    }

    for (uint8_t k = 0; k < p.num_params && k < nv; ++k)
        if (plan.vregs[k].live_start <= plan.vregs[k].live_end) touch(k, 0u, 0u);
    for (uint16_t v = 0; v < nv; ++v) {
        const uint16_t s = m[v].csrc;
        if (s != kInvalidVReg && m[s].ev_e >= m[v].ev_s) {
            if (m[s].cpeer == v) m[s].cpeer = kInvalidVReg;
            m[v].csrc = kInvalidVReg;
        }
    }
    for (uint8_t k = 0, gi = 0, fi = 0; k < p.num_params && k < nv; ++k) {
        if (p.vreg_bank(k) == VRegBank::Fpr64) {
            if (fi < sp.num_arg_fprs) m[k].pref = int8_t(sp.arg_fprs[fi]);
            ++fi;
        } else {
            if (gi < sp.num_arg_gprs) m[k].pref = int8_t(sp.arg_gprs[gi]);
            ++gi;
        }
    }
    for (uint16_t v = p.num_params; v < nv; ++v)
        if (m[v].defs == 1u && m[v].sdef < ninst && is_remat_op(p.insts[m[v].sdef]))
            m[v].remat = m[v].sdef;
    if (sp.uses_pinned_const_reg && !p.const_pool.empty())
        plan.used_callee_gpr |= 1u << sp.const_pool_gpr;
    for (uint16_t v = 0; v < nv; ++v)
        if (plan.vregs[v].live_start <= plan.vregs[v].live_end && !order.push_back(v)) return;

    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const uint32_t pa = m[a].remat != K_NO_REMAT ? m[a].weight / 4u : m[a].weight;
        const uint32_t pb = m[b].remat != K_NO_REMAT ? m[b].weight / 4u : m[b].weight;
        if (pa != pb) return pa > pb;
        const bool xa = (m[a].hot_xc + m[a].hot_pm) > 0u, xb = (m[b].hot_xc + m[b].hot_pm) > 0u;
        if (xa != xb) return xa > xb;
        return m[a].ev_s != m[b].ev_s ? m[a].ev_s < m[b].ev_s : a < b;
    });

    arena_vec<OccNode> occ(a);
    if (!occ.reserve(nv)) return;
    alloc_bank(
        false,
        sp.alloc_gprs.data(),
        sp.num_alloc_gprs,
        sp.callee_saved_gpr_mask,
        plan.used_callee_gpr,
        order.span(),
        m.span(),
        occ,
        plan
    );
    if (a.oom()) return;
    alloc_bank(
        true,
        sp.alloc_fprs.data(),
        sp.num_alloc_fprs,
        sp.callee_saved_fpr_mask,
        plan.used_callee_fpr,
        order.span(),
        m.span(),
        occ,
        plan
    );
    if (a.oom()) return;

    for (uint16_t v = 0; v < nv; ++v)
        if (plan.vregs[v].spilled && !plan.is_remat(v))
            plan.vregs[v].spill_offset = int32_t((plan.num_spill_slots++) * 8u);
    for (uint32_t ci = 0; ci < ncalls; ++ci) {
        const uint32_t      cp = pre.calls[ci];
        const CallSaveMasks sv = abi_saved(p, sp, o, p.insts[cp]);
        const uint64_t*     cr = &clive[size_t(ci) * words];
        uint32_t            gm = 0, fm = 0;
        for (const auto& vi : plan.vregs) {
            if (vi.spilled || vi.phys_reg == 0xFF || !btst(cr, vi.vreg, nv)) continue;
            if (vi.bank == VRegBank::Gpr64 && !((sv.gpr >> vi.phys_reg) & 1u))
                gm |= 1u << vi.phys_reg;
            if (vi.bank == VRegBank::Fpr64 && !((sv.fpr64 >> vi.phys_reg) & 1u))
                fm |= 1u << vi.phys_reg;
        }
        plan.call_saves[cp] = {gm, fm};
        plan.max_call_save_slots
            = std::max(plan.max_call_save_slots, uint32_t(std::popcount(gm) + std::popcount(fm)));
    }
}

bool validate_layout(const MachProgram& p, const AllocPlan& plan, const char*& err) noexcept {
    const uint32_t ninst  = uint32_t(p.insts.size());
    const size_t   cwords = (size_t(ninst) + 63u) / 64u;
    auto           cov    = p.arena().alloc_array<uint64_t>(cwords);
    if (cov.empty()) return err = "COMPILE_ARENA_OOM", false;
    std::memset(cov.data(), 0, cov.size_bytes());
    if (plan.layout[0].start != 0u || plan.layout[0].is_cold)
        return err = "REGALLOC_LAYOUT_INVALID", false;

    bool cold = false;
    for (size_t i = 0u; i < plan.layout.size(); ++i) {
        const auto& blk = plan.layout[i];
        if ((cold && !blk.is_cold) || blk.start > blk.end || blk.end > ninst
            || (blk.fallthrough_lbl != 0xFFFFu && blk.fallthrough_lbl >= p.num_labels))
            return err = "REGALLOC_LAYOUT_INVALID", false;
        cold      = blk.is_cold;
        bool body = false;
        for (uint32_t k = blk.start; k < blk.end; ++k) {
            const uint64_t bit = 1ULL << (k & 63u);
            if ((cov[k >> 6u] & bit) || (p.insts[k].op == MachOp::Label && body))
                return err = "REGALLOC_LAYOUT_INVALID", false;
            cov[k >> 6u] |= bit;
            body = body || p.insts[k].op != MachOp::Label;
        }
        if (blk.end < ninst && p.insts[blk.end].op == MachOp::Jump && i + 1u < plan.layout.size()
            && heads_lbl(
                p, plan.layout[i + 1u].start, plan.layout[i + 1u].end, p.insts[blk.end].target_label
            )) {
            if (blk.fallthrough_lbl != 0xFFFFu) return err = "REGALLOC_LAYOUT_INVALID", false;
            cov[blk.end >> 6u] |= 1ULL << (blk.end & 63u);
        } else if (blk.end > blk.start && is_uncond(p.insts[blk.end - 1u].op)) {
            if (blk.fallthrough_lbl != 0xFFFFu) return err = "REGALLOC_LAYOUT_INVALID", false;
        } else if (blk.fallthrough_lbl == 0xFFFFu) {
            if (i + 1u >= plan.layout.size() || plan.layout[i + 1u].start != blk.end)
                return err = "REGALLOC_LAYOUT_INVALID", false;
        } else if (blk.end >= ninst || !heads_lbl(p, blk.end, ninst, blk.fallthrough_lbl)) {
            return err = "REGALLOC_LAYOUT_INVALID", false;
        }
    }
    for (size_t w = 0u; w + 1u < cwords; ++w)
        if (cov[w] != ~uint64_t{0}) return err = "REGALLOC_LAYOUT_INVALID", false;
    const uint32_t rem = ninst & 63u;
    if (cov[cwords - 1u] != (rem == 0u ? ~uint64_t{0} : ((1ULL << rem) - 1ULL)))
        return err = "REGALLOC_LAYOUT_INVALID", false;
    return true;
}

bool validate_with_cfg(
    const MachProgram&     p,
    const RuntimeArchSpec& sp,
    CompileOptions         o,
    const AllocPlan&       plan,
    const PreCfg*          pre,
    const char*&           err
) noexcept {
    compile_arena& a    = p.arena();
    auto           fail = [&](const char* msg) noexcept { return err = msg, false; };
    if (p.oom() || a.oom()) return fail("COMPILE_ARENA_OOM");
    const uint16_t nv    = p.num_vregs;
    const uint32_t ninst = uint32_t(p.insts.size());
    if (plan.vregs.size() != nv || plan.remat_def.size() != nv || plan.call_saves.size() != ninst
        || (ninst > 0u && plan.layout.empty()))
        return fail("REGALLOC_PLAN_SIZE_MISMATCH");

    const uint32_t gm = reg_mask(sp.alloc_gprs.data(), sp.num_alloc_gprs);
    const uint32_t fm = reg_mask(sp.alloc_fprs.data(), sp.num_alloc_fprs);
    uint32_t       cg
        = (sp.uses_pinned_const_reg && !p.const_pool.empty()) ? (1u << sp.const_pool_gpr) : 0u;
    uint32_t cf = 0u;
    for (uint16_t v = 0u; v < nv; ++v) {
        const auto& vi = plan.vregs[v];
        if (vi.vreg != v || vi.bank != p.vreg_bank(v)) return fail("REGALLOC_VREG_META_MISMATCH");
        if (vi.live_start > vi.live_end) {
            if (vi.spilled || plan.is_remat(v) || vi.phys_reg != 0xFFu)
                return fail("REGALLOC_DEAD_VREG_ASSIGNED");
            continue;
        }
        if (plan.is_remat(v)) {
            const uint32_t di = plan.remat_def[v];
            if (v < p.num_params || !vi.spilled || di >= ninst || !is_remat_op(p.insts[di])
                || p.insts[di].dst != v)
                return fail("REGALLOC_REMAT_INVALID");
            continue;
        }
        if (vi.spilled) {
            if (vi.spill_offset < 0 || (vi.spill_offset & 7)
                || uint32_t(vi.spill_offset >> 3) >= plan.num_spill_slots)
                return fail("REGALLOC_SPILL_OFFSET_OOB");
            continue;
        }
        if (vi.phys_reg == 0xFFu) continue;
        if (vi.phys_reg >= 32u) return fail("REGALLOC_PHYS_REG_OOB");
        if (vi.bank == VRegBank::Gpr64) {
            if (!((gm >> vi.phys_reg) & 1u)) return fail("REGALLOC_ILLEGAL_GPR");
            cg |= sp.callee_saved_gpr_mask & (1u << vi.phys_reg);
        } else {
            if (!((fm >> vi.phys_reg) & 1u)) return fail("REGALLOC_ILLEGAL_FPR");
            cf |= sp.callee_saved_fpr_mask & (1u << vi.phys_reg);
        }
    }
    if ((plan.used_callee_gpr & cg) != cg || (plan.used_callee_fpr & cf) != cf)
        return fail("REGALLOC_CALLEE_SAVE_MISSING");
    if (!ninst) return true;
    if (!validate_layout(p, plan, err)) return false;

    arena_vec<CfgBlock> lbbs(a);
    arena_vec<uint32_t> ll2b(a);
    PreCfg              lcfg{};
    if (!pre || pre->bbs.empty()) {
        if (!build_cfg(p, sp, lbbs, ll2b, nullptr, lcfg)) return fail("COMPILE_ARENA_OOM");
        pre = &lcfg;
    }
    if (plan.max_out_stack_args < pre->max_out_args) return fail("REGALLOC_OUT_ARGS_UNDERFLOW");

    for (uint32_t i = 0u; i < ninst; ++i) {
        const auto& ins = p.insts[i];
        const auto  sv  = plan.call_saves[i];
        if (!is_call(ins.op)) {
            if (sv.gpr || sv.fpr64) return fail("REGALLOC_CALL_SAVE_INVALID");
            continue;
        }
        if ((sv.gpr & ~gm) || (sv.fpr64 & ~fm)
            || uint32_t(std::popcount(sv.gpr) + std::popcount(sv.fpr64)) > plan.max_call_save_slots)
            return fail("REGALLOC_CALL_SAVE_INVALID");
        if (ins.dst < nv && !plan.vregs[ins.dst].spilled) {
            const auto&    dvi = plan.vregs[ins.dst];
            const uint32_t db  = dvi.phys_reg < 32u ? (1u << dvi.phys_reg) : 0u;
            if ((dvi.bank == VRegBank::Gpr64 ? sv.gpr : sv.fpr64) & db)
                return fail("REGALLOC_CALL_SAVE_INVALID");
        }
    }

    const auto     bbs = pre->bbs;
    const uint32_t nb = uint32_t(bbs.size()), nsp = plan.num_spill_slots;
    if (!nb) return fail("REGALLOC_LAYOUT_INVALID");
    if (!nv) return true;
    const size_t rw = (size_t(nv) + 63u) / 64u;
    if (size_t(nb) > (MAX_SZ - size_t(nsp)) / (64u + size_t(nsp))
        || size_t(nb) > (MAX_SZ - rw) / (rw + 1u) || size_t(nb) > MAX_SZ / 2u)
        return a.mark_oom(), fail("COMPILE_ARENA_OOM");

    const size_t sp_len = (size_t(nb) + 1u) * size_t(nsp);
    auto         b64    = a.alloc_array<uint64_t>(size_t(nb) * (1u + rw) + rw);
    auto         b16    = a.alloc_array<uint16_t>((size_t(nb) + 1u) * 64u + sp_len);
    auto         b8     = a.alloc_array<uint8_t>(size_t(nb) * 2u);
    if (b64.empty() || b16.empty() || b8.empty()) return fail("COMPILE_ARENA_OOM");
    std::memset(b64.data(), 0, b64.size_bytes());
    std::memset(b8.data(), 0, b8.size_bytes());
    uint64_t *in_occ = b64.data(), *in_rem = in_occ + nb, *cur_rem = in_rem + size_t(nb) * rw;
    uint16_t *in_regs = b16.data(), *cur_regs = in_regs + size_t(nb) * 64u;
    uint16_t *in_sp  = nsp ? cur_regs + 64u : nullptr,
             *cur_sp = nsp ? in_sp + size_t(nb) * nsp : nullptr;
    if (nsp) std::fill_n(in_sp, sp_len, kInvalidVReg);
    uint8_t *vis = b8.data(), *dirty = vis + nb;

    auto ridx = [](const VRegAllocationInfo& vi) noexcept -> uint32_t {
        return vi.phys_reg < 32u ? (uint32_t(vi.bank == VRegBank::Fpr64 ? 32u : 0u) + vi.phys_reg) :
                                   64u;
    };
    vis[0] = dirty[0] = 1u;
    for (uint16_t k = 0u; k < p.num_params && k < nv; ++k) {
        const auto& vi = plan.vregs[k];
        if (vi.live_start > vi.live_end) continue;
        if (vi.spilled) {
            const auto sl = uint32_t(vi.spill_offset >> 3);
            if (sl >= nsp) return fail("REGALLOC_UNASSIGNED_PARAM");
            if (in_sp[sl] != kInvalidVReg) return fail("REGALLOC_PARAM_COLLISION");
            in_sp[sl] = k;
        } else {
            const uint32_t r = ridx(vi);
            if (r >= 64u) return fail("REGALLOC_UNASSIGNED_PARAM");
            if ((in_occ[0] >> r) & 1ULL) return fail("REGALLOC_PARAM_COLLISION");
            in_occ[0] |= 1ULL << r, in_regs[r] = k;
        }
    }

    uint64_t cur_occ = 0ULL;
    auto     step    = [&](uint32_t b, bool chk) noexcept -> bool {
        cur_occ            = in_occ[b];
        const uint16_t* br = &in_regs[size_t(b) * 64u];
        for (uint64_t m = cur_occ; m; m &= m - 1ULL) {
            const auto r = unsigned(std::countr_zero(m));
            cur_regs[r]  = br[r];
        }
        if (nsp) std::memcpy(cur_sp, &in_sp[size_t(b) * nsp], nsp * 2u);
        std::memcpy(cur_rem, &in_rem[size_t(b) * rw], rw * 8u);

        for (uint32_t i = bbs[b].start; i < bbs[b].end; ++i) {
            const auto& ins = p.insts[i];
            if (ins.op == MachOp::Label) continue;
            if (chk) {
                bool ok = true;
                each_use(p, ins, [&](uint16_t u) {
                    if (!ok) return;
                    if (u >= nv) {
                        ok = fail("REGALLOC_VREG_OOB");
                        return;
                    }
                    if (plan.is_remat(u)) {
                        if (!btst(cur_rem, u, nv))
                            err = fmt_err(
                                a,
                                "REGALLOC_REMAT_NOT_DOM",
                                "REGALLOC_REMAT_NOT_DOM_V%u_AT_%u",
                                u,
                                i
                            ),
                            ok = false;
                        return;
                    }
                    const auto&    uvi = plan.vregs[u];
                    const uint32_t r   = ridx(uvi);
                    const bool live = uvi.spilled ?
                                          (uint32_t(uvi.spill_offset >> 3) < nsp
                                           && cur_sp[uvi.spill_offset >> 3] == u) :
                                          (r < 64u && ((cur_occ >> r) & 1ULL) && cur_regs[r] == u);
                    if (!live)
                        err = fmt_err(
                            a, "REGALLOC_USE_CLOBBERED", "REGALLOC_USE_CLOBBERED_V%u_AT_%u", u, i
                        ),
                        ok = false;
                });
                if (!ok) return false;
            }
            if (sp.arch == TargetArch::X86_64
                && (ins.op == MachOp::ShlI64 || ins.op == MachOp::SarI64)) {
                if (ins.dst < nv && !plan.vregs[ins.dst].spilled
                    && plan.vregs[ins.dst].phys_reg == 1u)
                    return fail("REGALLOC_ILLEGAL_GPR");
                if (!(cur_occ & 2ULL) || cur_regs[1] != ins.rhs) cur_occ &= ~2ULL;
            }
            if (is_call(ins.op)) {
                const auto as = abi_saved(p, sp, o, ins), cs = plan.call_saves[i];
                cur_occ &= (uint64_t(as.fpr64 | (cs.fpr64 & fm)) << 32u)
                           | uint64_t(as.gpr | (cs.gpr & gm));
            }
            if (ins.dst != kInvalidVReg) {
                if (ins.dst >= nv) return fail("REGALLOC_VREG_OOB");
                if (plan.is_remat(ins.dst)) {
                    if (chk && plan.remat_def[ins.dst] != i)
                        return fail("REGALLOC_REMAT_MULTI_DEF");
                    bset(cur_rem, ins.dst, nv);
                } else if (plan.vregs[ins.dst].spilled) {
                    const auto sl = uint32_t(plan.vregs[ins.dst].spill_offset >> 3);
                    if (sl >= nsp)
                        return err = fmt_err(
                                   a,
                                   "REGALLOC_UNASSIGNED_DST",
                                   "REGALLOC_UNASSIGNED_DST_V%u_AT_%u",
                                   ins.dst,
                                   i
                               ),
                               false;
                    cur_sp[sl] = ins.dst;
                } else {
                    const uint32_t r = ridx(plan.vregs[ins.dst]);
                    if (r >= 64u)
                        return err = fmt_err(
                                   a,
                                   "REGALLOC_UNASSIGNED_DST",
                                   "REGALLOC_UNASSIGNED_DST_V%u_AT_%u",
                                   ins.dst,
                                   i
                               ),
                               false;
                    cur_occ |= 1ULL << r, cur_regs[r] = ins.dst;
                }
            }
        }
        return true;
    };

    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (!dirty[b]) continue;
            dirty[b] = 0u;
            if (!step(b, false)) return false;
            for (uint32_t s : {bbs[b].succ0, bbs[b].succ1}) {
                if (s >= nb) continue;
                uint16_t* sr = &in_regs[size_t(s) * 64u];
                uint64_t* dr = &in_rem[size_t(s) * rw];
                bool      sc = !vis[s];
                if (!vis[s]) {
                    vis[s] = 1u, in_occ[s] = cur_occ;
                    for (uint64_t m = cur_occ; m; m &= m - 1ULL) {
                        const auto r = unsigned(std::countr_zero(m));
                        sr[r]        = cur_regs[r];
                    }
                    if (nsp) std::memcpy(&in_sp[size_t(s) * nsp], cur_sp, nsp * 2u);
                    std::memcpy(dr, cur_rem, rw * 8u);
                } else {
                    uint64_t keep = 0ULL;
                    for (uint64_t m = in_occ[s] & cur_occ; m; m &= m - 1ULL) {
                        const auto r = unsigned(std::countr_zero(m));
                        if (sr[r] == cur_regs[r]) keep |= 1ULL << r;
                    }
                    if (keep != in_occ[s]) in_occ[s] = keep, sc = true;
                    for (uint32_t l = 0u; l < nsp; ++l) {
                        uint16_t& sv = in_sp[size_t(s) * nsp + l];
                        if (sv != kInvalidVReg && sv != cur_sp[l]) sv = kInvalidVReg, sc = true;
                    }
                    for (size_t w = 0u; w < rw; ++w) {
                        const uint64_t nm = dr[w] & cur_rem[w];
                        if (nm != dr[w]) dr[w] = nm, sc = true;
                    }
                }
                if (sc) dirty[s] = 1u, chg = true;
            }
        }
    }
    for (uint32_t b = 0u; b < nb; ++b)
        if (vis[b] && !step(b, true)) return false;
    return true;
}

}   // namespace

/// Verify structural, operand-bank, label, stack-slot, and deopt-plan invariants on prog.
bool verify_mach_program(
    const MachProgram& p, TargetArch arch, CompileOptions o, const char*& err
) noexcept {
    compile_arena& a    = p.arena();
    auto           fail = [&](const char* msg) noexcept { return err = msg, false; };
    if (p.oom()) return fail("COMPILE_ARENA_OOM");
    if ((o.simd_mode == SimdMode::Neon128 && arch != TargetArch::ARM64)
        || ((o.simd_mode == SimdMode::Sse2_128 || o.simd_mode == SimdMode::Avx2_256)
            && arch != TargetArch::X86_64))
        return fail("VERIFY_SIMD_MODE_ARCH_MISMATCH");
    if (p.vreg_banks.size() != p.num_vregs) return fail("VERIFY_VREG_TABLE_MISMATCH");
    if (p.insts.empty()) return fail("VERIFY_EMPTY_PROGRAM");
    if (p.num_params > p.num_vregs || p.num_params > kMaxCallArgs) return fail("VERIFY_PARAMS_OOB");
    arena_vec<uint8_t> ldef(a);
    if (!ldef.resize_zeroed(p.num_labels)) return fail("COMPILE_ARENA_OOM");

    auto chk_v = [&](uint16_t v, OpBank want, uint32_t i) noexcept {
        if (v == kInvalidVReg) return true;
        if (v >= p.num_vregs)
            return err = fmt_err(a, "VERIFY_VREG_OOB", "VERIFY_VREG_OOB_AT_%u", i), false;
        if (!bank_ok(p.vreg_bank(v), want))
            return err = fmt_err(a, "VERIFY_BANK_MISMATCH", "VERIFY_BANK_MISMATCH_V%u_AT_%u", v, i),
                   false;
        return true;
    };

    for (uint32_t i = 0; i < p.insts.size(); ++i) {
        const auto& ins = p.insts[i];
        if (size_t(ins.op) >= K_MACH_OP_COUNT)
            return err = fmt_err(a, "VERIFY_OP_OOB", "VERIFY_OP_OOB_AT_%u", i), false;
        const auto& d = K_MACH_OP_TABLE[uint8_t(ins.op)];
        if (ins.op == MachOp::Label) {
            if (ins.target_label >= p.num_labels) return fail("VERIFY_LABEL_DEF_OOB");
            ldef[ins.target_label] = 1u;
            continue;
        }
        if (is_branch(ins.op) && ins.target_label >= p.num_labels)
            return err
                   = fmt_err(a, "VERIFY_BRANCH_TARGET_OOB", "VERIFY_BRANCH_TARGET_OOB_AT_%u", i),
                   false;
        if ((d.flags & mach_op_flags::CONST_POOL) && ins.const_idx >= p.const_pool.size())
            return err = fmt_err(a, "VERIFY_CONST_IDX_OOB", "VERIFY_CONST_IDX_OOB_AT_%u", i), false;
        if (ins.op == MachOp::StackSlotAddr) {
            const uint32_t cap = p.scratch_bytes();
            const int32_t  ro  = p.resolve_slot_offset(ins.imm32);
            if (ro < 0 || uint32_t(ro) + 8u > cap)
                return err = fmt_err(
                           a,
                           "VERIFY_STACK_SLOT_OOB",
                           "VERIFY_STACK_SLOT_OOB_%d_CAP_%u",
                           ins.imm32,
                           cap
                       ),
                       false;
        }
        if (ins.op == MachOp::ShiftImmI64
            && (ins.aux > uint8_t(ShiftKind::Sar) || ins.imm32 < 0 || ins.imm32 > 63))
            return err = fmt_err(a, "VERIFY_SHIFT_IMM_OOB", "VERIFY_SHIFT_IMM_OOB_AT_%u", i), false;
        if ((ins.op == MachOp::CmpF64 || ins.op == MachOp::BranchCmpF64)
            && uint8_t(ins.cond) > uint8_t(CondCode::Ge))
            return err
                   = fmt_err(a, "VERIFY_F64_UNSIGNED_COND", "VERIFY_F64_UNSIGNED_COND_AT_%u", i),
                   false;
        if ((ins.op == MachOp::CmpI64 || ins.op == MachOp::BranchCmpI64
             || ins.op == MachOp::BranchCmpImmI64)
            && uint8_t(ins.cond) > uint8_t(CondCode::Uge))
            return err = fmt_err(a, "VERIFY_I64_COND_OOB", "VERIFY_I64_COND_OOB_AT_%u", i), false;
        if (ins.op == MachOp::DeoptSpill) {
            const size_t rw
                = (sizeof(deopt_meta_header) + p.deopt_plans.size() * sizeof(deopt_meta_site)
                   + p.deopt_bindings.size() * sizeof(deopt_meta_binding))
                  / 8u;
            if (ins.imm32 < 0 || size_t(ins.imm32) >= p.deopt_plans.size() || !p.deopt_spill_fn_addr
                || p.deopt_meta_cp_start == 0xFFFFu || p.deopt_meta_cp_words < rw
                || size_t(p.deopt_meta_cp_start) + p.deopt_meta_cp_words > p.const_pool.size())
                return err = fmt_err(
                           a, "VERIFY_DEOPT_PLAN_INVALID", "VERIFY_DEOPT_PLAN_INVALID_AT_%u", i
                       ),
                       false;
            for (const auto& sp : p.deopt_specs_of(ins))
                if (sp.vreg >= p.num_vregs)
                    return err
                           = fmt_err(a, "VERIFY_DEOPT_VREG_OOB", "VERIFY_DEOPT_VREG_OOB_AT_%u", i),
                           false;
        }
        if (!chk_v(ins.dst, mach_op_dst_bank(ins), i) || !chk_v(ins.lhs, d.lhs_bank, i)
            || !chk_v(ins.rhs, d.rhs_bank, i) || !chk_v(aux_vreg(ins), d.aux_bank, i))
            return false;
        if (ins.is_pmost_call && ins.op != MachOp::CallConstPtrI64)
            return err = fmt_err(a, "VERIFY_PMOST_CALL_OP", "VERIFY_PMOST_CALL_OP_AT_%u", i), false;
        if (is_call_args(ins.op)) {
            if (ins.num_call_args > kMaxCallArgs
                || size_t(ins.call_arg_off) + ins.num_call_args > p.call_arg_pool.size())
                return fail("VERIFY_CALL_ARITY_OOB");
            if (ins.is_pmost_call && ins.num_call_args > get_arch_spec(arch).num_arg_gprs)
                return err
                       = fmt_err(a, "VERIFY_PMOST_ARITY_OOB", "VERIFY_PMOST_ARITY_OOB_AT_%u", i),
                       false;
            for (uint16_t av : p.call_args_of(ins)) {
                if (av == kInvalidVReg || av >= p.num_vregs)
                    return err = fmt_err(a, "VERIFY_CALL_ARG_OOB", "VERIFY_CALL_ARG_OOB_AT_%u", i),
                           false;
                if (ins.is_pmost_call && p.vreg_bank(av) != VRegBank::Gpr64)
                    return err
                           = fmt_err(a, "VERIFY_PMOST_FPR_ARG", "VERIFY_PMOST_FPR_ARG_AT_%u", i),
                           false;
            }
        }
    }
    for (const auto& ins : p.insts)
        if (is_branch(ins.op) && !ldef[ins.target_label])
            return err = fmt_err(
                       a, "VERIFY_UNBOUND_LABEL", "VERIFY_UNBOUND_LABEL_L%u", ins.target_label
                   ),
                   false;
    return is_uncond(p.insts.back().op) || fail("VERIFY_MISSING_FINAL_TERM");
}

/// Run linear-scan register allocation with coalescing and rematerialization.
void allocate_registers(
    const MachProgram& p, const RuntimeArchSpec& sp, CompileOptions o, AllocPlan& plan
) noexcept {
    arena_vec<CfgBlock> bbs(p.arena());
    arena_vec<uint32_t> l2b(p.arena()), calls(p.arena());
    PreCfg              pre{};
    if (p.insts.empty() || build_cfg(p, sp, bbs, l2b, &calls, pre))
        alloc_with_cfg(p, sp, o, pre, plan);
}

/// Validate register, spill-slot, layout, and call-save liveness invariants on plan.
bool validate_allocated_program(
    const MachProgram&     p,
    const RuntimeArchSpec& sp,
    CompileOptions         o,
    const AllocPlan&       plan,
    const char*&           err
) noexcept {
    return validate_with_cfg(p, sp, o, plan, nullptr, err);
}

/// Serialize deoptimization live-location metadata into the reserved constant-pool region.
void serialize_deopt_meta(
    const MachProgram& p,
    const AllocPlan&   plan,
    bool               is_x64,
    int32_t            sbias,
    int32_t            scbias,
    uint8_t*           cp_base
) noexcept {
    const size_t rw = (sizeof(deopt_meta_header) + p.deopt_plans.size() * sizeof(deopt_meta_site)
                       + p.deopt_bindings.size() * sizeof(deopt_meta_binding))
                      / 8u;
    if (p.deopt_plans.empty() || p.deopt_meta_cp_start == 0xFFFFu || p.deopt_meta_cp_words < rw
        || size_t(p.deopt_meta_cp_start) + rw > p.const_pool.size())
        return;
    uint8_t*                dst  = cp_base + size_t(p.deopt_meta_cp_start) * 8u;
    const int32_t           hoff = (p.deopt_frame_flags & DEOPT_FRAME_HAS_HOST_RES) ?
                                       scbias + p.resolve_slot_offset(p.deopt_host_res_slot_off) :
                                       0;
    const int32_t           ooff = (p.deopt_frame_flags & DEOPT_FRAME_HAS_OUT_PTR) ?
                                       scbias + p.resolve_slot_offset(p.deopt_out_ptr_slot_off) :
                                       0;
    const deopt_meta_header hdr{
        p.deopt_spill_fn_addr,
        p.deopt_spill_ctx_addr,
        sbias,
        hoff,
        ooff,
        uint16_t(p.deopt_plans.size()),
        uint8_t(is_x64 ? 1u : 0u),
        p.deopt_frame_flags
    };
    std::memcpy(dst, &hdr, sizeof(hdr)), dst += sizeof(hdr);
    for (const auto& pl : p.deopt_plans) {
        const deopt_meta_site ms{
            pl.spill_len, pl.binding_start, pl.binding_count, pl.cp_id, pl.fault_kind, 0u
        };
        std::memcpy(dst, &ms, sizeof(ms)), dst += sizeof(ms);
    }
    for (const auto& sp : p.deopt_bindings) {
        deopt_meta_binding mb{0, 0, sp.slot_idx, sp.rep_tag, 0};
        const auto&        vi = plan.vregs[sp.vreg];
        if (plan.is_remat(sp.vreg)) {
            const auto& d = p.insts[plan.remat_def[sp.vreg]];
            if (d.op == MachOp::MovImm64)
                mb.loc_kind = uint8_t(deopt_loc_kind::const_bits),
                mb.imm_bits = uint64_t(int64_t(d.imm64));
            else if (d.op == MachOp::LoadConstPool || d.op == MachOp::LoadConstF64)
                mb.loc_kind = uint8_t(deopt_loc_kind::const_bits),
                mb.imm_bits = p.const_pool[d.const_idx].raw_bits;
            else
                mb.loc_kind = uint8_t(deopt_loc_kind::frame_addr),
                mb.byte_off = scbias + p.resolve_slot_offset(d.imm32);
        } else if (vi.spilled) {
            mb.loc_kind = uint8_t(deopt_loc_kind::spill_slot), mb.byte_off = vi.spill_offset;
        } else {
            mb.loc_kind
                = uint8_t(vi.bank == VRegBank::Fpr64 ? deopt_loc_kind::fpr : deopt_loc_kind::gpr);
            mb.byte_off = int32_t(vi.phys_reg);
        }
        std::memcpy(dst, &mb, sizeof(mb)), dst += sizeof(mb);
    }
}

}   // namespace detail

/// Verify, register-allocate, validate, and emit native machine code for prog.
CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts, InspectArtifact* inspect_out
) noexcept {
    CompiledArtifact out;
    out.arch             = arch;
    compile_arena& arena = prog.arena();
    if (prog.oom()) return out.error = "COMPILE_ARENA_OOM", out;
    if (!detail::verify_mach_program(prog, arch, opts, out.error)) return out;

    const RuntimeArchSpec       spec = get_arch_spec(arch);
    arena_vec<detail::CfgBlock> bbs(arena);
    arena_vec<uint32_t>         l2b(arena), calls(arena);
    detail::PreCfg              pre{};
    if (!prog.insts.empty() && !detail::build_cfg(prog, spec, bbs, l2b, &calls, pre))
        return out.error = "COMPILE_ARENA_OOM", out;

    detail::AllocPlan plan(arena);
    detail::alloc_with_cfg(prog, spec, opts, pre, plan);
    if (arena.oom()) return out.error = "COMPILE_ARENA_OOM", out;
    if (!detail::validate_with_cfg(prog, spec, opts, plan, &pre, out.error)) return out;
    out.spill_bytes   = plan.num_spill_slots * 8u;
    out.spilled_vregs = uint16_t(std::min<uint32_t>(plan.num_spill_slots, UINT16_MAX));

    if (inspect_out) [[unlikely]] {
        try {
            inspect_out->reg_alloc.assign(plan.vregs.begin(), plan.vregs.end());
            inspect_out->disasm.clear();
        } catch (...) { return out.error = "INSPECT_ALLOC_FAILED", out; }
    }
    if (arch == TargetArch::X86_64)
        detail::compile_x86_64(prog, spec, plan, opts, out, inspect_out);
    else
        detail::compile_arm64(prog, spec, plan, out, inspect_out);

    if (arena.oom() && out.ok()) out.error = "COMPILE_ARENA_OOM";
    if (!out.ok()) {
        const char* msg = out.error;
        out             = CompiledArtifact{};
        out.arch = arch, out.error = msg;
    }
    return out;
}

/// Compile prog using the default SIMD mode for arch.
CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out
) noexcept {
    CompileOptions o{};
    o.simd_mode = default_simd_mode(arch);
    return compile_mach_program(prog, arch, o, inspect_out);
}

}   // namespace v16::substrate
