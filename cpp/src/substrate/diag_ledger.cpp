// SPDX-License-Identifier: MIT
#include "substrate/diag_ledger.hpp"

#include <algorithm>
#include <mutex>
#include <sstream>

namespace v16::substrate {

namespace {

struct Bucket { uint64_t hash = 0; uint32_t line = 0; BailoutReason reason = BailoutReason::None; uint64_t count = 0; std::string qual, obs; };
std::mutex g_mu;
std::vector<Bucket> g_buckets;

uint64_t fnv1a(std::string_view a, uint32_t line, BailoutReason r, std::string_view b) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : a) h = (h ^ c) * 1099511628211ULL;
    h = (h ^ line) * 1099511628211ULL;
    h = (h ^ uint8_t(r)) * 1099511628211ULL;
    for (unsigned char c : b) h = (h ^ c) * 1099511628211ULL;
    return h;
}

std::string esc(std::string_view s) {
    std::string o; o.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else o.push_back(c);
    }
    return o;
}

} // namespace

void record_bailout_event(uint32_t, std::string_view qual, uint32_t line, BailoutReason r, std::string_view obs) noexcept {
    const uint64_t kh = fnv1a(qual, line, r, obs);
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& b : g_buckets) {
        if (b.hash == kh && b.line == line && b.reason == r && b.qual == qual) { ++b.count; return; }
    }
    if (g_buckets.size() < 512) g_buckets.push_back(Bucket{kh, line, r, 1, std::string(qual), std::string(obs)});
}

std::vector<BailoutEventSummary> get_top_bailouts(size_t max_entries) {
    std::vector<BailoutEventSummary> out;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (const auto& b : g_buckets) out.push_back({b.qual, b.line, b.reason, b.obs, b.count});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.count > b.count; });
    if (out.size() > max_entries) out.resize(max_entries);
    return out;
}

void reset_bailouts() noexcept { std::lock_guard<std::mutex> lk(g_mu); g_buckets.clear(); }

std::string format_inspect_jsonl(
    std::string_view qualname, TargetArch arch, size_t code_bytes,
    std::span<const InspectConstEntry> cp,
    std::span<const std::string> ssa,
    std::span<const AsmLineRecord> disasm,
    std::span<const LoweredIntrinsicRecord> intr,
    std::span<const MissedOptRecord> miss) {
    std::ostringstream oss;
    oss << "{\"qualname\":\"" << esc(qualname) << "\",\"target\":\"" << arch_name(arch)
        << "\",\"code_bytes\":" << code_bytes << ",\"const_pool\":[";
    for (size_t i = 0; i < cp.size(); ++i) oss << (i ? "," : "") << "\"@const[" << i << "]:" << esc(cp[i].sym_label) << "\"";
    oss << "],\"lowered_intrinsics\":[";
    for (size_t i = 0; i < intr.size(); ++i)
        oss << (i ? "," : "") << "{\"py_line\":" << intr[i].py_line << ",\"kind\":\"" << esc(intr[i].kind) << "\",\"kernel\":\"" << esc(intr[i].kernel_symbol) << "\"}";
    oss << "],\"missed_optimizations\":[";
    for (size_t i = 0; i < miss.size(); ++i)
        oss << (i ? "," : "") << "{\"py_line\":" << miss[i].py_line << ",\"bc_offset\":" << miss[i].bc_offset << ",\"pass\":\"" << esc(miss[i].pass) << "\",\"reason\":\"" << esc(miss[i].reason_code) << "\",\"detail\":\"" << esc(miss[i].detail) << "\"}";
    oss << "],\"flat_ssa\":[";
    for (size_t i = 0; i < ssa.size(); ++i) oss << (i ? "," : "") << "\"" << esc(ssa[i]) << "\"";
    oss << "],\"ir_asm_map\":[";
    for (size_t i = 0; i < disasm.size(); ++i) {
        const auto& d = disasm[i];
        oss << (i ? "," : "") << "{\"offset\":" << d.code_offset << ",\"ssa_id\":" << d.ssa_id << ",\"py_line\":" << d.py_line << ",\"bytes\":\"" << esc(d.hex_bytes) << "\",\"asm\":\"" << esc(d.mnemonic) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace v16::substrate
