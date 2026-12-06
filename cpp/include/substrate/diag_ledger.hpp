// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "substrate/mach_ir.hpp"

namespace v16::substrate {

enum class BailoutReason : uint8_t {
    None = 0, TypeGuardMismatch = 1, Int64Overflow = 2, ZeroDivision = 3,
    BoundsOrRangeFallback = 4, WatcherInvalidated = 5, CalleeException = 6,
    NonContiguousBuffer = 7, KeywordOrVarargsFallback = 8,
};

constexpr std::string_view bailout_reason_name(BailoutReason r) noexcept {
    switch (r) {
        case BailoutReason::None:                     return "NONE";
        case BailoutReason::TypeGuardMismatch:        return "TYPE_GUARD_MISMATCH";
        case BailoutReason::Int64Overflow:            return "INT64_OVERFLOW";
        case BailoutReason::ZeroDivision:             return "ZERO_DIVISION";
        case BailoutReason::BoundsOrRangeFallback:    return "BOUNDS_OR_RANGE_FALLBACK";
        case BailoutReason::WatcherInvalidated:       return "WATCHER_INVALIDATED";
        case BailoutReason::CalleeException:          return "CALLEE_EXCEPTION";
        case BailoutReason::NonContiguousBuffer:      return "NON_CONTIGUOUS_BUFFER";
        case BailoutReason::KeywordOrVarargsFallback: return "KEYWORD_OR_VARARGS_FALLBACK";
    }
    return "UNKNOWN";
}

struct MissedOptRecord { uint32_t py_line = 0, bc_offset = 0; std::string pass, reason_code, detail; };
struct LoweredIntrinsicRecord { uint32_t py_line = 0; std::string kind, kernel_symbol; };
struct BailoutEventSummary { std::string qualname; uint32_t py_line = 0; BailoutReason reason = BailoutReason::None; std::string observed_type; uint64_t count = 0; };

void record_bailout_event(uint32_t code_id, std::string_view qualname, uint32_t py_line, BailoutReason reason, std::string_view observed_type) noexcept;
std::vector<BailoutEventSummary> get_top_bailouts(size_t max_entries = 16);
void reset_bailouts() noexcept;

std::string format_inspect_jsonl(
    std::string_view qualname, TargetArch arch, size_t code_bytes,
    std::span<const InspectConstEntry> const_pool,
    std::span<const std::string> flat_ssa_dump,
    std::span<const AsmLineRecord> disasm,
    std::span<const LoweredIntrinsicRecord> intrinsics,
    std::span<const MissedOptRecord> missed_opts);

} // namespace v16::substrate
