// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "substrate/prim/ir.hpp"

namespace v16::prim {
enum class guard_kind { entry, internal };
struct guard_request {
    uint32_t   id;
    guard_kind kind  = guard_kind::entry;
    bool       elide = false;
};
class guard_decision;
/**
 * Own canonical wire bytes from a live graph. Unlisted guards are entry premises.
 * Throws std::invalid_argument for unsupported or malformed graphs/requests.
 * Callers serialize graph access through construction and application.
 */
class compile_artifact {
public:
    compile_artifact(
        const prim_graph&,
        std::string                    build_id,
        std::string                    source_digest,
        std::span<const guard_request> guards      = {},
        uint32_t                       entry_block = 0
    );
    [[nodiscard]] const std::string& canonical_payload() const noexcept { return payload_; }
    [[nodiscard]] const std::string& request_json() const noexcept { return request_; }
    [[nodiscard]] const std::string& artifact_hash() const noexcept { return hash_; }
    [[nodiscard]] const std::string& compiler_build_id() const noexcept { return build_; }

private:
    std::string                build_, payload_, request_, hash_, snapshot_;
    std::vector<guard_request> guards_;
    friend guard_decision      validate_guard_receipt(const compile_artifact&, std::string_view);
    friend uint32_t            apply_verified_guard_elisions(
        prim_graph&, const compile_artifact&, const guard_decision&
    );
};
/** A fail-closed receipt. Only validated receipts can populate its private authority. */
class guard_decision {
public:
    [[nodiscard]] bool claimset_verified() const noexcept { return !hash_.empty(); }
    [[nodiscard]] std::span<const uint32_t> elidable_internal_guard_ids() const noexcept {
        return ids_;
    }

private:
    std::string           hash_;
    std::vector<uint32_t> ids_;
    friend guard_decision validate_guard_receipt(const compile_artifact&, std::string_view);
    friend uint32_t       apply_verified_guard_elisions(
        prim_graph&, const compile_artifact&, const guard_decision&
    );
};
/** Parse an untrusted receipt. Invalid receipts grant zero elisions. */
[[nodiscard]] guard_decision validate_guard_receipt(const compile_artifact&, std::string_view);
/** Explicit opt-in call. Empty path consults V16_LEANKER_FFI_LIB. Failure grants zero elisions. */
[[nodiscard]] guard_decision verify_guard_elisions(
    const compile_artifact&, std::string_view library_path = {}
);
/** Recheck the live graph before removing verified internal guards from instruction lists. */
uint32_t apply_verified_guard_elisions(prim_graph&, const compile_artifact&, const guard_decision&);
}   // namespace v16::prim
