// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstring>
#include <string>
#ifdef _WIN32
#define V16_MOCK_EXPORT __declspec(dllexport)
#else
#define V16_MOCK_EXPORT __attribute__((visibility("default")))
#endif
extern "C" V16_MOCK_EXPORT uint8_t* lk_verify_primir_cfg(
    const uint8_t* bytes, size_t len, size_t* out_len
) {
    try {
        const std::string input(reinterpret_cast<const char*>(bytes), len);
        auto              field = [&](const std::string& key) {
            const auto start = input.find("\"" + key + "\":") + key.size() + 3;
            const auto end   = input.find(',', start);
            return input.substr(start, end - start);
        };
        const std::string result
            = "{\"schema\":\"v16-primir-cfg\",\"artifact_hash\":" + field("artifact_hash")
              + ",\"compiler_build_id\":" + field("compiler_build_id")
              + ",\"correspondence_tier\":\"native_compiler_artifact_bound\",\"claimset_verified\":"
                "true,"
                "\"elidable_internal_guard_ids\":[6],\"rejected_guards\":[],\"diagnostics\":[]}";
        auto* out = new uint8_t[result.size()];
        std::memcpy(out, result.data(), result.size());
        *out_len = result.size();
        return out;
    } catch (...) {
        *out_len = 0;
        return nullptr;
    }
}
#ifndef V16_MOCK_MISSING_FREE
extern "C" V16_MOCK_EXPORT void lk_free_buf(uint8_t* ptr, size_t) { delete[] ptr; }
#endif
