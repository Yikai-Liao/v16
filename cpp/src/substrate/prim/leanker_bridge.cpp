// SPDX-License-Identifier: MIT
#include "substrate/prim/leanker_bridge.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace v16::prim {
namespace {
std::string quote(std::string_view s) {
    std::string    out   = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 32) {
                out += "\\u00";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else
                out += static_cast<char>(c);
        }
    }
    return out + "\"";
}
std::string ids(std::span<const uint32_t> values) {
    std::string s = "[";
    for (auto v : values) {
        if (s.size() > 1) s += ',';
        s += std::to_string(v);
    }
    return s + "]";
}
std::string sha256(std::string_view input) {
    constexpr uint32_t k[]
        = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
           0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
           0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
           0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
           0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
           0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
           0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
           0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
           0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
           0xc67178f2};
    std::vector<uint8_t> bytes(input.begin(), input.end());
    const uint64_t       bits = uint64_t(bytes.size()) * 8;
    bytes.push_back(0x80);
    while (bytes.size() % 64 != 56) bytes.push_back(0);
    for (int i = 7; i >= 0; --i) bytes.push_back(static_cast<uint8_t>(bits >> (i * 8)));
    std::array<uint32_t, 8> h{
        0x6a09e667,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19
    };
    for (size_t offset = 0; offset < bytes.size(); offset += 64) {
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i)
            for (size_t j = 0; j < 4; ++j) w[i] = (w[i] << 8) | bytes[offset + 4 * i + j];
        for (size_t i = 16; i < 64; ++i) {
            auto x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3)) + w[i - 7]
                   + (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
        }
        auto [a, b, c, d, e, f, g, z] = h;
        for (size_t i = 0; i < 64; ++i) {
            auto t = z + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25))
                     + ((e & f) ^ (~e & g)) + k[i] + w[i];
            auto u = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22))
                     + ((a & b) ^ (a & c) ^ (b & c));
            z      = g;
            g      = f;
            f      = e;
            e      = d + t;
            d      = c;
            c      = b;
            b      = a;
            a      = t + u;
        }
        const uint32_t state[]{a, b, c, d, e, f, g, z};
        for (size_t i = 0; i < 8; ++i) h[i] += state[i];
    }
    std::string out;
    for (auto v : h)
        for (int i = 7; i >= 0; --i) out += "0123456789abcdef"[(v >> (i * 4)) & 15];
    return out;
}
void require(bool condition) {
    if (!condition) throw std::invalid_argument("invalid leanker bridge artifact or receipt");
}
std::string snapshot(const prim_graph& g) {
    // Preserve native fields omitted from the supported wire semantics as well.
    std::string out;
    auto        append = [&](const auto& values) {
        out += std::to_string(values.size()) + ":";
        if (values.size())
            out.append(
                reinterpret_cast<const char*>(values.data()), values.size() * sizeof(*values.data())
            );
    };
    append(g.nodes);
    append(g.consts);
    append(g.const_reps);
    append(g.arg_pool);
    for (const auto& b : g.blocks) {
        append(b.params.span());
        append(b.insts.span());
        append(b.edge_args[0].span());
        append(b.edge_args[1].span());
    }
    return out;
}
// Deliberately closed JSON receipt grammar, bounded before allocating or recursing.
struct json {
    char                     kind = 0;
    std::string              value;
    std::vector<json>        items;
    std::vector<std::string> keys;
    const json&              at(std::string_view key) const {
        auto it = std::find(keys.begin(), keys.end(), key);
        require(kind == '{' && it != keys.end());
        return items[static_cast<size_t>(it - keys.begin())];
    }
};
struct parser {
    std::string_view s;
    size_t           pos = 0;
    void             ws() {
        while (pos < s.size()
               && (s[pos] == ' ' || s[pos] == '\r' || s[pos] == '\n' || s[pos] == '\t'))
            ++pos;
    }
    char take() {
        require(pos < s.size());
        return s[pos++];
    }
    bool consume(char c) {
        ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }
    std::string string() {
        ws();
        require(take() == '"');
        std::string out;
        for (;;) {
            unsigned char c = take();
            if (c == '"') return out;
            require(c >= 32);
            if (c >= 128) {
                const unsigned count = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
                require(c >= 0xc2 && c <= 0xf4);
                uint32_t scalar = c & (0x7f >> count);
                out += static_cast<char>(c);
                for (unsigned i = 0; i < count; ++i) {
                    const unsigned char next = take();
                    require((next & 0xc0) == 0x80);
                    scalar = (scalar << 6) | (next & 63);
                    out += static_cast<char>(next);
                }
                require(
                    scalar
                        >= (count == 1 ? 0x80u :
                            count == 2 ? 0x800u :
                                         0x10000u)
                    && scalar <= 0x10ffff && (scalar < 0xd800 || scalar > 0xdfff)
                );
                continue;
            }
            if (c == '\\') {
                c = take();
                switch (c) {
                case '"':
                case '\\':
                case '/': break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    auto hex4 = [&]() {
                        require(pos + 4 <= s.size());
                        uint32_t v = 0;
                        auto     r = std::from_chars(s.data() + pos, s.data() + pos + 4, v, 16);
                        require(r.ec == std::errc{} && r.ptr == s.data() + pos + 4);
                        pos += 4;
                        return v;
                    };
                    auto v = hex4();
                    if (v >= 0xd800 && v <= 0xdbff) {
                        require(take() == '\\' && take() == 'u');
                        auto low = hex4();
                        require(low >= 0xdc00 && low <= 0xdfff);
                        v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                    } else
                        require(v < 0xdc00 || v > 0xdfff);
                    if (v < 0x80)
                        out += static_cast<char>(v);
                    else {
                        if (v >= 0x10000) out += static_cast<char>(0xf0 | (v >> 18));
                        if (v >= 0x800)
                            out += static_cast<char>(
                                (v >= 0x10000 ? 0x80 : 0xe0) | ((v >> 12) & 63)
                            );
                        out += static_cast<char>((v >= 0x800 ? 0x80 : 0xc0) | ((v >> 6) & 63));
                        out += static_cast<char>(0x80 | (v & 63));
                    }
                    continue;
                }
                default: require(false);
                }
            }
            out += static_cast<char>(c);
        }
    }
    json read(unsigned depth = 0) {
        require(depth < 32);
        ws();
        require(pos < s.size());
        json out;
        out.kind = s[pos];
        if (out.kind == '"') {
            out.value = string();
            return out;
        }
        if (out.kind == '{' || out.kind == '[') {
            ++pos;
            const char close = out.kind == '{' ? '}' : ']';
            if (consume(close)) return out;
            do {
                if (out.kind == '{') {
                    auto key = string();
                    require(std::find(out.keys.begin(), out.keys.end(), key) == out.keys.end());
                    out.keys.push_back(std::move(key));
                    require(consume(':'));
                }
                out.items.push_back(read(depth + 1));
                if (consume(close)) return out;
                require(consume(','));
            } while (true);
        }
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != ']' && s[pos] != '}' && s[pos] != ' '
               && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t')
            ++pos;
        out.value = std::string(s.substr(start, pos - start));
        require(
            out.value == "true" || out.value == "false" || out.value == "null"
            || (!out.value.empty() && out.value.find_first_not_of("0123456789") == std::string::npos
                && (out.value.size() == 1 || out.value[0] != '0'))
        );
        return out;
    }
};
bool text_is(const json& j, std::string_view value) { return j.kind == '"' && j.value == value; }
}   // namespace

compile_artifact::compile_artifact(
    const prim_graph&              g,
    std::string                    build,
    std::string                    source,
    std::span<const guard_request> guards,
    uint32_t                       entry
) : build_(std::move(build)), guards_(guards.begin(), guards.end()) {
    require(!build_.empty() && !source.empty() && entry < g.blocks.size() && !g.oom());
    std::sort(guards_.begin(), guards_.end(), [](auto a, auto b) { return a.id < b.id; });
    for (size_t i = 0; i < guards_.size(); ++i) {
        auto r = guards_[i];
        require(
            r.id < g.nodes.size() && prim_op(g.nodes[r.id].op) == prim_op::guard_pred
            && (!i || guards_[i - 1].id != r.id) && !(r.kind == guard_kind::entry && r.elide)
        );
    }
    std::string           blocks = "[", nodes = "[";
    std::vector<uint32_t> live;
    for (uint32_t bi = 0; bi < g.blocks.size(); ++bi) {
        const auto&           b = g.blocks[bi];
        std::vector<uint32_t> instructions(b.params.span().begin(), b.params.span().end()),
            successors;
        instructions.insert(instructions.end(), b.insts.span().begin(), b.insts.span().end());
        require(!b.insts.empty());
        for (auto id : instructions) {
            require(id < g.nodes.size());
            live.push_back(id);
        }
        const auto& term = g.nodes[b.insts.data[b.insts.size - 1]];
        if (prim_op(term.op) == prim_op::region_branch)
            successors = {term.aux_id, term.extra_u16};
        else if (prim_op(term.op) == prim_op::region_jump && term.aux_id != PRIM_RETURN_BB)
            successors = {term.aux_id};
        if (bi) blocks += ',';
        blocks += "{\"id\":" + std::to_string(bi) + ",\"nodes\":" + ids(instructions)
                  + ",\"successors\":" + ids(successors) + "}";
    }
    std::sort(live.begin(), live.end());
    require(std::adjacent_find(live.begin(), live.end()) == live.end());
    for (auto r : guards_) require(std::binary_search(live.begin(), live.end(), r.id));
    for (auto id : live) {
        const auto& n  = g.nodes[id];
        const auto  op = prim_op(n.op);
        require(n.op < PRIM_OP_COUNT && uint8_t(n.rep) <= uint8_t(val_rep::locked_tok));
        std::vector<uint32_t> args;
        std::string           value = "null", anchor = "null", kind = "null";
        bool                  elide = false;
        if (op == prim_op::constant) {
            if (n.subop == uint8_t(const_kind::literal)) {
                require(
                    n.lhs < g.consts.size() && n.lhs < g.const_reps.size()
                    && g.const_reps[n.lhs] == n.rep
                );
                require(
                    n.rep == val_rep::bool_ || n.rep == val_rep::u8 || n.rep == val_rep::u16
                    || n.rep == val_rep::u32 || n.rep == val_rep::u64
                );
                auto v = g.consts[n.lhs].u64;
                if (n.rep == val_rep::bool_) require(v <= 1);
                value = quote(n.rep == val_rep::bool_ ? (v ? "true" : "false") : std::to_string(v));
            } else
                require(n.subop == uint8_t(const_kind::block_param));
        } else if (op == prim_op::binary || op == prim_op::compare)
            args = {n.lhs, n.rhs};
        else if (op == prim_op::guard_pred || op == prim_op::region_branch)
            args = {n.lhs};
        else
            require(
                op == prim_op::region_jump || op == prim_op::safepoint_poll
                || op == prim_op::deopt_continue
            );
        if (op == prim_op::guard_pred) {
            kind   = "\"entry\"";
            anchor = std::to_string(n.aux_id);
            for (auto r : guards_)
                if (r.id == id) {
                    kind  = r.kind == guard_kind::entry ? "\"entry\"" : "\"internal\"";
                    elide = r.elide;
                }
        }
        if (nodes.size() > 1) nodes += ',';
        nodes += "{\"id\":" + std::to_string(id) + ",\"op\":" + std::to_string(n.op)
                 + ",\"val_rep\":" + std::to_string(uint8_t(n.rep)) + ",\"args\":" + ids(args)
                 + ",\"subop\":" + std::to_string(n.subop) + ",\"value\":" + value
                 + ",\"effect_mask\":"
                 + std::to_string(op == prim_op::safepoint_poll || op_default_has_effect(op))
                 + ",\"deopt_anchor\":" + anchor + ",\"guard_kind\":" + kind
                 + ",\"elide\":" + (elide ? "true" : "false") + "}";
    }
    blocks += "]";
    nodes += "]";
    auto prefix = quote("v16-primir-cfg") + "," + quote(build_) + "," + quote(source) + ","
                  + std::to_string(entry);
    payload_    = "[" + prefix + "," + blocks + "," + nodes + "]";
    hash_       = sha256(payload_);
    request_    = "{\"schema\":\"v16-primir-cfg\",\"compiler_build_id\":" + quote(build_)
                  + ",\"source_digest\":" + quote(source) + ",\"artifact_hash\":" + quote(hash_)
                  + ",\"entry_block\":" + std::to_string(entry) + ",\"blocks\":" + blocks
                  + ",\"nodes\":" + nodes + "}";
    snapshot_   = snapshot(g);
}
guard_decision validate_guard_receipt(const compile_artifact& a, std::string_view receipt) {
    try {
        require(receipt.size() <= 1024 * 1024);
        parser p{receipt};
        auto   j = p.read();
        p.ws();
        require(p.pos == receipt.size() && j.keys.size() == 8);
        require(
            text_is(j.at("schema"), "v16-primir-cfg") && text_is(j.at("artifact_hash"), a.hash_)
            && text_is(j.at("compiler_build_id"), a.build_)
            && text_is(j.at("correspondence_tier"), "native_compiler_artifact_bound")
        );
        const auto& verified = j.at("claimset_verified");
        require(verified.kind == 't' && verified.value == "true");
        for (auto key : {"diagnostics", "rejected_guards"}) {
            const auto& v = j.at(key);
            require(v.kind == '[' && v.items.empty());
        }
        const auto& list = j.at("elidable_internal_guard_ids");
        require(list.kind == '[');
        guard_decision out;
        out.hash_ = a.hash_;
        for (const auto& v : list.items) {
            uint32_t   id = 0;
            const auto result
                = std::from_chars(v.value.data(), v.value.data() + v.value.size(), id);
            require(
                v.kind >= '0' && v.kind <= '9' && result.ec == std::errc{}
                && result.ptr == v.value.data() + v.value.size()
            );
            require(std::any_of(a.guards_.begin(), a.guards_.end(), [&](auto r) {
                return r.id == id && r.kind == guard_kind::internal && r.elide;
            }));
            require(std::find(out.ids_.begin(), out.ids_.end(), id) == out.ids_.end());
            out.ids_.push_back(id);
        }
        return out;
    } catch (const std::exception&) { return {}; }
}
guard_decision verify_guard_elisions(const compile_artifact& a, std::string_view path) {
    if (path.empty()) {
        const char* env = std::getenv("V16_LEANKER_FFI_LIB");
        if (!env || !*env) return {};
        path = env;
    }
    if (path.find('\0') != std::string_view::npos) return {};
    std::string library_path(path);
#ifdef _WIN32
    auto handle = LoadLibraryA(library_path.c_str());
    auto close  = [](HMODULE h) {
        if (h) FreeLibrary(h);
    };
    auto symbol = [&](const char* name) { return GetProcAddress(handle, name); };
#else
    auto handle = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto close  = [](void* h) {
        if (h) dlclose(h);
    };
    auto symbol = [&](const char* name) { return dlsym(handle, name); };
#endif
    if (!handle) return {};
    std::unique_ptr<std::remove_pointer_t<decltype(handle)>, decltype(close)> library(
        handle, close
    );
    // The shared-library ABI is the only boundary where function pointers are converted.
    using verify_fn = uint8_t* (*)(const uint8_t*, size_t, size_t*);
    using free_fn   = void (*)(uint8_t*, size_t);
    auto verify     = reinterpret_cast<verify_fn>(symbol("lk_verify_primir_cfg"));
    auto release    = reinterpret_cast<free_fn>(symbol("lk_free_buf"));
    if (!verify || !release) return {};
    size_t size = 0;
    auto   ptr  = verify(
        reinterpret_cast<const uint8_t*>(a.request_json().data()), a.request_json().size(), &size
    );
    auto deleter = [&](uint8_t* p) {
        if (p) release(p, size);
    };
    std::unique_ptr<uint8_t, decltype(deleter)> buffer(ptr, deleter);
    if (!ptr || size > 1024 * 1024) return {};
    return validate_guard_receipt(a, {reinterpret_cast<const char*>(ptr), size});
}
uint32_t apply_verified_guard_elisions(
    prim_graph& g, const compile_artifact& a, const guard_decision& d
) {
    if (g.is_frozen || !d.claimset_verified() || d.hash_ != a.hash_ || snapshot(g) != a.snapshot_)
        return 0;
    for (const auto& cp : g.cutpoints)
        if (std::find(d.ids_.begin(), d.ids_.end(), cp.resume_prim_pc) != d.ids_.end()) return 0;
    uint32_t removed = 0;
    for (auto& b : g.blocks) {
        if (b.ev_begin > b.ev_end || b.ev_end > g.local_events.size()) continue;
        auto     events = g.local_events.span().subspan(b.ev_begin, b.ev_end - b.ev_begin);
        uint32_t write  = 0;
        for (uint32_t pos = 0; pos < b.insts.size; ++pos) {
            const uint32_t id = b.insts.data[pos];
            const bool has_ssa_event = std::any_of(
                g.local_events.begin(), g.local_events.end(), [id](const local_event& ev) {
                    return ev.ssa_val_id == id;
                }
            );
            const bool removable = std::find(d.ids_.begin(), d.ids_.end(), id) != d.ids_.end()
                                   && pos + 1 < b.insts.size && !has_ssa_event;
            if (removable) {
                const uint32_t next_id = b.insts.data[pos + 1];
                // Keep event indices ordered. Forward traversal also migrates through
                // adjacent elided guards to the first surviving instruction.
                for (auto& ev : events)
                    if (ev.at_prim_pc == id) ev.at_prim_pc = next_id;
                ++removed;
            } else {
                b.insts.data[write++] = id;
            }
        }
        b.insts.size = write;
    }
    return removed;
}
}   // namespace v16::prim
