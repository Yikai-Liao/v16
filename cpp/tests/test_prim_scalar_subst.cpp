// SPDX-License-Identifier: MIT
#if defined(Py_BUILD_CORE)
#error "test_prim_scalar_subst must compile under -UPy_BUILD_CORE"
#endif

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/prim/stepper.hpp"
#include "substrate/tile_kernels.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace v16::prim;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::abort();
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z          = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

void verify_subst_sequence(std::span<const std::pair<uint32_t, uint32_t>> ops) {
    std::array<uint32_t, 6> nb{}, rb{};
    payload_subst_table          tbl{};
    tbl.init(nb, rb);

    std::array<uint32_t, 8> eager{0, 1, 2, 3, 4, 5, 6, 7};
    for (const auto [u, v] : ops) {
        CHECK(tbl.record_redirect(u, v));
        const uint32_t target = eager[v];
        for (uint32_t& slot : eager) {
            if (slot == u) slot = target;
        }
    }
    if (!ops.empty()) {
        const uint32_t first_u = ops.front().first;
        const uint32_t root_v  = eager[ops.back().second];
        CHECK(!tbl.record_redirect(first_u, root_v));
        CHECK(!tbl.record_redirect(root_v, first_u));
        CHECK(!tbl.record_redirect(root_v, root_v));
    }
    for (uint32_t id = 0; id < 8u; ++id) {
        CHECK(tbl.lookup(id) == eager[id]);
    }
    tbl.compress();
    CHECK(tbl.compressed);
    for (uint32_t id = 0; id < 6u; ++id) {
        CHECK(tbl.next[id] == eager[id]);
    }
    std::array<uint32_t, 8> payloads{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<uint32_t, 6> identity_bindings{0, 1, 2, 3, 4, 5};
    tbl.resolve_payload_slots(payloads);
    CHECK(payloads == eager);
    for (uint32_t i = 0; i < 6u; ++i) {
        CHECK(identity_bindings[i] == i);
    }
}

uint32_t test_payload_subst_1951() {
    uint32_t                    chain_count = 0;
    std::array<uint32_t, 6> chain{};
    std::array<bool, 6>     used{};

    verify_subst_sequence({});
    chain_count += 1u;

    auto dfs = [&](auto& self, uint32_t depth, uint32_t target_len) -> void {
        if (depth == target_len) {
            std::vector<std::pair<uint32_t, uint32_t>> fwd, rev;
            for (uint32_t i = 0; i + 1u < target_len; ++i) {
                fwd.emplace_back(chain[i], chain[i + 1u]);
            }
            for (uint32_t i = target_len - 1u; i > 0u; --i) {
                rev.emplace_back(chain[i - 1u], chain[i]);
            }
            verify_subst_sequence(fwd);
            verify_subst_sequence(rev);
            chain_count += 1u;
            return;
        }
        for (uint32_t v = 0; v < 6u; ++v) {
            if (!used[v]) {
                used[v]      = true;
                chain[depth] = v;
                self(self, depth + 1u, target_len);
                used[v] = false;
            }
        }
    };
    for (uint32_t len = 2u; len <= 6u; ++len) {
        dfs(dfs, 0u, len);
    }
    CHECK(chain_count == 1951u);

    dct8::lexical_scope           scope;
    v16::substrate::compile_arena arena(scope, 4096);
    auto                          atbl = payload_subst_table::create(arena, 8u);
    CHECK(atbl.record_redirect(1u, 3u));
    CHECK(atbl.record_redirect(2u, 3u));
    CHECK(atbl.record_redirect(3u, 7u));
    CHECK(!atbl.record_redirect(8u, 0u));
    atbl.compress();
    CHECK(atbl.lookup(1u) == 7u && atbl.lookup(2u) == 7u && atbl.lookup(3u) == 7u);
    return chain_count;
}

uint32_t test_loop_demand_64() {
    dct8::lexical_scope           scope;
    v16::substrate::compile_arena arena(scope, 8192);
    auto                          wide = alloc_bitwords(arena, 130u);
    auto                          mask = alloc_bitwords(arena, 130u);
    wide.set(0u);
    wide.set(63u);
    wide.set(64u);
    wide.set(129u);
    wide.set(130u);
    CHECK(wide.test(0u) && wide.test(63u) && wide.test(64u) && wide.test(129u));
    CHECK(!wide.test(130u));
    mask.set(63u);
    wide.and_not(mask);
    CHECK(!wide.test(63u));
    uint32_t seen_bits = 0;
    wide.for_each_set_bit([&](uint32_t b) { seen_bits += b + 1u; });
    CHECK(seen_bits == (1u + 65u + 130u));

    const std::array<std::array<uint32_t, 2>, 4> back_maps{{
        {3u, 3u},
        {3u, 4u},
        {4u, 3u},
        {4u, 4u},
    }};
    uint32_t verified = 0;
    for (uint32_t bm = 0; bm < 4u; ++bm) {
        for (uint32_t nmask = 0; nmask < 4u; ++nmask) {
            for (uint32_t rmask = 0; rmask < 4u; ++rmask) {
                const uint32_t           bb0_defs[2]  = {1u, 2u};
                const uint32_t           bb0_args[2]  = {1u, 2u};
                const uint32_t           bb0_nuse[1]  = {0u};
                const demand_edge_desc   bb0_edges[1] = {{1u, bb0_args, {}}};
                const uint32_t           bb1_pars[2]  = {3u, 4u};
                const uint32_t           bb1_defs[1]  = {5u};
                std::vector<uint32_t> bb1_ruse, bb2_nuse;
                if ((rmask & 1u) != 0u) bb1_ruse.push_back(3u);
                if ((rmask & 2u) != 0u) bb1_ruse.push_back(4u);
                if ((nmask & 1u) != 0u) bb2_nuse.push_back(3u);
                if ((nmask & 2u) != 0u) bb2_nuse.push_back(4u);
                bb2_nuse.push_back(0u);

                const demand_edge_desc bb1_edges[2] = {
                    {1u, back_maps[bm], {}},
                    {2u, {}, {}},
                };
                const demand_block_desc blocks[3] = {
                    {{}, bb0_defs, bb0_nuse, {}, bb0_edges},
                    {bb1_pars, bb1_defs, {}, bb1_ruse, bb1_edges},
                    {{}, {}, bb2_nuse, {}, {}},
                };
                uint64_t     w0 = 0, w1 = 0, w2 = 0, wa = 0, wb = 0;
                bitword_view din[3] = {{{&w0, 1}, 8u}, {{&w1, 1}, 8u}, {{&w2, 1}, 8u}};
                CHECK(propagate_edge_demand(blocks, din, {{&wa, 1}, 8u}, {{&wb, 1}, 8u}));

                uint32_t               fwd_hdr_mask = 0;
                std::array<uint32_t, 2> cur{1u, 2u};
                for (uint32_t trip = 0; trip < 5u; ++trip) {
                    const uint32_t emask = nmask | rmask;
                    if ((emask & 1u) != 0u) fwd_hdr_mask |= cur[0];
                    if ((emask & 2u) != 0u) fwd_hdr_mask |= cur[1];
                    const uint32_t n0 = (back_maps[bm][0] == 3u) ? cur[0] : cur[1];
                    const uint32_t n1 = (back_maps[bm][1] == 3u) ? cur[0] : cur[1];
                    cur               = {n0, n1};
                }
                const uint32_t got_hdr_mask =
                    (din[1].test(3u) ? 1u : 0u) | (din[1].test(4u) ? 2u : 0u);
                CHECK(got_hdr_mask == fwd_hdr_mask);
                CHECK(din[0].test(0u) && din[1].test(0u) && din[2].test(0u));
                CHECK(!din[1].test(5u) && !din[0].test(1u) && !din[0].test(2u));

                const demand_block_desc probe_blocks[3] = {
                    {{}, {}, {}, {}, bb0_edges},
                    blocks[1],
                    blocks[2],
                };
                CHECK(propagate_edge_demand(probe_blocks, din, {{&wa, 1}, 8u}, {{&wb, 1}, 8u}));
                const uint32_t got_entry_mask =
                    (din[0].test(1u) ? 1u : 0u) | (din[0].test(2u) ? 2u : 0u);
                CHECK(got_entry_mask == fwd_hdr_mask);
                verified += 1u;
            }
        }
    }
    CHECK(verified == 64u);
    return verified;
}

uint32_t test_edge_transfers_175() {
    using enum edge_src_kind;
    using enum edge_dst_kind;
    using enum transfer_op;
    using enum transfer_status;

    struct archetype_case {
        std::vector<edge_src_desc> sources;
        std::array<uint32_t, 2>    pair;
    };
    const std::array<archetype_case, 7> archetypes{{
        {{{10u, null_sentinel, false}, {11u, null_sentinel, false}}, {10u, 11u}},
        {{{10u, null_sentinel, false}, {11u, owned, false}}, {10u, 11u}},
        {{{10u, unanchored_borrow, false}, {11u, unanchored_borrow, false}}, {10u, 11u}},
        {{{10u, anchored_borrow, false}, {11u, unanchored_borrow, false}}, {10u, 11u}},
        {{{10u, anchored_borrow, false}, {11u, owned, false}}, {10u, 11u}},
        {{{10u, owned, false}, {11u, owned, false}}, {10u, 11u}},
        {{{10u, owned, false}}, {10u, 10u}},
    }};

    uint32_t total_cases = 0;
    for (const auto& arch : archetypes) {
        auto kind_of = [&](uint32_t vid) -> edge_src_kind {
            for (const auto& s : arch.sources) {
                if (s.val_id == vid) return s.kind;
            }
            std::abort();
        };
        auto idx_of = [&](uint32_t vid) -> int {
            for (size_t i = 0; i < arch.sources.size(); ++i) {
                if (arch.sources[i].val_id == vid) return static_cast<int>(i);
            }
            return -1;
        };
        for (uint32_t c0 = 0; c0 < 5u; ++c0) {
            for (uint32_t c1 = 0; c1 < 5u; ++c1) {
                std::vector<edge_dst_desc> dsts;
                const uint32_t                 choices[2] = {c0, c1};
                bool                           expect_bad = false;
                for (uint16_t slot = 0; slot < 2u; ++slot) {
                    const uint32_t ch = choices[slot];
                    if (ch == 0u) continue;
                    const uint32_t      vid = arch.pair[(ch - 1u) / 2u];
                    const edge_dst_kind dk  = ((ch - 1u) % 2u == 0u) ? borrowed : owning;
                    dsts.push_back({slot, dk, vid});
                    const auto sk = kind_of(vid);
                    if (dk == borrowed && sk != null_sentinel && sk != anchored_borrow) {
                        expect_bad = true;
                    }
                }
                std::array<transfer_action, 16> acts{};
                const auto plan = plan_edge_transfers(arch.sources, dsts, acts);
                if (expect_bad) {
                    CHECK(plan.status == unanchored_borrow_dst);
                    total_cases += 1u;
                    continue;
                }
                CHECK(plan.status == ok);
                std::array<int32_t, 16> rc{};
                std::array<bool, 16>    moved{};
                for (const auto& s : arch.sources) {
                    if (s.kind != null_sentinel) rc[s.val_id] = 1;
                }
                int      phase = 0, last_rel_idx = -1;
                uint32_t n_ret = 0, n_mov = 0, n_rel = 0, n_bind = 0;
                for (uint32_t ai = 0; ai < plan.action_count; ++ai) {
                    const auto& act = acts[ai];
                    const auto  sk  = kind_of(act.src_val_id);
                    if (act.op == retain_ref) {
                        CHECK(phase == 0 && sk != null_sentinel && rc[act.src_val_id] > 0);
                        rc[act.src_val_id] += 1;
                        n_ret += 1u;
                    } else if (act.op == bind_param) {
                        CHECK(phase <= 1);
                        phase = 1;
                        if (sk != null_sentinel) CHECK(rc[act.src_val_id] > 0);
                        if (act.moved_owned != 0u) {
                            CHECK(sk == owned && !moved[act.src_val_id]);
                            moved[act.src_val_id] = true;
                            n_mov += 1u;
                        }
                        n_bind += 1u;
                    } else {
                        CHECK(act.op == release_ref);
                        phase          = 2;
                        const int sidx = idx_of(act.src_val_id);
                        CHECK(sidx > last_rel_idx && sk == owned && !moved[act.src_val_id]);
                        CHECK(rc[act.src_val_id] > 0);
                        rc[act.src_val_id] -= 1;
                        last_rel_idx = sidx;
                        n_rel += 1u;
                    }
                }
                CHECK(n_ret == plan.retain_count && n_mov == plan.move_count);
                CHECK(n_rel == plan.release_count && n_bind == dsts.size());
                for (const auto& s : arch.sources) {
                    if (s.kind == unanchored_borrow) {
                        CHECK(rc[s.val_id] >= 1);
                        rc[s.val_id] -= 1;
                    }
                }
                for (const auto& d : dsts) {
                    if (d.kind == owning && kind_of(d.src_val_id) != null_sentinel) {
                        CHECK(rc[d.src_val_id] > 0);
                        rc[d.src_val_id] -= 1;
                    }
                }
                for (const auto& d : dsts) {
                    if (d.kind == borrowed && kind_of(d.src_val_id) != null_sentinel) {
                        CHECK(rc[d.src_val_id] > 0);
                    }
                }
                for (const auto& s : arch.sources) {
                    const int32_t expected_end = (s.kind == anchored_borrow) ? 1 : 0;
                    CHECK(rc[s.val_id] == expected_end);
                }
                total_cases += 1u;
            }
        }
    }
    CHECK(total_cases == 175u);

    const edge_src_desc              dom_srcs[1] = {{3u, owned, true}};
    const edge_dst_desc              dom_dsts[2] = {{0u, borrowed, 3u}, {1u, owning, 3u}};
    std::array<transfer_action, 4> dom_acts{};
    const auto                       dom_plan = plan_edge_transfers(dom_srcs, dom_dsts, dom_acts);
    CHECK(dom_plan.status == ok && dom_plan.retain_count == 1u);
    CHECK(dom_plan.move_count == 0u && dom_plan.release_count == 0u);

    std::array<transfer_action, 1> tiny_acts{};
    CHECK(plan_edge_transfers(dom_srcs, dom_dsts, tiny_acts).status == out_of_space);
    const edge_dst_desc bad_dst[1] = {{0u, owning, 99u}};
    CHECK(plan_edge_transfers(dom_srcs, bad_dst, dom_acts).status == unknown_src);
    const edge_src_desc dup_srcs[2] = {{3u, owned, false}, {3u, owned, false}};
    CHECK(plan_edge_transfers(dup_srcs, {}, dom_acts).status == unknown_src);
    return total_cases;
}

uint32_t test_cfg_conservation_10000() {
    using enum edge_src_kind;
    using enum edge_dst_kind;
    using enum transfer_op;
    using enum transfer_status;

    uint32_t verified_seeds = 0;
    for (uint64_t seed = 0; seed < 10000u; ++seed) {
        uint64_t rng  = seed + 0x16004bULL;
        auto     pick = [&](uint32_t mod) -> uint32_t {
            return static_cast<uint32_t>(splitmix64(rng) % mod);
        };

        const bool     dom_owned_live = (pick(2u) == 1u);
        const bool     take_loop      = (pick(4u) != 0u);
        const uint32_t trips          = take_loop ? (1u + pick(3u)) : 0u;

        auto pick_bb0_val = [&]() -> uint32_t {
            constexpr uint32_t pool[5] = {0u, 1u, 2u, 3u, 4u};
            return pool[pick(5u)];
        };
        auto pick_loop_val = [&]() -> uint32_t {
            const uint32_t v = (std::array<uint32_t, 6>{0u, 1u, 2u, 5u, 6u, 7u})[pick(6u)];
            return (v == 2u && !dom_owned_live) ? 1u : v;
        };
        auto pick_post_val = [&]() -> uint32_t {
            const uint32_t v = (std::array<uint32_t, 5>{0u, 1u, 2u, 5u, 6u})[pick(5u)];
            return (v == 2u && !dom_owned_live) ? 1u : v;
        };

        const uint32_t e01_args[2]  = {pick_bb0_val(), pick_bb0_val()};
        const uint32_t e03_args[2]  = {pick_bb0_val(), pick_bb0_val()};
        const uint32_t back_args[2] = {pick_loop_val(), pick_loop_val()};
        const uint32_t e23_args[2]  = {pick_post_val(), pick_post_val()};

        auto is_borrow_safe_val = [&](uint32_t v) -> bool {
            return v == 0u || v == 1u || (v == 2u && dom_owned_live);
        };
        edge_dst_kind hdr_dk[2]{owning, owning};
        for (uint32_t i = 0; i < 2u; ++i) {
            if (pick(2u) == 1u && is_borrow_safe_val(e01_args[i])) {
                const uint32_t b = back_args[i];
                if (is_borrow_safe_val(b) || b == 5u || b == 6u) hdr_dk[i] = borrowed;
            }
        }
        if (hdr_dk[0] == borrowed && back_args[0] == 6u && hdr_dk[1] == owning) hdr_dk[0] = owning;
        if (hdr_dk[1] == borrowed && back_args[1] == 5u && hdr_dk[0] == owning) hdr_dk[1] = owning;

        auto post_safe = [&](uint32_t v) -> bool {
            return is_borrow_safe_val(v) || (v == 5u && hdr_dk[0] == borrowed) ||
                   (v == 6u && hdr_dk[1] == borrowed);
        };
        edge_dst_kind join_dk[2]{owning, owning};
        for (uint32_t i = 0; i < 2u; ++i) {
            if (pick(2u) == 1u && is_borrow_safe_val(e03_args[i]) && post_safe(e23_args[i])) {
                join_dk[i] = borrowed;
            }
        }

        const uint32_t          bb0_defs[2]  = {3u, 4u};
        const demand_edge_desc  bb0_edges[2] = {{1u, e01_args, {}}, {3u, e03_args, {}}};
        const uint32_t          bb1_pars[2]  = {5u, 6u};
        const uint32_t          bb1_defs[1]  = {7u};
        const demand_edge_desc  bb1_edges[2] = {{1u, back_args, {}}, {2u, {}, {}}};
        const demand_edge_desc  bb2_edges[1] = {{3u, e23_args, {}}};
        const uint32_t          bb3_pars[2]  = {8u, 9u};
        const uint32_t          bb3_uses[3]  = {8u, 9u, dom_owned_live ? 2u : 8u};
        const demand_block_desc blocks[4]    = {
            {{}, bb0_defs, {}, {}, bb0_edges},
            {bb1_pars, bb1_defs, {}, {}, bb1_edges},
            {{}, {}, {}, {}, bb2_edges},
            {bb3_pars, {}, bb3_uses, {}, {}},
        };
        uint64_t     w[6]{};
        bitword_view din[4] = {{{&w[0], 1}, 16u}, {{&w[1], 1}, 16u},
                               {{&w[2], 1}, 16u}, {{&w[3], 1}, 16u}};
        CHECK(propagate_edge_demand(blocks, din, {{&w[4], 1}, 16u}, {{&w[5], 1}, 16u}));

        std::vector<int32_t> obj_rc(16, 0);
        auto                     alloc_obj = [&](int32_t init_rc) -> int {
            obj_rc.push_back(init_rc);
            return static_cast<int>(obj_rc.size() - 1u);
        };
        std::array<int, 16> val_obj{};
        val_obj.fill(-1);
        const int anchored_obj = alloc_obj(1);
        const int dom_obj      = alloc_obj(1);
        const int bb0_owned    = alloc_obj(1);
        const int bb0_unanch   = alloc_obj(1);
        val_obj[0]             = -1;
        val_obj[1]             = anchored_obj;
        val_obj[2]             = dom_obj;
        val_obj[3]             = bb0_owned;
        val_obj[4]             = bb0_unanch;

        auto run_edge = [&](std::span<const edge_src_desc> srcs,
                            std::span<const edge_dst_desc> dsts, uint32_t dst_base) {
            std::array<transfer_action, 16> acts{};
            const auto plan = plan_edge_transfers(srcs, dsts, acts);
            CHECK(plan.status == ok);
            std::array<int, 2> next_objs{-1, -1};
            for (uint32_t ai = 0; ai < plan.action_count; ++ai) {
                const auto& a  = acts[ai];
                auto        sk = null_sentinel;
                for (const auto& s : srcs) {
                    if (s.val_id == a.src_val_id) sk = s.kind;
                }
                const int oid = val_obj[a.src_val_id];
                if (a.op == retain_ref) {
                    CHECK(sk != null_sentinel);
                    if (oid >= 0) {
                        CHECK(obj_rc[static_cast<size_t>(oid)] > 0);
                        obj_rc[static_cast<size_t>(oid)] += 1;
                    }
                } else if (a.op == bind_param) {
                    if (oid >= 0) CHECK(obj_rc[static_cast<size_t>(oid)] > 0);
                    next_objs[a.dst_param_idx] = oid;
                } else {
                    CHECK(sk == owned);
                    if (oid >= 0) {
                        CHECK(obj_rc[static_cast<size_t>(oid)] > 0);
                        obj_rc[static_cast<size_t>(oid)] -= 1;
                    }
                }
            }
            val_obj[dst_base]      = next_objs[0];
            val_obj[dst_base + 1u] = next_objs[1];
        };

        const edge_src_desc bb0_srcs[5] = {
            {0u, null_sentinel, false},
            {1u, anchored_borrow, true},
            {2u, owned, dom_owned_live},
            {3u, owned, false},
            {4u, unanchored_borrow, false},
        };
        if (!take_loop) {
            const edge_dst_desc dsts[2] = {{0u, join_dk[0], e03_args[0]},
                                           {1u, join_dk[1], e03_args[1]}};
            run_edge(bb0_srcs, dsts, 8u);
            CHECK(obj_rc[static_cast<size_t>(bb0_unanch)] >= 1);
            obj_rc[static_cast<size_t>(bb0_unanch)] -= 1;
        } else {
            const edge_dst_desc e01_dsts[2] = {{0u, hdr_dk[0], e01_args[0]},
                                               {1u, hdr_dk[1], e01_args[1]}};
            run_edge(bb0_srcs, e01_dsts, 5u);
            CHECK(obj_rc[static_cast<size_t>(bb0_unanch)] >= 1);
            obj_rc[static_cast<size_t>(bb0_unanch)] -= 1;

            for (uint32_t t = 0; t < trips; ++t) {
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (val_obj[5u + p] >= 0) {
                        CHECK(obj_rc[static_cast<size_t>(val_obj[5u + p])] > 0);
                    }
                }
                val_obj[7] = alloc_obj(1);
                const edge_src_desc loop_srcs[6] = {
                    {0u, null_sentinel, false},
                    {1u, anchored_borrow, true},
                    {2u, dom_owned_live ? owned : null_sentinel, dom_owned_live},
                    {5u, hdr_dk[0] == owning ? owned : anchored_borrow, false},
                    {6u, hdr_dk[1] == owning ? owned : anchored_borrow, false},
                    {7u, owned, false},
                };
                if (!dom_owned_live) val_obj[2] = -1;
                if (t + 1u < trips) {
                    const edge_dst_desc b_dsts[2] = {{0u, hdr_dk[0], back_args[0]},
                                                     {1u, hdr_dk[1], back_args[1]}};
                    run_edge(loop_srcs, b_dsts, 5u);
                } else {
                    const edge_src_desc exit_srcs[1] = {{7u, owned, false}};
                    run_edge(exit_srcs, {}, 10u);
                    const edge_src_desc post_srcs[5] = {
                        loop_srcs[0], loop_srcs[1], loop_srcs[2], loop_srcs[3], loop_srcs[4],
                    };
                    const edge_dst_desc j_dsts[2] = {{0u, join_dk[0], e23_args[0]},
                                                     {1u, join_dk[1], e23_args[1]}};
                    run_edge(post_srcs, j_dsts, 8u);
                }
            }
        }
        for (uint32_t p = 0; p < 2u; ++p) {
            const int oid = val_obj[8u + p];
            if (oid >= 0) {
                CHECK(obj_rc[static_cast<size_t>(oid)] > 0);
                if (join_dk[p] == owning) obj_rc[static_cast<size_t>(oid)] -= 1;
            }
        }
        if (dom_owned_live) {
            CHECK(obj_rc[static_cast<size_t>(dom_obj)] > 0);
            obj_rc[static_cast<size_t>(dom_obj)] -= 1;
        }
        for (size_t oi = 16u; oi < obj_rc.size(); ++oi) {
            const int32_t want = (static_cast<int>(oi) == anchored_obj) ? 1 : 0;
            CHECK(obj_rc[oi] == want);
        }
        verified_seeds += 1u;
    }
    CHECK(verified_seeds == 10000u);
    return verified_seeds;
}

int ref_mixed_ord(int64_t x, double f) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(f);
    const bool     neg  = (bits >> 63u) != 0u;
    const int      exp  = static_cast<int>((bits >> 52u) & 0x7ffu);
    const uint64_t frac = bits & ((uint64_t{1} << 52u) - 1u);
    if (exp == 0x7ff) return neg ? 1 : -1;
    if (exp == 0 && frac == 0u) return (x < 0) ? -1 : (x > 0 ? 1 : 0);
    if (exp == 0) return neg ? (x < 0 ? -1 : 1) : (x <= 0 ? -1 : 1);

    const uint64_t sig = (uint64_t{1} << 52u) | frac;
    const int      e2  = exp - 1075;
    const uint64_t ux  = (x < 0) ? (static_cast<uint64_t>(-(x + 1)) + 1ULL)
                                   : static_cast<uint64_t>(x);
    if (e2 < 0) {
        const auto sh = static_cast<uint32_t>(-e2);
        if (sh >= 53u) return neg ? (x < 0 ? -1 : 1) : (x <= 0 ? -1 : 1);
        const uint64_t mag = sig >> sh;
        const uint64_t rem = sig & ((uint64_t{1} << sh) - 1u);
        if (!neg) {
            if (x < 0) return -1;
            return (ux != mag) ? (ux < mag ? -1 : 1) : (rem == 0u ? 0 : -1);
        }
        if (x >= 0) return 1;
        return (ux != mag) ? (ux > mag ? -1 : 1) : (rem == 0u ? 0 : 1);
    }
    if (e2 >= 12) return neg ? 1 : -1;
    if (e2 == 11) {
        if (!neg) return -1;
        if (frac != 0u) return 1;
        return (x == INT64_MIN) ? 0 : 1;
    }
    const uint64_t mag = sig << static_cast<uint32_t>(e2);
    if (!neg) return (x < 0) ? -1 : (ux < mag ? -1 : (ux > mag ? 1 : 0));
    return (x >= 0) ? 1 : (ux > mag ? -1 : (ux < mag ? 1 : 0));
}

void test_scalar_and_mixed_cmp_d20() {
    using enum scalar_op;
    using enum scalar_status;
    using enum scalar_cmp;

    auto ei = [](scalar_op op, int64_t a, int64_t b = 0) {
        return eval_scalar_prim(op, {.i64 = a}, {.i64 = b});
    };
    auto ef = [](scalar_op op, double a, double b = 0.0) {
        return eval_scalar_prim(op, {.f64 = a}, {.f64 = b});
    };

    CHECK(ei(i64_add, 40, 2).status == ok && ei(i64_add, 40, 2).val.i64 == 42);
    CHECK(ei(i64_add, INT64_MAX, 1).status == overflow);
    CHECK(ei(i64_sub, INT64_MIN, 1).status == overflow);
    CHECK(ei(i64_mul, INT64_MIN, -1).status == overflow);
    CHECK(ei(i64_mul, -6, 7).val.i64 == -42);
    CHECK(ei(i64_neg, INT64_MIN).status == overflow);
    CHECK(ei(i64_neg, -19).val.i64 == 19);
    CHECK(ei(i64_abs, INT64_MIN).status == overflow);
    CHECK(ei(i64_abs, -19).val.i64 == 19 && ei(i64_abs, 19).val.i64 == 19);

    CHECK(ei(i64_floordiv, 7, 0).status == zero_div);
    CHECK(ei(i64_mod, 7, 0).status == zero_div);
    CHECK(ei(i64_floordiv, INT64_MIN, -1).status == overflow);
    CHECK(ei(i64_mod, INT64_MIN, -1).status == ok && ei(i64_mod, INT64_MIN, -1).val.i64 == 0);
    CHECK(ei(i64_floordiv, INT64_MIN, 1).val.i64 == INT64_MIN);
    CHECK(ei(i64_floordiv, -7, 2).val.i64 == -4 && ei(i64_mod, -7, 2).val.i64 == 1);
    CHECK(ei(i64_floordiv, 7, -2).val.i64 == -4 && ei(i64_mod, 7, -2).val.i64 == -1);
    CHECK(ei(i64_floordiv, -7, -2).val.i64 == 3 && ei(i64_mod, -7, -2).val.i64 == -1);

    CHECK(ei(i64_lshift, 1, -1).status == domain_err);
    CHECK(ei(i64_lshift, 0, 64).status == ok && ei(i64_lshift, 0, 64).val.i64 == 0);
    CHECK(ei(i64_lshift, 1, 64).status == overflow);
    CHECK(ei(i64_lshift, 1, 63).status == overflow);
    CHECK(ei(i64_lshift, -1, 63).status == ok && ei(i64_lshift, -1, 63).val.i64 == INT64_MIN);
    CHECK(ei(i64_lshift, -2, 63).status == overflow);
    CHECK(ei(i64_rshift, 1, -1).status == domain_err);
    CHECK(ei(i64_rshift, -1, 64).val.i64 == -1 && ei(i64_rshift, 42, 64).val.i64 == 0);
    CHECK(ei(i64_rshift, -8, 2).val.i64 == -2);
    CHECK(ei(i64_bit_and, 0b1100, 0b1010).val.i64 == 0b1000);
    CHECK(ei(i64_bit_or, 0b1100, 0b1010).val.i64 == 0b1110);
    CHECK(ei(i64_bit_xor, 0b1100, 0b1010).val.i64 == 0b0110);
    CHECK(ei(i64_bit_not, 0).val.i64 == -1);

    const double pos_inf = 1.0 / 0.0, neg_inf = -1.0 / 0.0, qnan = __builtin_nan("");
    CHECK(ef(f64_truediv, 1.0, 0.0).status == zero_div);
    CHECK(ef(f64_truediv, 1.0, -0.0).status == zero_div);
    CHECK(ef(f64_floordiv, 1.0, 0.0).status == zero_div);
    CHECK(ef(f64_mod, 1.0, 0.0).status == zero_div);

    const auto m_pos_neg = ef(f64_mod, 0.0, -1.0);
    CHECK(m_pos_neg.status == ok && m_pos_neg.val.f64 == 0.0 && std::signbit(m_pos_neg.val.f64));
    const auto d_neg_pos = ef(f64_floordiv, -0.0, 1.0);
    CHECK(d_neg_pos.status == ok && d_neg_pos.val.f64 == 0.0 && std::signbit(d_neg_pos.val.f64));
    const auto m_neg_pos = ef(f64_mod, -0.0, 1.0);
    CHECK(m_neg_pos.status == ok && m_neg_pos.val.f64 == 0.0 && !std::signbit(m_neg_pos.val.f64));
    CHECK(ef(f64_floordiv, 1.0, neg_inf).val.f64 == -1.0);
    CHECK(ef(f64_mod, 1.0, neg_inf).val.f64 == neg_inf);
    CHECK(std::isnan(ef(f64_floordiv, pos_inf, 1.0).val.f64));
    CHECK(std::isnan(ef(f64_mod, qnan, 2.0).val.f64));

    const auto sq_nz = ef(f64_sqrt, -0.0);
    CHECK(sq_nz.status == ok && sq_nz.val.f64 == 0.0 && std::signbit(sq_nz.val.f64));
    CHECK(ef(f64_sqrt, -1.0).status == domain_err);
    CHECK(ef(f64_sqrt, 9.0).val.f64 == 3.0);

    double exact_out = 0.0;
    CHECK(try_i64_to_f64_exact(MAX_EXACT_F64_INT, exact_out) && exact_out == 9007199254740992.0);
    CHECK(try_i64_to_f64_exact(-MAX_EXACT_F64_INT, exact_out));
    CHECK(!try_i64_to_f64_exact(MAX_EXACT_F64_INT + 1, exact_out));
    CHECK(ei(i64_to_f64_exact, MAX_EXACT_F64_INT + 1).status == overflow);
    CHECK(v16::prim::floor_f64_to_i64(qnan).status == domain_err);
    CHECK(v16::prim::ceil_f64_to_i64(pos_inf).status == domain_err);
    CHECK(v16::prim::floor_f64_to_i64(-9223372036854775808.0).val.i64 == INT64_MIN);
    CHECK(v16::prim::floor_f64_to_i64(9223372036854775808.0).status == overflow);
    CHECK(v16::prim::floor_f64_to_i64(-1.25).val.i64 == -2);
    CHECK(v16::prim::ceil_f64_to_i64(-1.25).val.i64 == -1);

    const std::array<int64_t, 15> cmp_ints{{
        INT64_MIN, INT64_MIN + 1, -(int64_t{1} << 53) - 1, -(int64_t{1} << 53),
        -2, -1, 0, 1, 2, (int64_t{1} << 53) - 1, int64_t{1} << 53,
        (int64_t{1} << 53) + 1, (int64_t{1} << 53) + 2, INT64_MAX - 1, INT64_MAX,
    }};
    const std::array<double, 18> cmp_flts{{
        neg_inf,
        std::nextafter(-9223372036854775808.0, neg_inf),
        -9223372036854775808.0,
        -9007199254740992.0,
        -2.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.5,
        9007199254740992.0,
        9007199254740994.0,
        std::nextafter(9223372036854775808.0, 0.0),
        9223372036854775808.0,
        pos_inf,
        qnan,
    }};
    const std::array<scalar_cmp, 6> preds{{eq, ne, lt, le, gt, ge}};
    for (const int64_t xi : cmp_ints) {
        for (const double fd : cmp_flts) {
            if (std::isnan(fd)) {
                for (const auto p : preds) {
                    const bool want = (p == ne);
                    CHECK(eval_mixed_cmp(p, xi, fd) == want);
                    CHECK(eval_mixed_cmp_f64_i64(p, fd, xi) == want);
                }
                continue;
            }
            const int o = ref_mixed_ord(xi, fd);
            CHECK(eval_mixed_cmp(eq, xi, fd) == (o == 0));
            CHECK(eval_mixed_cmp(ne, xi, fd) == (o != 0));
            CHECK(eval_mixed_cmp(lt, xi, fd) == (o < 0));
            CHECK(eval_mixed_cmp(le, xi, fd) == (o <= 0));
            CHECK(eval_mixed_cmp(gt, xi, fd) == (o > 0));
            CHECK(eval_mixed_cmp(ge, xi, fd) == (o >= 0));
            CHECK(eval_mixed_cmp_f64_i64(eq, fd, xi) == (o == 0));
            CHECK(eval_mixed_cmp_f64_i64(ne, fd, xi) == (o != 0));
            CHECK(eval_mixed_cmp_f64_i64(lt, fd, xi) == (o > 0));
            CHECK(eval_mixed_cmp_f64_i64(le, fd, xi) == (o >= 0));
            CHECK(eval_mixed_cmp_f64_i64(gt, fd, xi) == (o < 0));
            CHECK(eval_mixed_cmp_f64_i64(ge, fd, xi) == (o <= 0));
        }
    }
    CHECK(!eval_mixed_cmp(eq, (int64_t{1} << 53) + 1, 9007199254740992.0));
    CHECK(eval_mixed_cmp(gt, (int64_t{1} << 53) + 1, 9007199254740992.0));

    // D20 compile-time active-union gate across all 21 pure constexpr scalar_op cases:
    constexpr v16_val_slot poison_f64{.f64 = -3.75};
    constexpr v16_val_slot poison_i64{.i64 = -99};
    constexpr v16_val_slot poison_limbs{
        .exact_limbs = {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL}};
    static_assert(eval_scalar_prim(i64_add, {.i64 = 19}, {.i64 = 23}).val.i64 == 42);
    static_assert(eval_scalar_prim(i64_sub, {.i64 = 50}, {.i64 = 8}).val.i64 == 42);
    static_assert(eval_scalar_prim(i64_mul, {.i64 = -6}, {.i64 = -7}).val.i64 == 42);
    static_assert(eval_scalar_prim(i64_neg, {.i64 = -42}, poison_f64).val.i64 == 42);
    static_assert(eval_scalar_prim(i64_abs, {.i64 = -42}, poison_limbs).val.i64 == 42);
    static_assert(eval_scalar_prim(i64_floordiv, {.i64 = -7}, {.i64 = 3}).val.i64 == -3);
    static_assert(eval_scalar_prim(i64_mod, {.i64 = -7}, {.i64 = 3}).val.i64 == 2);
    static_assert(eval_scalar_prim(i64_lshift, {.i64 = 3}, {.i64 = 4}).val.i64 == 48);
    static_assert(eval_scalar_prim(i64_rshift, {.i64 = -8}, {.i64 = 2}).val.i64 == -2);
    static_assert(eval_scalar_prim(i64_bit_and, {.i64 = 12}, {.i64 = 10}).val.i64 == 8);
    static_assert(eval_scalar_prim(i64_bit_or, {.i64 = 12}, {.i64 = 10}).val.i64 == 14);
    static_assert(eval_scalar_prim(i64_bit_xor, {.i64 = 12}, {.i64 = 10}).val.i64 == 6);
    static_assert(eval_scalar_prim(i64_bit_not, {.i64 = 0}, poison_f64).val.i64 == -1);
    static_assert(eval_scalar_prim(int_to_f64_ieee, {.i64 = 9}, poison_f64).val.f64 == 9.0);
    static_assert(eval_scalar_prim(i64_to_f64_exact, {.i64 = 17}, poison_f64).val.f64 == 17.0);
    static_assert(eval_scalar_prim(f64_add, {.f64 = 1.25}, {.f64 = 2.75}).val.f64 == 4.0);
    static_assert(eval_scalar_prim(f64_sub, {.f64 = 5.5}, {.f64 = 1.5}).val.f64 == 4.0);
    static_assert(eval_scalar_prim(f64_mul, {.f64 = 2.5}, {.f64 = 4.0}).val.f64 == 10.0);
    static_assert(eval_scalar_prim(f64_truediv, {.f64 = 9.0}, {.f64 = 2.0}).val.f64 == 4.5);
    static_assert(eval_scalar_prim(f64_truediv, {.f64 = 1.0}, {.f64 = -0.0}).status == zero_div);
    static_assert(eval_scalar_prim(f64_neg, {.f64 = -3.5}, poison_i64).val.f64 == 3.5);
    static_assert(eval_scalar_prim(f64_abs, {.f64 = -0.0}, poison_limbs).val.f64 == 0.0);

    CHECK(eval_f64_libm(f64_add, 3.75, 1.25).status == domain_err);
    v16_val_slot tmp_out{};
    prim_node    cast_n{};
    cast_n.op  = static_cast<uint8_t>(v16::prim::prim_op::cast);
    cast_n.rep = v16::prim::val_rep::f64;
    CHECK(!eval_prim_scalar_node(cast_n, {.i64 = 7}, poison_limbs, tmp_out, true));
    prim_node sqrt_n{};
    sqrt_n.op    = static_cast<uint8_t>(v16::prim::prim_op::unary);
    sqrt_n.rep   = v16::prim::val_rep::f64;
    sqrt_n.subop = static_cast<uint8_t>(v16::prim::unary_kind::sqrt);
    const double neg_qnan = std::bit_cast<double>(0xfff8000000000000ULL);
    CHECK(eval_prim_scalar_node(sqrt_n, {.f64 = neg_qnan}, poison_i64, tmp_out, true) &&
          std::isnan(tmp_out.f64));
    sqrt_n.rep = v16::prim::val_rep::f32;
    const v16_val_slot neg_qnan32{.u64 = 0xffc00000ULL};
    CHECK(eval_prim_scalar_node(sqrt_n, neg_qnan32, poison_f64, tmp_out, true) &&
          std::isnan(std::bit_cast<float>(static_cast<uint32_t>(tmp_out.u64))));

    static_assert(floordiv_i64_nonzero(-7, 3) == -3);
    static_assert(mod_i64_nonzero(-7, 3) == 2);
    static_assert(floordiv_i64_nonzero(7, -3) == -3);
    static_assert(mod_i64_nonzero(7, -3) == -2);
    static_assert(mod_i64_nonzero(INT64_MIN, -1) == 0);
    CHECK(floordiv_f64_nonzero(1.0, 0.1) == 9.0);
    CHECK(std::signbit(floordiv_f64_nonzero(0.0, -3.0)));
    CHECK(std::signbit(mod_f64_nonzero(-0.0, -3.0)));
    CHECK(!std::signbit(mod_f64_nonzero(-0.0, 3.0)));

    // CPython Modules/mathmodule.c _vector_norm (csum = 1.0 Fast2Sum) 0-ULP reference oracle.
    auto ref_cpython_vnorm2 = [](double x, double y) noexcept -> double {
        const double ax = std::fabs(x), ay = std::fabs(y);
        if (std::isinf(ax) || std::isinf(ay)) return 1.0 / 0.0;
        if (std::isnan(ax) || std::isnan(ay)) return std::numeric_limits<double>::quiet_NaN();
        double hi = ax > ay ? ax : ay, lo = ax > ay ? ay : ax, pfx = 1.0;
        if (hi == 0.0) return 0.0;
        int e = 0;
        (void)std::frexp(hi, &e);
        if (e < -1023) {
            hi *= 0x1p+1022;
            lo *= 0x1p+1022;
            pfx = 0x1p-1022;
            (void)std::frexp(hi, &e);
        }
        const double sc = std::ldexp(1.0, -e);
        double       cs = 1.0, f1 = 0.0, f2 = 0.0;
        for (const double v : {hi, lo}) {
            const double u = v * sc, p = u * u, pe = std::fma(u, u, -p);
            const double old = cs;
            cs               = old + p;
            f1 += pe;
            f2 += p + (old - cs);
        }
        const double h  = std::sqrt((f2 + f1) + (cs - 1.0));
        const double sq = -(h * h), sqe = -std::fma(h, h, sq);
        const double nc = cs + sq, nse = sq + (cs - nc);
        return pfx * ((h + ((nc - 1.0) + ((f1 + sqe) + (f2 + nse))) / (h + h)) / sc);
    };

    CHECK(cpython_hypot(3.0, 4.0) == 5.0);
    CHECK(cpython_hypot(5.0, 12.0) == 13.0);
    CHECK(cpython_hypot(pos_inf, qnan) == pos_inf);
    CHECK(cpython_hypot(qnan, neg_inf) == pos_inf);
    CHECK(std::isnan(cpython_hypot(qnan, 1.0)));
    const double hz = cpython_hypot(-0.0, -0.0);
    CHECK(hz == 0.0 && !std::signbit(hz));
    CHECK(cpython_hypot(0x1p-1074, 0.0) == 0x1p-1074);
    CHECK(cpython_hypot(0x1p-1050, 0x1p-1050) == ref_cpython_vnorm2(0x1p-1050, 0x1p-1050));
    CHECK(cpython_hypot(0x1p+1023, 0x1p+1023) == std::sqrt(2.0) * 0x1p+1023);
    CHECK(std::isinf(cpython_hypot(0x1.8p+1023, 0x1.8p+1023)));
    CHECK(std::bit_cast<uint64_t>(cpython_hypot(0x1.5bfc6d19e19c8p-854, -0x1.57cddbb8543d7p-854)) ==
          0x0a9e92daf98bd1c1ULL);
    CHECK(std::bit_cast<uint64_t>(cpython_hypot(0x1.c0daac37a5c39p+86, 0x1.52fa971244850p+60)) ==
          0x455c0daac37a5c39ULL);
    CHECK(std::bit_cast<uint64_t>(cpython_hypot(0x1.5158105667dc1p-127, 0x1.25deee9d227a3p-153)) ==
          0x3805158105667dc2ULL);
    CHECK(std::bit_cast<uint64_t>(cpython_hypot(0x1.530fbfe5fbaf8p-174, 0x1.269e336ec8890p-200)) ==
          0x351530fbfe5fbaf8ULL);
    uint64_t hrng = 0x61b0c9e5ULL;
    for (uint32_t i = 0; i < 4096u; ++i) {
        const uint64_t m0 = (1023ULL << 52) | (splitmix64(hrng) & ((1ULL << 52) - 1ULL));
        const uint64_t m1 = (1023ULL << 52) | (splitmix64(hrng) & ((1ULL << 52) - 1ULL));
        const int      ex = static_cast<int>(i % 19u) * 105 - 980;
        const int      ey = ex - static_cast<int>((i % 4u == 0u) ? 26u : (i % 29u));
        const double   x  = std::ldexp(std::bit_cast<double>(m0), ex);
        const double   y  = std::ldexp(std::bit_cast<double>(m1), ey);
        const double   h1 = cpython_hypot(x, y), h2 = cpython_hypot(y, x);
        const double   hr = ref_cpython_vnorm2(x, y);
        CHECK(std::bit_cast<uint64_t>(h1) == std::bit_cast<uint64_t>(h2));
        CHECK(std::bit_cast<uint64_t>(h1) == std::bit_cast<uint64_t>(hr));
    }
}

consteval bool verify_bitword_union_and_intersect_constexpr() {
    uint64_t wa[2]{0x1ULL, 0x0ULL};
    uint64_t wb[2]{0x3ULL, 0x8000000000000000ULL};
    uint64_t wc[2]{0x2ULL, 0x8000000000000000ULL};
    bitword_view a{{wa, 2}, 128u};
    bitword_view b{{wb, 2}, 128u};
    bitword_view c{{wc, 2}, 128u};
    if (!a.union_with(b)) return false;
    if (a.union_with(b)) return false;
    if (!a.test(0u) || !a.test(1u) || !a.test(127u)) return false;
    if (!a.and_with(c)) return false;
    if (a.and_with(c)) return false;
    return !a.test(0u) && a.test(1u) && a.test(127u);
}
static_assert(verify_bitword_union_and_intersect_constexpr());

struct rc_sim_outcome {
    bool     negative_control_detected = false;
    uint32_t total_allocs              = 0;
};

void simulate_prim_rc_path(const prim_graph& g,
                           bool cond0,
                           int64_t trips,
                           bool allow_imbalance = false,
                           bool* out_imbalanced = nullptr) {
    std::vector<int32_t> obj_rc;
    auto alloc_obj = [&](int32_t init_rc) -> int32_t {
        obj_rc.push_back(init_rc);
        return static_cast<int32_t>(obj_rc.size() - 1u);
    };
    const int32_t anch_oid = alloc_obj(1);
    std::vector<int32_t> ssa_oid(g.nodes.size(), -1);
    std::vector<int64_t> ssa_i64(g.nodes.size(), 0);

    for (size_t i = 0; i < g.nodes.size(); i += 1u) {
        const auto& n = g.nodes[i];
        if (static_cast<prim_op>(n.op) == prim_op::constant &&
            static_cast<const_kind>(n.subop) == const_kind::literal &&
            n.lhs < g.consts.size()) {
            if (n.rep == val_rep::obj_ref) {
                ssa_oid[i] = g.consts[n.lhs].obj_ref == 0ULL ? -1 : anch_oid;
            } else {
                ssa_i64[i] = g.consts[n.lhs].i64;
            }
        }
    }

    const auto entry_p = g.blocks[0u].params.span();
    CHECK(entry_p.size() == 3u);
    ssa_i64[entry_p[0]] = cond0 ? 1 : 0;
    ssa_i64[entry_p[1]] = trips;
    ssa_oid[entry_p[2]] = anch_oid;

    bool bad_rc = false;
    uint32_t cur_bb = 0u;
    uint32_t steps = 0u;
    while (steps < 256u) {
        steps += 1u;
        CHECK(cur_bb < g.blocks.size());
        const auto& bb = g.blocks[cur_bb];
        CHECK(!bb.insts.empty());
        bool jumped = false;
        for (uint32_t id : bb.insts.span()) {
            const auto& n = g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            switch (op) {
                case prim_op::constant:
                    if (static_cast<const_kind>(n.subop) == const_kind::literal &&
                        n.lhs < g.consts.size()) {
                        if (n.rep == val_rep::obj_ref) {
                            ssa_oid[id] = g.consts[n.lhs].obj_ref == 0ULL ? -1 : anch_oid;
                        } else {
                            ssa_i64[id] = g.consts[n.lhs].i64;
                        }
                    }
                    break;
                case prim_op::unary:
                    if (static_cast<unary_kind>(n.subop) == unary_kind::bit_not) {
                        ssa_i64[id] = (ssa_i64[n.lhs] & 1) ^ 1;
                    }
                    break;
                case prim_op::binary:
                    ssa_i64[id] = ssa_i64[n.lhs] + ssa_i64[n.rhs];
                    break;
                case prim_op::compare:
                    ssa_i64[id] = (ssa_i64[n.lhs] < ssa_i64[n.rhs]) ? 1 : 0;
                    break;
                case prim_op::box:
                    ssa_oid[id] = alloc_obj(1);
                    break;
                case prim_op::borrow_pin:
                    if (n.rep == val_rep::obj_ref) ssa_oid[id] = ssa_oid[n.lhs];
                    else ssa_i64[id] = ssa_i64[n.lhs];
                    break;
                case prim_op::retain_ref: {
                    const int32_t oid = ssa_oid[n.lhs];
                    if (oid >= 0) {
                        if (obj_rc[static_cast<size_t>(oid)] <= 0) bad_rc = true;
                        else obj_rc[static_cast<size_t>(oid)] += 1;
                    }
                    ssa_oid[id] = oid;
                    break;
                }
                case prim_op::release_ref: {
                    const int32_t oid = ssa_oid[n.lhs];
                    if (oid >= 0) {
                        if (obj_rc[static_cast<size_t>(oid)] <= 0) bad_rc = true;
                        else obj_rc[static_cast<size_t>(oid)] -= 1;
                    }
                    break;
                }
                case prim_op::call_frame_pure: {
                    if ((n.policy & CALL_STEALS_ARG_REFS) != 0u) {
                        for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) {
                            const int32_t oid = ssa_oid[a];
                            if (oid >= 0) {
                                if (obj_rc[static_cast<size_t>(oid)] <= 0) bad_rc = true;
                                else obj_rc[static_cast<size_t>(oid)] -= 1;
                            }
                        }
                    }
                    break;
                }
                case prim_op::region_jump:
                case prim_op::region_branch: {
                    uint32_t target_bb = n.aux_id;
                    uint8_t arm = 0u;
                    if (op == prim_op::region_branch && (ssa_i64[n.lhs] & 1) == 0) {
                        target_bb = n.extra_u16;
                        arm = 1u;
                    }
                    const auto ea = bb.edge_args[arm].span();
                    if (target_bb == PRIM_RETURN_BB) {
                        for (uint32_t a : ea) {
                            if (g.nodes[a].rep == val_rep::obj_ref) {
                                const int32_t oid = ssa_oid[a];
                                if (oid >= 0) {
                                    if (obj_rc[static_cast<size_t>(oid)] <= 0) bad_rc = true;
                                    else obj_rc[static_cast<size_t>(oid)] -= 1;
                                }
                            }
                        }
                        if (obj_rc[static_cast<size_t>(anch_oid)] != 1) bad_rc = true;
                        for (size_t oi = 1u; oi < obj_rc.size(); oi += 1u) {
                            if (obj_rc[oi] != 0) bad_rc = true;
                        }
                        if (allow_imbalance) {
                            if (out_imbalanced != nullptr) *out_imbalanced = bad_rc;
                            return;
                        }
                        CHECK(!bad_rc);
                        return;
                    }
                    const auto sp = g.blocks[target_bb].params.span();
                    CHECK(ea.size() == sp.size());
                    std::vector<int32_t> next_oid(sp.size(), -1);
                    std::vector<int64_t> next_i64(sp.size(), 0);
                    for (size_t p = 0; p < sp.size(); p += 1u) {
                        next_oid[p] = ssa_oid[ea[p]];
                        next_i64[p] = ssa_i64[ea[p]];
                    }
                    for (size_t p = 0; p < sp.size(); p += 1u) {
                        ssa_oid[sp[p]] = next_oid[p];
                        ssa_i64[sp[p]] = next_i64[p];
                    }
                    cur_bb = target_bb;
                    jumped = true;
                    break;
                }
                default:
                    break;
            }
            if (jumped) break;
        }
        CHECK(jumped);
    }
    CHECK(false);
}

uint32_t test_materialize_ownership_e2e_10000() {
    uint32_t verified = 0u;
    uint32_t mutation_controls = 0u;

    for (uint64_t seed = 0; seed < 10000u; seed += 1u) {
        uint64_t rng = seed + 0x51a7e2eULL;
        auto pick = [&](uint32_t mod) -> uint32_t {
            return static_cast<uint32_t>(splitmix64(rng) % mod);
        };

        const bool dom_live_end = (pick(2u) == 1u);
        const bool pin_dom      = (pick(2u) == 1u);
        const bool steal_in_bb0 = (pick(3u) == 0u);
        const uint32_t steal_choice = pick(4u);
        const uint32_t e01_sel[2]  = {pick(4u), pick(4u)};
        const uint32_t e03_sel[2]  = {pick(4u), pick(4u)};
        const uint32_t back_sel[2] = {pick(6u), pick(6u)};
        const uint32_t e23_sel[2]  = {pick(6u), pick(6u)};
        const uint32_t ret_mode    = pick(3u);

        auto build_one = [&](prim_graph& g, bool swap_arms) -> compile_metrics {
            graph_builder b(g);
            auto add_param = [&](uint32_t bb_id, val_rep rep, borrow_kind bk) -> uint32_t {
                CHECK(g.ensure_block(bb_id));
                prim_node pn{};
                pn.op = static_cast<uint8_t>(prim_op::constant);
                pn.rep = rep;
                pn.subop = static_cast<uint8_t>(const_kind::block_param);
                pn.policy = static_cast<uint8_t>(bk) |
                    (rep == val_rep::obj_ref ? MEM_PROVEN_ATOMIC_LEAF : 0u);
                pn.aux_id = static_cast<uint16_t>(bb_id);
                pn.extra_u16 = static_cast<uint16_t>(g.blocks[bb_id].params.size);
                const uint32_t id = g.add_node(pn, {0u, 10});
                CHECK(g.blocks[bb_id].params.push(*g.arena, id));
                return id;
            };

            const val<bool>    p_c0{add_param(0u, val_rep::bool_, borrow_kind::none)};
            const val<int64_t> p_tr{add_param(0u, val_rep::i64, borrow_kind::none)};
            const val<obj_ref> p_an{add_param(0u, val_rep::obj_ref, borrow_kind::call_arg)};

            const val<obj_ref> lp0{add_param(1u, val_rep::obj_ref, borrow_kind::none)};
            const val<obj_ref> lp1{add_param(1u, val_rep::obj_ref, borrow_kind::none)};
            const val<int64_t> li{add_param(1u, val_rep::i64, borrow_kind::none)};

            CHECK(g.ensure_block(2u));
            const val<obj_ref> jp0{add_param(3u, val_rep::obj_ref, borrow_kind::none)};
            const val<obj_ref> jp1{add_param(3u, val_rep::obj_ref, borrow_kind::none)};

            b.set_block(0u);
            const auto v_null = b.constant<obj_ref>(obj_ref{0ULL}, borrow_kind::pinned_const);
            const auto c0     = b.constant<int64_t>(0);
            const auto c1     = b.constant<int64_t>(1);
            const auto v_dom0 = b.box<int64_t>(c0);
            const auto v_dom  = pin_dom
                ? b.borrow_pin(v_dom0, {}, borrow_subop::checked_local, borrow_kind::none)
                : v_dom0;
            const auto v_br   = b.box<int64_t>(c1);

            const val<obj_ref> pool0[4] = {v_null, p_an, v_dom, v_br};
            if (steal_in_bb0) {
                const val<any_rep> sarg[1] = {pool0[steal_choice]};
                const auto cid = b.call_frame_pure<int64_t>(0x1000ULL, pure_call_eff::pure_total,
                                                            sarg);
                g.nodes[cid.id].policy |= CALL_STEALS_ARG_REFS;
            }
            const val<any_rep> a01[3] = {pool0[e01_sel[0]], pool0[e01_sel[1]], c0};
            const val<any_rep> a03[2] = {pool0[e03_sel[0]], pool0[e03_sel[1]]};
            if (!swap_arms) {
                b.region_branch(p_c0, 1u, 3u, a01, a03);
            } else {
                const auto not_c0 = b.unary<bool>(unary_kind::bit_not, p_c0);
                b.region_branch(not_c0, 3u, 1u, a03, a01);
            }

            b.set_block(1u);
            const auto v_it  = b.box<int64_t>(li);
            const auto lp0_p = b.borrow_pin(lp0, {}, borrow_subop::checked_local,
                                            borrow_kind::none);
            const auto ni    = b.binary<int64_t>(binary_kind::add, li, c1);
            const auto more  = b.compare<int64_t>(cmp_pred::lt, ni, p_tr);
            const val<obj_ref> pool1[6] = {v_null, p_an, v_dom, lp0_p, lp1, v_it};
            const val<any_rep> aback[3] = {pool1[back_sel[0]], pool1[back_sel[1]], ni};
            if (!swap_arms) {
                b.region_branch(more, 1u, 2u, aback, {});
            } else {
                const auto done = b.unary<bool>(unary_kind::bit_not, more);
                b.region_branch(done, 2u, 1u, {}, aback);
            }

            b.set_block(2u);
            const val<any_rep> a23[2] = {pool1[e23_sel[0]], pool1[e23_sel[1]]};
            b.region_jump(3u, a23);

            b.set_block(3u);
            const auto jp0_p = b.borrow_pin(jp0, {}, borrow_subop::checked_local,
                                            borrow_kind::none);
            val<any_rep> rets[3] = {
                jp0_p,
                ret_mode == 1u ? jp0 : jp1,
                v_dom,
            };
            b.emit_return({rets, dom_live_end ? 3u : 2u});

            compile_metrics m{};
            CHECK(materialize_ownership(g, true, &m));
            CHECK(verify_graph(g, nullptr, true).ok());
            return m;
        };

        dct8::lexical_scope scope;
        v16::substrate::compile_arena arena(scope);
        prim_graph g_norm(arena, 0u);
        prim_graph g_swap(arena, 0u);
        const compile_metrics m_norm = build_one(g_norm, false);
        const compile_metrics m_swap = build_one(g_swap, true);
        CHECK(m_norm.rc_ops_survived == m_swap.rc_ops_survived);

        for (const prim_graph* gp : {&g_norm, &g_swap}) {
            simulate_prim_rc_path(*gp, false, 0);
            simulate_prim_rc_path(*gp, true, 1);
            simulate_prim_rc_path(*gp, true, 3);
        }

        // D20 negative control on first 128 seeds with emitted RC ops:
        // deleting any emitted release_ref or retain_ref must fail verify_graph or leak/UAF!
        if (mutation_controls < 128u) {
            prim_graph g_mut(arena, 0u);
            (void)build_one(g_mut, false);
            bool mutated = false;
            for (size_t bi = 0; bi < g_mut.blocks.size() && !mutated; bi += 1u) {
                auto& insts = g_mut.blocks[bi].insts;
                for (uint32_t k = 0; k < insts.size; k += 1u) {
                    const auto op = static_cast<prim_op>(g_mut.nodes[insts.data[k]].op);
                    if (op == prim_op::release_ref) {
                        insts.erase_at(k);
                        mutated = true;
                        break;
                    }
                }
            }
            if (mutated) {
                bool bad = !verify_graph(g_mut, nullptr, true).ok();
                for (int mode = 0; !bad && mode < 3; mode += 1) {
                    bool imb = false;
                    simulate_prim_rc_path(
                        g_mut, mode > 0, mode == 2 ? 3 : 1, true, &imb);
                    bad = bad || imb;
                }
                CHECK(bad);
                mutation_controls += 1u;
            }
        }
        verified += 1u;
    }
    CHECK(verified == 10000u && mutation_controls == 128u);
    return verified;
}

} // namespace

void test_tile_kernels_ieee754() {
    const double x = 1.0 + std::ldexp(1.0, -27);
    CHECK(x * x + (-1.0) != std::fma(x, x, -1.0));
    constexpr size_t       n = 19;
    std::array<double, 19> input{}, output{}, ones{};
    input.fill(x);
    ones.fill(x);
    const auto& kernels = v16::substrate::tile_kernels();
    kernels.scale_bias_f64(output.data(), input.data(), x, -1.0, n);
    const double expected = x * x + (-1.0);
    for (double value : output) CHECK(std::bit_cast<uint64_t>(value) == std::bit_cast<uint64_t>(expected));
    CHECK(std::bit_cast<uint64_t>(kernels.dot_f64(input.data(), ones.data(), n)) ==
          std::bit_cast<uint64_t>([&] { double s = 0; for (size_t i = 0; i < n; ++i) s += x * x; return s; }()));
}

int main() {
    test_tile_kernels_ieee754();
    const uint32_t n_subst = test_payload_subst_1951();
    const uint32_t n_loops = test_loop_demand_64();
    const uint32_t n_xfers = test_edge_transfers_175();
    const uint32_t n_seeds = test_cfg_conservation_10000();
    const uint32_t n_e2e   = test_materialize_ownership_e2e_10000();
    test_scalar_and_mixed_cmp_d20();
    std::printf(
        "test_prim_scalar_subst: subst=%u/1951 loops=%u/64 transfers=%u/175 seeds=%u/10000 "
        "e2e=%u/10000 ok\n",
        n_subst, n_loops, n_xfers, n_seeds, n_e2e);
    return 0;
}
