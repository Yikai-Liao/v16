// SPDX-License-Identifier: MIT
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>

#include <dct8/lexical_arena.hpp>

#include "substrate/prim/leanker_bridge.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/prim/stepper.hpp"

using namespace v16::prim;
namespace {
struct fixture {
    dct8::lexical_scope           scope;
    v16::substrate::compile_arena arena{scope};
    prim_graph                    graph{arena};
    graph_builder                 builder{graph};
    uint32_t                      entry_guard = 0, internal_guard = 0;
    explicit fixture(bool clobber = false) {
        builder.set_block(0);
        prim_node param{uint8_t(prim_op::constant), val_rep::u64, 1, 0, 0, 0, 0, 0};
        auto      x = val<uint64_t>{graph.add_node(param, {})};
        assert(graph.blocks[0].params.push(arena, x.id));
        auto ten    = builder.constant<uint64_t>(10);
        auto twenty = builder.constant<uint64_t>(20);
        auto first  = builder.compare(cmp_pred::ule, x, ten);
        entry_guard = uint32_t(graph.nodes.size());
        builder.guard_pred(first, 0);
        if (clobber) builder.safepoint_poll(0);
        auto second    = builder.compare(cmp_pred::ule, x, twenty);
        internal_guard = uint32_t(graph.nodes.size());
        builder.guard_pred(second, 0);
        const val<any_rep> returns[]{x};
        builder.emit_return(returns);
        cutpoint_desc cp{};
        cp.resume_prim_pc = 1;
        const slot_binding binding[]{{x.id, 0, val_rep::u64}};
        cp.slot_map_offset = encode_slot_map(graph, binding);
        cp.slot_count      = 1;
        assert(graph.cutpoints.push_back(cp));
    }
    compile_artifact artifact() const {
        const guard_request requests[]{
            {entry_guard, guard_kind::entry, false}, {internal_guard, guard_kind::internal, true}
        };
        return {graph, "test-build", "source", requests};
    }
};
std::string receipt(const compile_artifact& a, uint32_t id = 6) {
    return "{\"schema\":\"v16-primir-cfg\",\"artifact_hash\":\"" + a.artifact_hash()
           + "\",\"compiler_build_id\":\"test-build\",\"correspondence_tier\":"
             "\"native_compiler_artifact_bound\",\"claimset_verified\":true,"
             "\"elidable_internal_guard_ids\":["
           + std::to_string(id) + "],\"rejected_guards\":[],\"diagnostics\":[]}";
}
void replace(std::string& s, std::string_view from, std::string_view to) {
    auto pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
}
resume_result execute(fixture& f, uint64_t x, std::vector<uint32_t>* events = nullptr) {
    // Entry parameter slots are supplied through the cursor's existing scalar ABI.
    step_cursor cursor{};
    cursor.slots[0].u64 = x;
    resume_host host{};
    host.ctx = events;
    if (events)
        host.on_local_event = [](void* ctx, const local_event& ev, val_slot*, step_cursor*) -> int {
            static_cast<std::vector<uint32_t>*>(ctx)->push_back(ev.bc_offset);
            return 0;
        };
    host.on_return
        = [](
              void*, std::span<const val_slot> values, std::span<const val_rep>, uint64_t* out
          ) -> int {
        *out = values[0].u64;
        return 0;
    };
    auto result = resume_boxed(f.graph, cursor, f.graph.cutpoints[0], host);
    return result;
}
void test_guard_elision_local_events() {
    for (bool adjacent : {false, true}) {
        fixture  f;
        auto&    block        = f.graph.blocks[0];
        uint32_t second_guard = UINT32_MAX;
        if (adjacent) {
            --block.insts.size;
            second_guard = uint32_t(f.graph.nodes.size());
            f.builder.guard_pred(val<bool>{5}, 0);
            const val<any_rep> returns[]{val<uint64_t>{0}};
            f.builder.emit_return(returns);
        }
        const uint32_t next_id = block.insts.data[block.insts.size - 1];
        auto           event   = [&](uint32_t pc, uint32_t marker) {
            assert(f.graph.local_events.push_back(
                local_event{pc, 0, marker, 1, 0, local_op::store, LOCAL_EV_NONE}
            ));
            ++block.ev_end;
        };
        event(f.internal_guard, 10);
        event(f.internal_guard, 20);
        if (adjacent) event(second_guard, 30);
        event(next_id, 40);
        const std::vector<uint32_t> expected
            = adjacent ? std::vector<uint32_t>{10, 20, 30, 40} : std::vector<uint32_t>{10, 20, 40};
        std::vector<uint32_t> before, after;
        const auto            original = execute(f, 5, &before);
        assert(original.status == resume_status::returned && original.obj_ref == 5);
        assert(before == expected);
        std::vector<guard_request> requests{{f.internal_guard, guard_kind::internal, true}};
        if (adjacent) requests.push_back({second_guard, guard_kind::internal, true});
        compile_artifact artifact(f.graph, "test-build", "source", requests);
        auto             wire = receipt(artifact);
        if (adjacent) replace(wire, "[6]", "[6," + std::to_string(second_guard) + "]");
        const auto decision = validate_guard_receipt(artifact, wire);
        assert(decision.claimset_verified());
        const auto     event_count = f.graph.local_events.size();
        const uint32_t removed     = apply_verified_guard_elisions(f.graph, artifact, decision);
        assert(removed >= 1 && removed == (adjacent ? 2u : 1u));
        assert(f.graph.local_events.size() == event_count);
        for (const auto& ev : f.graph.local_events) assert(ev.at_prim_pc == next_id);
        const auto optimized = execute(f, 5, &after);
        assert(optimized.status == original.status && optimized.obj_ref == original.obj_ref);
        assert(after == before && after.size() == event_count);
    }
    {
        fixture f;
        assert(f.graph.local_events.push_back(
            local_event{
                f.internal_guard, f.internal_guard, 10, 1, 0, local_op::store, LOCAL_EV_NONE
            }
        ));
        f.graph.blocks[0].ev_end = 1;
        auto artifact            = f.artifact();
        auto decision            = validate_guard_receipt(artifact, receipt(artifact));
        assert(apply_verified_guard_elisions(f.graph, artifact, decision) == 0);
        assert(f.graph.local_events[0].at_prim_pc == f.internal_guard);
        assert(f.graph.blocks[0].insts.size == 7);
    }
    {
        fixture f;
        --f.graph.blocks[0].insts.size;
        auto artifact = f.artifact();
        auto decision = validate_guard_receipt(artifact, receipt(artifact));
        assert(apply_verified_guard_elisions(f.graph, artifact, decision) == 0);
        assert(f.graph.blocks[0].insts.data[5] == f.internal_guard);
    }
    {
        fixture f;
        f.builder.set_block(1);
        const val<any_rep> returns[]{val<uint64_t>{0}};
        f.builder.emit_return(returns);
        assert(f.graph.local_events.push_back(
            local_event{
                f.internal_guard, f.internal_guard, 99, 1, 0, local_op::store, LOCAL_EV_NONE
            }
        ));
        f.graph.blocks[1].ev_begin = 0;
        f.graph.blocks[1].ev_end = 1;
        auto artifact = f.artifact();
        auto decision = validate_guard_receipt(artifact, receipt(artifact));
        assert(apply_verified_guard_elisions(f.graph, artifact, decision) == 0);
        assert(f.graph.blocks[0].insts.size == 7);
        assert(f.graph.local_events[0].ssa_val_id == f.internal_guard);
    }
    std::puts("local-event continuation count/order and adjacent guard migration tests passed");
}
}   // namespace
int main() {
    test_guard_elision_local_events();
    fixture f;
    auto    a = f.artifact();
    assert(a.canonical_payload() == f.artifact().canonical_payload());
    assert(a.artifact_hash() == f.artifact().artifact_hash());
    assert(a.artifact_hash() == "6d6af6c9f5df8f9000a626c914de7209915135b2b89baf1244de67b66216c917");
    assert(!verify_guard_elisions(a, V16_LEANKER_MISSING_PATH).claimset_verified());
    if (!std::getenv("V16_LEANKER_FFI_LIB")) assert(!verify_guard_elisions(a).claimset_verified());
    fixture reordered;
    std::swap(reordered.graph.blocks[0].insts.data[0], reordered.graph.blocks[0].insts.data[1]);
    const auto ordered  = reordered.artifact();
    auto       expected = a.canonical_payload();
    replace(expected, "\"nodes\":[0,1,2,3,4,5,6,7]", "\"nodes\":[0,2,1,3,4,5,6,7]");
    assert(ordered.canonical_payload() == expected);
    const guard_request unrequested[]{{6, guard_kind::internal, false}};
    compile_artifact    no_request(f.graph, "test-build", "source", unrequested);
    assert(!validate_guard_receipt(no_request, receipt(no_request)).claimset_verified());
    bool invalid_entry = false;
    try {
        const guard_request entry[]{{4, guard_kind::entry, true}};
        compile_artifact    invalid(f.graph, "test-build", "source", entry);
    } catch (const std::invalid_argument&) { invalid_entry = true; }
    assert(invalid_entry);
    assert(!verify_guard_elisions(a, "absent-leanker-library").claimset_verified());
    assert(!verify_guard_elisions(a, V16_LEANKER_MOCK_PATH ".missing").claimset_verified());
    auto good = receipt(a);
    assert(validate_guard_receipt(a, good).claimset_verified());
    auto escaped = good;
    replace(escaped, "test-build", "test\\u002dbuild");
    assert(validate_guard_receipt(a, escaped).claimset_verified());
    auto invalid_utf8 = good;
    replace(invalid_utf8, "test-build", std::string(1, static_cast<char>(0xff)));
    assert(!validate_guard_receipt(a, invalid_utf8).claimset_verified());
    auto invalid_escape = good;
    replace(invalid_escape, "test-build", "test\\uD800build");
    assert(!validate_guard_receipt(a, invalid_escape).claimset_verified());
    const std::pair<std::string, std::string> tampering[]{
        {a.artifact_hash(), std::string(64, '0')},
        {"test-build", "other-build"},
        {"v16-primir-cfg", "wrong-schema"},
        {"native_compiler_artifact_bound", "caller_supplied"},
        {"true", "false"},
        {"\"diagnostics\":[]", "\"diagnostics\":[\"bad\"]"},
        {"\"elidable_internal_guard_ids\":[6]", "\"elidable_internal_guard_ids\":[6,4]"},
        {"\"elidable_internal_guard_ids\":[6]", "\"elidable_internal_guard_ids\":[99]"},
        {"\"elidable_internal_guard_ids\":[6]", "\"elidable_internal_guard_ids\":[6,6]"}
    };
    for (const auto& [from, to] : tampering) {
        auto bad = good;
        replace(bad, from, to);
        auto d = validate_guard_receipt(a, bad);
        assert(!d.claimset_verified() && d.elidable_internal_guard_ids().empty());
        assert(apply_verified_guard_elisions(f.graph, a, d) == 0);
    }
    for (auto bad : {"{", "{}", "null", "[]", "true", "{\"schema\":1}", "{\"a\":1,\"a\":2}"})
        assert(!validate_guard_receipt(a, bad).claimset_verified());
    assert(!validate_guard_receipt(a, good + " trailing").claimset_verified());
    auto d = verify_guard_elisions(a, V16_LEANKER_MOCK_PATH);
    assert(d.claimset_verified() && d.elidable_internal_guard_ids().size() == 1);
    std::vector<resume_result> before;
    for (uint64_t x = 0; x <= 21; ++x) before.push_back(execute(f, x));
    assert(apply_verified_guard_elisions(f.graph, a, d) == 1);
    for (uint64_t x = 0; x <= 21; ++x) {
        auto after = execute(f, x);
        assert(after.status == before[x].status && after.obj_ref == before[x].obj_ref);
        if (x <= 10)
            assert(after.status == resume_status::returned && after.obj_ref == x);
        else
            assert(after.status != resume_status::returned);
    }
    assert(f.graph.nodes[f.entry_guard].op == uint8_t(prim_op::guard_pred));
    assert(f.graph.blocks[0].insts.size == 6);
    assert(apply_verified_guard_elisions(f.graph, a, d) == 0);
    fixture anchored;
    auto    anchor_artifact                    = anchored.artifact();
    anchored.graph.cutpoints[0].resume_prim_pc = anchored.internal_guard;
    assert(
        apply_verified_guard_elisions(
            anchored.graph,
            anchor_artifact,
            validate_guard_receipt(anchor_artifact, receipt(anchor_artifact))
        )
        == 0
    );
    fixture changed;
    auto    original           = changed.artifact();
    changed.graph.nodes[1].lhs = 2;
    assert(
        apply_verified_guard_elisions(
            changed.graph, original, validate_guard_receipt(original, receipt(original))
        )
        == 0
    );
    {
        fixture cfg;
        cfg.graph.blocks[0].insts.size -= 1;
        cfg.builder.region_branch(val<bool>{3}, 2, 1);
        cfg.builder.set_block(2);
        cfg.builder.emit_return();
        cfg.builder.set_block(1);
        cfg.builder.emit_return();
        auto wire = cfg.artifact().canonical_payload();
        assert(wire.find("\"successors\":[2,1]") != std::string::npos);
        assert(wire.find("{\"id\":1,\"nodes\":[10]") < wire.find("{\"id\":2,\"nodes\":[9]"));
        assert(wire.find("{\"id\":9,\"op\"") < wire.find("{\"id\":10,\"op\""));
        assert(wire.find("\"args\":[0,2]") != std::string::npos);
    }
    std::puts("mock canonical/tamper/entry-injection/live-elision tests passed");
    if (const char* path = std::getenv("V16_LEANKER_FFI_LIB"); path && *path) {
        fixture live;
        auto    artifact = live.artifact();
        auto    decision = verify_guard_elisions(artifact, path);
        assert(decision.claimset_verified());
        assert(decision.elidable_internal_guard_ids().size() == 1);
        assert(apply_verified_guard_elisions(live.graph, artifact, decision) == 1);
        std::puts("real kernel dominated internal guard verified and elided");
        fixture clobbered(true);
        auto    negative = clobbered.artifact();
        auto    denied   = verify_guard_elisions(negative, path);
        assert(!denied.claimset_verified());
        assert(apply_verified_guard_elisions(clobbered.graph, negative, denied) == 0);
        std::puts("real kernel effect-clobbered internal guard rejected and retained");
    }
}
