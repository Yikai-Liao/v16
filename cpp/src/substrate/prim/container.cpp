// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

namespace v16::prim {

bool sroa_containers(prim_graph& opt_g, compile_metrics* metrics) noexcept {
    if (opt_g.oom()) return false;
    if (opt_g.virt_count == 0u) return true;
    auto* arena = opt_g.arena;

    const uint16_t vcount = opt_g.virt_count;
    const size_t ncount = opt_g.nodes.size();

    substrate::arena_vec<uint16_t> virt_of(*arena);
    substrate::arena_vec<uint16_t> field_cnt(*arena);
    substrate::arena_vec<uint32_t> init_arg_off(*arena);
    if (!virt_of.resize(ncount, UINT16_MAX) ||
        !field_cnt.resize(vcount, 0u) ||
        !init_arg_off.resize(vcount, 0u)) {
        return false;
    }

    uint16_t max_fields = 0u;
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::alloc_virt && n.rhs < vcount) {
                const auto vid = static_cast<uint16_t>(n.rhs);
                virt_of[id] = vid;
                field_cnt[vid] = n.extra_u16;
                init_arg_off[vid] = n.lhs;
                if (n.extra_u16 > max_fields) max_fields = n.extra_u16;
            } else if (op == prim_op::borrow_pin && n.lhs < ncount &&
                       virt_of[n.lhs] != UINT16_MAX) {
                virt_of[id] = virt_of[n.lhs];
            } else if (op == prim_op::select && n.lhs < ncount && n.rhs < ncount &&
                       virt_of[n.lhs] != UINT16_MAX && virt_of[n.lhs] == virt_of[n.rhs]) {
                virt_of[id] = virt_of[n.lhs];
            }
        }
    }

    substrate::arena_vec<uint32_t> repl(*arena);
    substrate::arena_vec<uint8_t> dead(*arena);
    if (!repl.resize(ncount, UINT32_MAX) || !dead.resize(ncount, 0u)) return false;
    auto resolve = [&](uint32_t id) noexcept -> uint32_t {
        uint32_t cur = id;
        while (cur < repl.size() && repl[cur] != UINT32_MAX) {
            cur = repl[cur];
        }
        return cur;
    };

    const size_t stride = max_fields > 0u ? max_fields : 1u;
    substrate::arena_vec<uint32_t> cur_fields(*arena);
    substrate::arena_vec<uint32_t> committed_handle(*arena);
    if (!cur_fields.resize(static_cast<size_t>(vcount) * stride, UINT32_MAX) ||
        !committed_handle.resize(vcount, UINT32_MAX)) {
        return false;
    }

    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        if (opt_g.blocks[b].in_edges.size > 1u) {
            for (size_t k = 0; k < cur_fields.size(); k += 1u) cur_fields[k] = UINT32_MAX;
            for (size_t k = 0; k < committed_handle.size(); k += 1u) {
                committed_handle[k] = UINT32_MAX;
            }
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::alloc_virt && n.rhs < vcount) {
                const auto vid = static_cast<uint16_t>(n.rhs);
                const auto args = opt_g.node_args(n.lhs, n.extra_u16);
                for (uint16_t f = 0; f < args.size(); f += 1u) {
                    cur_fields[static_cast<size_t>(vid) * stride + f] = resolve(args[f]);
                }
                committed_handle[vid] = UINT32_MAX;
            } else if (op == prim_op::store_field && n.lhs < ncount &&
                       virt_of[n.lhs] != UINT16_MAX) {
                const uint16_t vid = virt_of[n.lhs];
                const uint32_t val_id = (n.extra_u16 == 0u)
                    ? resolve(n.rhs)
                    : resolve(opt_g.node_args(n.rhs, n.extra_u16)[0]);
                if (n.aux_id < field_cnt[vid]) {
                    cur_fields[static_cast<size_t>(vid) * stride + n.aux_id] = val_id;
                }
                committed_handle[vid] = UINT32_MAX;
            } else if (op == prim_op::load_field && n.lhs < ncount &&
                       virt_of[n.lhs] != UINT16_MAX) {
                const uint16_t vid = virt_of[n.lhs];
                if (n.aux_id < field_cnt[vid]) {
                    const uint32_t fval = cur_fields[static_cast<size_t>(vid) * stride + n.aux_id];
                    if (fval != UINT32_MAX && fval < ncount && opt_g.nodes[fval].rep == n.rep) {
                        repl[id] = fval;
                        dead[id] = 1u;
                    }
                }
            } else if (op == prim_op::commit_virt && n.lhs < ncount &&
                       virt_of[n.lhs] != UINT16_MAX) {
                const uint16_t vid = virt_of[n.lhs];
                if (committed_handle[vid] != UINT32_MAX) {
                    repl[id] = committed_handle[vid];
                    dead[id] = 1u;
                } else {
                    committed_handle[vid] = id;
                }
            }
        }
    }

    // Rewrite forwarded virtual field loads and deduplicated commit_virt handles.
    auto remap = [&](uint32_t& v) noexcept { v = resolve(v); };
    for (size_t k = 0; k < opt_g.arg_pool.size(); k += 1u) remap(opt_g.arg_pool[k]);
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        for (uint8_t arm = 0; arm < 2u; arm += 1u) {
            auto& ea = opt_g.blocks[b].edge_args[arm];
            for (uint32_t k = 0; k < ea.size; k += 1u) remap(ea.data[k]);
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (dead[id] != 0u) continue;
            auto& n = opt_g.nodes[id];
            switch (static_cast<prim_op>(n.op)) {
                case prim_op::unary:
                case prim_op::cast:
                case prim_op::unbox:
                case prim_op::box:
                case prim_op::guard_pred:
                case prim_op::guard_epoch:
                case prim_op::commit_virt:
                case prim_op::retain_ref:
                case prim_op::release_ref:
                case prim_op::critical_exit:
                case prim_op::region_branch:
                case prim_op::span_acquire:
                case prim_op::span_release:
                case prim_op::store_indexed:
                    remap(n.lhs);
                    break;
                case prim_op::binary:
                case prim_op::divmod_floor:
                case prim_op::compare:
                case prim_op::load_field:
                case prim_op::borrow_pin:
                case prim_op::critical_enter:
                    remap(n.lhs);
                    remap(n.rhs);
                    break;
                case prim_op::select: {
                    uint32_t c = unpack_node_aux_u32(n);
                    remap(c);
                    pack_node_aux_u32(n, c);
                    remap(n.lhs);
                    remap(n.rhs);
                    break;
                }
                case prim_op::store_field:
                case prim_op::load_indexed:
                    remap(n.lhs);
                    if (n.extra_u16 == 0u) remap(n.rhs);
                    break;
                case prim_op::stream_kernel:
                    remap(n.rhs);
                    break;
                default:
                    break;
            }
        }
    }

    // Determine which virtual objects still escape after field forwarding.
    substrate::arena_vec<uint8_t> escaped(*arena);
    if (!escaped.resize(vcount, 0u)) return false;
    auto mark_esc = [&](uint32_t id) noexcept {
        if (id < ncount && virt_of[id] != UINT16_MAX) escaped[virt_of[id]] = 1u;
    };

    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        for (uint8_t arm = 0; arm < 2u; arm += 1u) {
            for (uint32_t a : opt_g.blocks[b].edge_args[arm].span()) mark_esc(a);
        }
        for (uint32_t id : opt_g.blocks[b].insts.span()) {
            if (dead[id] != 0u) continue;
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::alloc_virt || op == prim_op::borrow_pin) continue;
            if (op == prim_op::store_field) {
                const uint32_t val_id = (n.extra_u16 == 0u)
                    ? n.rhs
                    : opt_g.node_args(n.rhs, n.extra_u16)[0];
                mark_esc(val_id);
                continue;
            }
            if (op == prim_op::load_field) {
                mark_esc(n.lhs);
                continue;
            }
            if (op == prim_op::commit_virt) {
                mark_esc(n.lhs);
                for (uint32_t f : opt_g.node_args(n.rhs, n.extra_u16)) mark_esc(f);
                if (metrics != nullptr) {
                    metrics->virt_commits_emitted = static_cast<uint16_t>(
                        metrics->virt_commits_emitted + 1u);
                }
                continue;
            }
            if (op == prim_op::call_direct || op == prim_op::call_frame_pure) {
                for (uint32_t a : opt_g.node_args(n.rhs, n.extra_u16)) mark_esc(a);
                continue;
            }
            if (op == prim_op::store_indexed) {
                mark_esc(n.lhs);
                for (uint32_t a : opt_g.node_args(n.rhs, n.extra_u16)) mark_esc(a);
                continue;
            }
            switch (op) {
                case prim_op::constant:
                case prim_op::depend_watch:
                case prim_op::safepoint_poll:
                case prim_op::deopt_continue:
                case prim_op::region_jump:
                    break;
                case prim_op::unary:
                case prim_op::cast:
                case prim_op::unbox:
                case prim_op::box:
                case prim_op::guard_pred:
                case prim_op::guard_epoch:
                case prim_op::retain_ref:
                case prim_op::release_ref:
                case prim_op::critical_exit:
                case prim_op::region_branch:
                case prim_op::span_acquire:
                case prim_op::span_release:
                    mark_esc(n.lhs);
                    break;
                case prim_op::binary:
                case prim_op::divmod_floor:
                case prim_op::compare:
                case prim_op::critical_enter:
                    mark_esc(n.lhs);
                    mark_esc(n.rhs);
                    break;
                case prim_op::select:
                    mark_esc(unpack_node_aux_u32(n));
                    mark_esc(n.lhs);
                    mark_esc(n.rhs);
                    break;
                case prim_op::load_indexed:
                    mark_esc(n.lhs);
                    if (n.extra_u16 == 0u) {
                        mark_esc(n.rhs);
                    } else {
                        for (uint32_t a : opt_g.node_args(n.rhs, n.extra_u16)) mark_esc(a);
                    }
                    break;
                case prim_op::stream_kernel:
                    for (uint32_t a : opt_g.node_args(n.lhs, n.extra_u16)) mark_esc(a);
                    mark_esc(n.rhs);
                    break;
                default:
                    break;
            }
        }
    }
    for (const auto& cp : opt_g.cutpoints) {
        for (uint16_t k = 0; k < cp.virt_obj_count && cp.virt_plans != nullptr; k += 1u) {
            if (cp.virt_plans[k].virt_obj_id < vcount) {
                escaped[cp.virt_plans[k].virt_obj_id] = 1u;
            }
        }
        if (cp.slot_count > 0u) {
            auto tmp = arena->alloc_array<slot_binding>(cp.slot_count);
            if (!tmp.empty() &&
                decode_slot_map(
                    {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                    cp.slot_map_offset,
                    cp.slot_count,
                    tmp)) {
                for (const auto& sb : tmp) mark_esc(sb.ssa_val_id);
            }
        }
    }

    for (uint16_t v = 0; v < vcount; v += 1u) {
        if (escaped[v] == 0u && metrics != nullptr) {
            metrics->virt_allocs_elided = static_cast<uint16_t>(
                metrics->virt_allocs_elided + 1u);
        }
    }

    size_t surviving = 0;
    for (size_t b = 0; b < opt_g.blocks.size(); b += 1u) {
        auto& insts = opt_g.blocks[b].insts;
        uint32_t w = 0u;
        for (uint32_t r = 0u; r < insts.size; r += 1u) {
            const uint32_t id = insts.data[r];
            if (dead[id] != 0u) continue;
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if ((op == prim_op::alloc_virt || op == prim_op::borrow_pin) &&
                virt_of[id] != UINT16_MAX && escaped[virt_of[id]] == 0u) {
                continue;
            }
            if (op == prim_op::store_field && n.lhs < ncount &&
                virt_of[n.lhs] != UINT16_MAX && escaped[virt_of[n.lhs]] == 0u) {
                continue;
            }
            insts.data[w] = id;
            w += 1u;
        }
        insts.size = w;
        surviving += w;
    }
    if (metrics != nullptr) {
        metrics->prim_nodes_final = static_cast<uint16_t>(
            surviving > UINT16_MAX ? UINT16_MAX : surviving);
    }
    return !opt_g.oom();
}

} // namespace v16::prim
