// SPDX-License-Identifier: MIT
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/stepper.hpp"

namespace v16::prim {

namespace {

inline constexpr uint32_t K_LOOKUP_ACTIVE = UINT32_MAX - 1u;

[[nodiscard]] uint32_t append_val_span(prim_graph& g,
                                       std::span<const val<any_rep>> vals) noexcept {
    if (vals.empty()) return 0u;
    uint32_t stack_ids[32];
    if (vals.size() <= 32u) {
        for (size_t i = 0; i < vals.size(); i += 1u) {
            stack_ids[i] = vals[i].id;
        }
        return g.append_args({stack_ids, vals.size()});
    }
    if (g.oom()) return 0u;
    auto tmp = g.arena->alloc_array<uint32_t>(vals.size());
    if (tmp.empty()) return 0u;
    for (size_t i = 0; i < vals.size(); i += 1u) {
        tmp[i] = vals[i].id;
    }
    return g.append_args(tmp);
}

[[nodiscard]] int32_t find_param_index(const prim_block& bb, uint32_t param_id) noexcept {
    for (uint32_t i = 0; i < bb.params.size; i += 1u) {
        if (bb.params.data[i] == param_id) return static_cast<int32_t>(i);
    }
    return -1;
}

} // namespace

val<obj_ref> graph_builder::alloc_virt(uint16_t shape_id,
                                       std::span<const val<any_rep>> slots) noexcept {
    if (slots.size() > UINT16_MAX || graph_->virt_count == UINT16_MAX) {
        graph_->arena->mark_oom();
        return {};
    }
    const uint32_t start = append_val_span(*graph_, slots);
    const uint16_t vid = graph_->virt_count;
    graph_->virt_count = static_cast<uint16_t>(vid + 1u);
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::alloc_virt);
    n.rep = val_rep::obj_ref;
    n.aux_id = shape_id;
    n.extra_u16 = static_cast<uint16_t>(slots.size());
    n.lhs = start;
    n.rhs = vid;
    return {graph_->emit_inst(active_bb_, n, loc_)};
}

val<obj_ref> graph_builder::commit_virt(val<obj_ref> vref,
                                        uint16_t ctor_id,
                                        std::span<const val<any_rep>> fields) noexcept {
    if (fields.size() > UINT16_MAX) {
        graph_->arena->mark_oom();
        return {};
    }
    const uint32_t start = append_val_span(*graph_, fields);
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::commit_virt);
    n.rep = val_rep::obj_ref;
    n.aux_id = ctor_id;
    n.extra_u16 = static_cast<uint16_t>(fields.size());
    n.lhs = vref.id;
    n.rhs = start;
    return {graph_->emit_inst(active_bb_, n, loc_)};
}

void graph_builder::region_branch(val<bool> cond,
                                  uint32_t t_bb,
                                  uint32_t f_bb,
                                  std::span<const val<any_rep>> t_args,
                                  std::span<const val<any_rep>> f_args) noexcept {
    if (!graph_->ensure_block(active_bb_) ||
        !graph_->ensure_block(t_bb) ||
        !graph_->ensure_block(f_bb)) {
        return;
    }
    auto* arena = graph_->arena;
    for (const auto& a : t_args) {
        (void)graph_->blocks[active_bb_].edge_args[0].push(*arena, a.id);
    }
    for (const auto& a : f_args) {
        (void)graph_->blocks[active_bb_].edge_args[1].push(*arena, a.id);
    }
    const uint32_t t_need = graph_->blocks[t_bb].params.size;
    while (graph_->blocks[active_bb_].edge_args[0].size < t_need) {
        if (!graph_->blocks[active_bb_].edge_args[0].push(*arena, UINT32_MAX)) break;
    }
    const uint32_t f_need = graph_->blocks[f_bb].params.size;
    while (graph_->blocks[active_bb_].edge_args[1].size < f_need) {
        if (!graph_->blocks[active_bb_].edge_args[1].push(*arena, UINT32_MAX)) break;
    }
    (void)graph_->blocks[t_bb].in_edges.push(*arena, cfg_edge{active_bb_, 0u});
    (void)graph_->blocks[f_bb].in_edges.push(*arena, cfg_edge{active_bb_, 1u});

    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::region_branch);
    n.rep = val_rep::void_;
    n.aux_id = static_cast<uint16_t>(t_bb);
    n.extra_u16 = static_cast<uint16_t>(f_bb);
    n.lhs = cond.id;
    n.rhs = active_bb_;
    (void)graph_->emit_inst(active_bb_, n, loc_);
}

void graph_builder::region_jump(uint32_t target_bb,
                                std::span<const val<any_rep>> args) noexcept {
    if (!graph_->ensure_block(active_bb_)) return;
    auto* arena = graph_->arena;
    for (const auto& a : args) {
        (void)graph_->blocks[active_bb_].edge_args[0].push(*arena, a.id);
    }
    if (target_bb != PRIM_RETURN_BB) {
        if (!graph_->ensure_block(target_bb)) return;
        const uint32_t need = graph_->blocks[target_bb].params.size;
        while (graph_->blocks[active_bb_].edge_args[0].size < need) {
            if (!graph_->blocks[active_bb_].edge_args[0].push(*arena, UINT32_MAX)) break;
        }
        (void)graph_->blocks[target_bb].in_edges.push(*arena, cfg_edge{active_bb_, 0u});
    }
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::region_jump);
    n.rep = val_rep::void_;
    n.aux_id = static_cast<uint16_t>(target_bb);
    n.extra_u16 = static_cast<uint16_t>(graph_->blocks[active_bb_].edge_args[0].size);
    n.rhs = active_bb_;
    (void)graph_->emit_inst(active_bb_, n, loc_);
}

uint32_t graph_builder::emit_call_raw(prim_op op,
                                      val_rep rep,
                                      uint8_t subop,
                                      uint32_t target_or_const,
                                      std::span<const val<any_rep>> args,
                                      uint16_t cp_id) noexcept {
    if (args.size() > UINT16_MAX) {
        graph_->arena->mark_oom();
        return UINT32_MAX;
    }
    const uint32_t start = append_val_span(*graph_, args);
    prim_node n{};
    n.op = static_cast<uint8_t>(op);
    n.rep = rep;
    n.subop = subop;
    n.aux_id = cp_id;
    n.extra_u16 = static_cast<uint16_t>(args.size());
    n.lhs = target_or_const;
    n.rhs = start;
    return graph_->emit_inst(active_bb_, n, loc_);
}

uint32_t graph_builder::emit_stream_raw(val_rep rep,
                                        uint16_t dag_id,
                                        std::span<const val<any_rep>> ins,
                                        uint32_t out_id) noexcept {
    if (ins.size() > UINT16_MAX) {
        graph_->arena->mark_oom();
        return UINT32_MAX;
    }
    const uint32_t start = append_val_span(*graph_, ins);
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::stream_kernel);
    n.rep = rep;
    n.aux_id = dag_id;
    n.extra_u16 = static_cast<uint16_t>(ins.size());
    n.lhs = start;
    n.rhs = out_id;
    return graph_->emit_inst(active_bb_, n, loc_);
}

slot_ssa_builder::slot_ssa_builder(prim_graph& graph,
                                   uint16_t local_count,
                                   uint16_t eval_cap) noexcept
    : graph_(&graph),
      builder_(graph),
      local_count_(local_count),
      eval_cap_(eval_cap),
      total_slots_(static_cast<uint32_t>(local_count) + static_cast<uint32_t>(eval_cap)),
      defs_(*graph.arena),
      incomplete_(*graph.arena),
      eval_depth_(*graph.arena),
      eval_seeded_(*graph.arena),
      alias_next_(*graph.arena),
      alias_retired_(*graph.arena) {
    for (uint32_t& id : unbound_ids_) id = UINT32_MAX;
    graph_->local_count = local_count;
    if (ensure_block_state(0u)) {
        graph_->blocks[0u].flags |= PRIM_BB_SEALED;
        eval_seeded_[0u] = 1u;
    }
}

bool slot_ssa_builder::ensure_block_state(uint32_t bb_id) noexcept {
    if (!graph_->ensure_block(bb_id)) return false;
    if (bb_id < tracked_blocks_) return true;
    const uint32_t next_blocks = bb_id + 1u;
    const size_t next_defs = static_cast<size_t>(next_blocks) * total_slots_;
    if (total_slots_ > 0u && !defs_.resize(next_defs, UINT32_MAX)) return false;
    if (!eval_depth_.resize(next_blocks, 0u)) return false;
    if (!eval_seeded_.resize(next_blocks, 0u)) return false;
    tracked_blocks_ = next_blocks;
    return true;
}

uint32_t slot_ssa_builder::resolve_alias(uint32_t id) const noexcept {
    uint32_t cur = id;
    while (cur < alias_next_.size() && alias_next_[cur] != cur) {
        cur = alias_next_[cur];
    }
    return cur;
}

bool slot_ssa_builder::record_alias(uint32_t old_id, uint32_t new_id) noexcept {
    const uint32_t src = resolve_alias(old_id);
    const uint32_t dst = resolve_alias(new_id);
    if (src == dst || src == UINT32_MAX || dst == UINT32_MAX) return true;
    const uint32_t need = (src > dst ? src : dst) + 1u;
    while (alias_next_.size() < need) {
        const auto cur = static_cast<uint32_t>(alias_next_.size());
        if (!alias_next_.push_back(cur)) return false;
    }
    alias_next_[src] = dst;
    return alias_retired_.push_back(src);
}

uint32_t slot_ssa_builder::unbound_sentinel(val_rep rep) noexcept {
    const auto ridx = static_cast<uint8_t>(rep);
    if (ridx < V16_REP_COUNT && unbound_ids_[ridx] != UINT32_MAX) {
        return unbound_ids_[ridx];
    }
    val_slot zero_slot{};
    const uint32_t cidx = graph_->intern_const(zero_slot, rep);
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::constant);
    n.rep = rep;
    n.subop = static_cast<uint8_t>(const_kind::unbound);
    n.lhs = cidx;
    const uint32_t id = graph_->insert_before_term(0u, n, {0u, V16_NO_LINE});
    if (ridx < V16_REP_COUNT) unbound_ids_[ridx] = id;
    return id;
}

uint32_t slot_ssa_builder::make_block_param(uint32_t bb_id,
                                            val_rep rep,
                                            borrow_kind bk) noexcept {
    if (!ensure_block_state(bb_id)) return UINT32_MAX;
    const auto idx = static_cast<uint16_t>(graph_->blocks[bb_id].params.size);
    prim_node n{};
    n.op = static_cast<uint8_t>(prim_op::constant);
    n.rep = rep;
    n.subop = static_cast<uint8_t>(const_kind::block_param);
    n.policy = static_cast<uint8_t>(bk);
    n.aux_id = static_cast<uint16_t>(bb_id);
    n.extra_u16 = idx;
    const uint32_t id = graph_->add_node(n, builder_.loc());
    if (id == UINT32_MAX) return UINT32_MAX;
    auto& bb = graph_->blocks[bb_id];
    if (!bb.params.push(*graph_->arena, id)) return UINT32_MAX;
    for (uint32_t e = 0; e < bb.in_edges.size; e += 1u) {
        const cfg_edge edge = bb.in_edges.data[e];
        if (!graph_->blocks[edge.pred_bb].edge_args[edge.branch_arm].push(
                *graph_->arena, UINT32_MAX)) {
            return UINT32_MAX;
        }
    }
    return id;
}

uint32_t slot_ssa_builder::coerce_edge_val(uint32_t succ_bb,
                                           uint32_t in_edge_idx,
                                           uint32_t val_id,
                                           val_rep target_rep) noexcept {
    const uint32_t resolved = resolve_alias(val_id);
    if (resolved == UINT32_MAX) return UINT32_MAX;
    if (resolved >= graph_->nodes.size() || succ_bb >= graph_->blocks.size() ||
        in_edge_idx >= graph_->blocks[succ_bb].in_edges.size) {
        return resolved;
    }
    const auto& rn = graph_->nodes[resolved];
    if (static_cast<prim_op>(rn.op) == prim_op::constant &&
        static_cast<const_kind>(rn.subop) == const_kind::unbound) {
        return rn.rep == target_rep ? resolved : unbound_sentinel(target_rep);
    }
    const val_rep src_rep = rn.rep;
    if (src_rep == target_rep) return resolved;
    if (target_rep == val_rep::obj_ref &&
        (is_scalar_rep(src_rep) || src_rep == val_rep::exact_acc)) {
        const cfg_edge edge = graph_->blocks[succ_bb].in_edges.data[in_edge_idx];
        const uint32_t emit_bb =
            graph_->split_branch_edge(edge.pred_bb, edge.branch_arm, succ_bb);
        if (emit_bb == UINT32_MAX || !ensure_block_state(emit_bb)) return UINT32_MAX;
        if (emit_bb != edge.pred_bb) {
            const size_t dst_off = static_cast<size_t>(emit_bb) * total_slots_;
            const size_t src_off = static_cast<size_t>(edge.pred_bb) * total_slots_;
            for (uint32_t s = 0; s < total_slots_; s += 1u) {
                const uint32_t dv = defs_[src_off + s];
                defs_[dst_off + s] = (dv == K_LOOKUP_ACTIVE) ? UINT32_MAX : dv;
            }
            eval_depth_[emit_bb] = eval_depth_[edge.pred_bb];
            eval_seeded_[emit_bb] = eval_seeded_[edge.pred_bb];
        }
        prim_node box_node{};
        box_node.op = static_cast<uint8_t>(prim_op::box);
        box_node.rep = val_rep::obj_ref;
        box_node.policy = static_cast<uint8_t>(src_rep);
        box_node.lhs = resolved;
        return graph_->insert_before_term(emit_bb, box_node, graph_->locs[resolved]);
    }
    return resolved;
}

val<any_rep> slot_ssa_builder::bind_entry_param(uint16_t slot_idx,
                                                val_rep rep,
                                                borrow_kind bk) noexcept {
    if (slot_idx >= local_count_ || !ensure_block_state(0u)) return {};
    const uint32_t id = make_block_param(0u, rep, bk);
    if (id != UINT32_MAX) {
        defs_[slot_idx] = id;
    }
    return {id};
}

void slot_ssa_builder::set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept {
    builder_.set_loc(bc_offset, py_lineno);
}

void slot_ssa_builder::set_entry_eval_depth(uint32_t bb_id, uint16_t depth) noexcept {
    if (!ensure_block_state(bb_id)) return;
    if (depth > eval_cap_) {
        graph_->arena->mark_oom();
        return;
    }
    if (eval_seeded_[bb_id] != 0u && eval_depth_[bb_id] != depth) {
        stack_mismatch_ = true;
        return;
    }
    eval_depth_[bb_id] = depth;
    eval_seeded_[bb_id] = 1u;
}

void slot_ssa_builder::begin_block(uint32_t bb_id) noexcept {
    if (!ensure_block_state(bb_id)) return;
    builder_.set_block(bb_id);
    auto& bb = graph_->blocks[bb_id];
    if (bb.insts.empty() && bb.ev_begin == 0u && bb.ev_end == 0u) {
        const auto cur_ev = static_cast<uint32_t>(graph_->local_events.size());
        bb.ev_begin = cur_ev;
        bb.ev_end = cur_ev;
    }
}

void slot_ssa_builder::seal_block(uint32_t bb_id) noexcept {
    if (!ensure_block_state(bb_id)) return;
    if ((graph_->blocks[bb_id].flags & PRIM_BB_SEALED) != 0u) return;
    graph_->blocks[bb_id].flags |= PRIM_BB_SEALED;
    if (graph_->blocks[bb_id].in_edges.size > 1u) {
        for (uint32_t e = 0; e < graph_->blocks[bb_id].in_edges.size; e += 1u) {
            if (graph_->blocks[bb_id].in_edges.data[e].pred_bb >= bb_id) {
                graph_->blocks[bb_id].flags |= PRIM_BB_LOOP_HDR;
                break;
            }
        }
    }
    const size_t inc_n = incomplete_.size();
    for (size_t i = 0; i < inc_n; i += 1u) {
        const incomplete_param item = incomplete_[i];
        if (item.bb_id == bb_id) {
            (void)fill_param_operands(bb_id, item.slot_idx, item.param_id);
        }
    }
}

uint32_t slot_ssa_builder::lookup_slot(uint32_t bb_id,
                                       uint16_t slot_idx,
                                       val_rep rep) noexcept {
    if (!ensure_block_state(bb_id) || slot_idx >= total_slots_) return UINT32_MAX;
    const size_t cell = static_cast<size_t>(bb_id) * total_slots_ + slot_idx;
    if (defs_[cell] == K_LOOKUP_ACTIVE) return unbound_sentinel(rep);
    if (defs_[cell] != UINT32_MAX) {
        return resolve_alias(defs_[cell]);
    }
    return lookup_via_preds(bb_id, slot_idx, rep);
}

uint32_t slot_ssa_builder::lookup_via_preds(uint32_t bb_id,
                                            uint16_t slot_idx,
                                            val_rep rep) noexcept {
    const size_t cell = static_cast<size_t>(bb_id) * total_slots_ + slot_idx;
    if ((graph_->blocks[bb_id].flags & PRIM_BB_SEALED) == 0u) {
        const uint32_t p = make_block_param(bb_id, rep);
        if (p == UINT32_MAX) return UINT32_MAX;
        (void)incomplete_.push_back({bb_id, slot_idx, 0u, p});
        defs_[cell] = p;
        return p;
    }
    const uint32_t edge_cnt = graph_->blocks[bb_id].in_edges.size;
    if (edge_cnt == 0u) {
        const uint32_t sentinel = unbound_sentinel(rep);
        defs_[cell] = sentinel;
        return sentinel;
    }
    if (edge_cnt == 1u) {
        defs_[cell] = K_LOOKUP_ACTIVE;
        const uint32_t pred = graph_->blocks[bb_id].in_edges.data[0].pred_bb;
        const uint32_t raw = lookup_slot(pred, slot_idx, rep);
        if (raw == UINT32_MAX) {
            defs_[cell] = UINT32_MAX;
            return UINT32_MAX;
        }
        const uint32_t v = coerce_edge_val(bb_id, 0u, raw, rep);
        defs_[cell] = v;
        return v;
    }
    const uint32_t p = make_block_param(bb_id, rep);
    if (p == UINT32_MAX) return UINT32_MAX;
    defs_[cell] = p;
    return fill_param_operands(bb_id, slot_idx, p);
}

uint32_t slot_ssa_builder::fill_param_operands(uint32_t bb_id,
                                               uint16_t slot_idx,
                                               uint32_t param_id) noexcept {
    if (param_id >= graph_->nodes.size()) return param_id;
    const val_rep rep = graph_->nodes[param_id].rep;
    const uint32_t edge_cnt = graph_->blocks[bb_id].in_edges.size;
    for (uint32_t e = 0; e < edge_cnt; e += 1u) {
        const uint32_t pred = graph_->blocks[bb_id].in_edges.data[e].pred_bb;
        const uint32_t raw = lookup_slot(pred, slot_idx, rep);
        if (raw == UINT32_MAX) return UINT32_MAX;
        const uint32_t arg_id = coerce_edge_val(bb_id, e, raw, rep);
        if (arg_id == UINT32_MAX) return UINT32_MAX;
        const cfg_edge cur_edge = graph_->blocks[bb_id].in_edges.data[e];
        const int32_t pidx = find_param_index(graph_->blocks[bb_id], param_id);
        auto& eargs = graph_->blocks[cur_edge.pred_bb].edge_args[cur_edge.branch_arm];
        if (pidx >= 0 && static_cast<uint32_t>(pidx) < eargs.size) {
            eargs.data[pidx] = arg_id;
        }
    }
    return try_remove_trivial_param(bb_id, param_id);
}

uint32_t slot_ssa_builder::try_remove_trivial_param(uint32_t bb_id,
                                                    uint32_t param_id) noexcept {
    struct cand_item {
        uint32_t bb;
        uint32_t pid;
    };
    substrate::arena_vec<cand_item> worklist(*graph_->arena);
    (void)worklist.push_back({bb_id, param_id});
    uint32_t primary_result = param_id;

    size_t head = 0;
    while (head < worklist.size()) {
        const cand_item cur = worklist[head];
        head += 1u;
        auto& bb = graph_->blocks[cur.bb];
        if ((bb.flags & PRIM_BB_SEALED) == 0u) continue;
        const int32_t pidx = find_param_index(bb, cur.pid);
        if (pidx < 0) continue;

        uint32_t same = UINT32_MAX;
        bool non_trivial = false;
        for (uint32_t e = 0; e < bb.in_edges.size; e += 1u) {
            const cfg_edge edge = bb.in_edges.data[e];
            const auto& eargs = graph_->blocks[edge.pred_bb].edge_args[edge.branch_arm];
            if (static_cast<uint32_t>(pidx) >= eargs.size ||
                eargs.data[pidx] == UINT32_MAX) {
                non_trivial = true;
                break;
            }
            const uint32_t op = resolve_alias(eargs.data[pidx]);
            if (op == cur.pid) continue;
            if (same != UINT32_MAX && op != same) {
                non_trivial = true;
                break;
            }
            same = op;
        }
        if (non_trivial) continue;
        if (same == UINT32_MAX) {
            same = unbound_sentinel(graph_->nodes[cur.pid].rep);
        }

        const auto uidx = static_cast<uint32_t>(pidx);
        bb.params.erase_at(uidx);
        for (uint32_t p = uidx; p < bb.params.size; p += 1u) {
            graph_->nodes[bb.params.data[p]].extra_u16 = static_cast<uint16_t>(p);
        }
        for (uint32_t e = 0; e < bb.in_edges.size; e += 1u) {
            const cfg_edge edge = bb.in_edges.data[e];
            graph_->blocks[edge.pred_bb].edge_args[edge.branch_arm].erase_at(uidx);
        }
        (void)record_alias(cur.pid, same);
        if (cur.pid == param_id) {
            primary_result = same;
        }

        for (uint32_t ob = 0; ob < static_cast<uint32_t>(graph_->blocks.size()); ob += 1u) {
            auto& other_bb = graph_->blocks[ob];
            if ((other_bb.flags & PRIM_BB_SEALED) == 0u || other_bb.params.empty()) continue;
            for (uint32_t p = 0; p < other_bb.params.size; p += 1u) {
                bool touched = false;
                for (uint32_t e = 0; e < other_bb.in_edges.size; e += 1u) {
                    const cfg_edge edge = other_bb.in_edges.data[e];
                    auto& eargs = graph_->blocks[edge.pred_bb].edge_args[edge.branch_arm];
                    if (p < eargs.size && resolve_alias(eargs.data[p]) == same &&
                        eargs.data[p] != same) {
                        eargs.data[p] = same;
                        touched = true;
                    }
                }
                if (touched) {
                    (void)worklist.push_back({ob, other_bb.params.data[p]});
                }
            }
        }
    }
    return resolve_alias(primary_result);
}

void slot_ssa_builder::append_local_event(uint32_t bb_id,
                                          uint16_t slot_idx,
                                          local_op op,
                                          uint32_t ssa_val_id,
                                          uint8_t flags,
                                          uint32_t at_pc) noexcept {
    if (!ensure_block_state(bb_id)) return;
    const prim_loc loc = builder_.loc();
    local_event ev{};
    ev.at_prim_pc = at_pc;
    ev.ssa_val_id = ssa_val_id;
    ev.bc_offset = loc.bc_offset;
    ev.py_lineno = loc.py_lineno;
    ev.slot_idx = slot_idx;
    ev.op = op;
    ev.flags = flags;
    if (graph_->local_events.push_back(ev)) {
        graph_->blocks[bb_id].ev_end = static_cast<uint32_t>(graph_->local_events.size());
    }
}

val<any_rep> slot_ssa_builder::read_local(uint32_t bb_id,
                                          uint16_t slot_idx,
                                          val_rep rep) noexcept {
    if (slot_idx >= local_count_ || !ensure_block_state(bb_id)) return {};
    builder_.set_block(bb_id);
    const uint32_t src_id = lookup_slot(bb_id, slot_idx, rep);
    if (src_id == UINT32_MAX) return {};

    uint32_t proj_id = src_id;
    if (rep == val_rep::obj_ref) {
        proj_id = builder_.borrow_pin(
            val<obj_ref>{src_id}, {}, borrow_subop::checked_local, borrow_kind::none).id;
    } else {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::borrow_pin);
        n.rep = rep;
        n.subop = static_cast<uint8_t>(borrow_subop::checked_local);
        n.lhs = src_id;
        n.rhs = UINT32_MAX;
        proj_id = graph_->emit_inst(bb_id, n, builder_.loc());
    }
    if (proj_id == UINT32_MAX) return {};
    append_local_event(bb_id, slot_idx, local_op::load, proj_id, LOCAL_EV_NONE, proj_id);
    return {proj_id};
}

val<obj_ref> slot_ssa_builder::load_and_clear_local(uint32_t bb_id,
                                                    uint16_t slot_idx) noexcept {
    if (slot_idx >= local_count_ || !ensure_block_state(bb_id)) return {};
    builder_.set_block(bb_id);
    const uint32_t src_id = lookup_slot(bb_id, slot_idx, val_rep::obj_ref);
    if (src_id == UINT32_MAX) return {};
    const val<obj_ref> proj = builder_.borrow_pin(
        val<obj_ref>{src_id}, {}, borrow_subop::nullable_local, borrow_kind::none);
    if (!proj.valid()) return {};
    append_local_event(
        bb_id, slot_idx, local_op::load_and_clear, proj.id, LOCAL_EV_NONE, proj.id);
    defs_[static_cast<size_t>(bb_id) * total_slots_ + slot_idx] =
        unbound_sentinel(val_rep::obj_ref);
    return proj;
}

void slot_ssa_builder::write_local(uint32_t bb_id,
                                   uint16_t slot_idx,
                                   val<any_rep> v,
                                   uint8_t ev_flags) noexcept {
    if (slot_idx >= local_count_ || !ensure_block_state(bb_id)) return;
    builder_.set_block(bb_id);
    const uint32_t resolved = resolve_alias(v.id);
    defs_[static_cast<size_t>(bb_id) * total_slots_ + slot_idx] = resolved;
    append_local_event(bb_id, slot_idx, local_op::store, resolved, ev_flags, UINT32_MAX);
}

void slot_ssa_builder::delete_local(uint32_t bb_id, uint16_t slot_idx) noexcept {
    if (slot_idx >= local_count_ || !ensure_block_state(bb_id)) return;
    builder_.set_block(bb_id);
    defs_[static_cast<size_t>(bb_id) * total_slots_ + slot_idx] =
        unbound_sentinel(val_rep::obj_ref);
    append_local_event(bb_id, slot_idx, local_op::del, UINT32_MAX, LOCAL_EV_NONE, UINT32_MAX);
}

void slot_ssa_builder::push_eval(uint32_t bb_id, val<any_rep> v) noexcept {
    if (!ensure_block_state(bb_id)) return;
    const uint16_t d = eval_depth_[bb_id];
    if (d >= eval_cap_) {
        graph_->arena->mark_oom();
        return;
    }
    const auto slot = static_cast<uint16_t>(local_count_ + d);
    defs_[static_cast<size_t>(bb_id) * total_slots_ + slot] = resolve_alias(v.id);
    eval_depth_[bb_id] = static_cast<uint16_t>(d + 1u);
}

val<any_rep> slot_ssa_builder::pop_eval(uint32_t bb_id) noexcept {
    if (bb_id >= eval_depth_.size() || eval_depth_[bb_id] == 0u) {
        graph_->arena->mark_oom();
        return {};
    }
    const auto d = static_cast<uint16_t>(eval_depth_[bb_id] - 1u);
    eval_depth_[bb_id] = d;
    if (!ensure_block_state(bb_id)) return {};
    const auto slot = static_cast<uint16_t>(local_count_ + d);
    const size_t cell = static_cast<size_t>(bb_id) * total_slots_ + slot;
    if (defs_[cell] < K_LOOKUP_ACTIVE) {
        return {resolve_alias(defs_[cell])};
    }
    val_rep guessed_rep = val_rep::obj_ref;
    bool have_rep = false, conflict = false;
    substrate::arena_vec<uint8_t> vis(*graph_->arena);
    substrate::arena_vec<uint32_t> q(*graph_->arena);
    if (tracked_blocks_ > 0u && vis.resize(tracked_blocks_, 0u)) {
        if (bb_id < tracked_blocks_) vis[bb_id] = 1u;
        const auto& bb0 = graph_->blocks[bb_id];
        for (uint32_t e = 0; e < bb0.in_edges.size; e += 1u) {
            const uint32_t p = bb0.in_edges.data[e].pred_bb;
            if (p < tracked_blocks_ && vis[p] == 0u) {
                vis[p] = 1u;
                (void)q.push_back(p);
            }
        }
        for (size_t qi = 0; qi < q.size() && !conflict; qi += 1u) {
            const uint32_t pred = q[qi];
            const uint32_t pval = defs_[static_cast<size_t>(pred) * total_slots_ + slot];
            if (pval < K_LOOKUP_ACTIVE) {
                const uint32_t res = resolve_alias(pval);
                if (res < graph_->nodes.size()) {
                    const auto& rn = graph_->nodes[res];
                    if (static_cast<prim_op>(rn.op) == prim_op::constant &&
                        static_cast<const_kind>(rn.subop) == const_kind::unbound) {
                        continue;
                    }
                    if (!have_rep) {
                        guessed_rep = rn.rep;
                        have_rep = true;
                    } else if (guessed_rep != rn.rep) {
                        guessed_rep = val_rep::obj_ref;
                        conflict = true;
                    }
                }
                continue;
            }
            const auto& pbb = graph_->blocks[pred];
            for (uint32_t e = 0; e < pbb.in_edges.size; e += 1u) {
                const uint32_t gp = pbb.in_edges.data[e].pred_bb;
                if (gp < tracked_blocks_ && vis[gp] == 0u) {
                    vis[gp] = 1u;
                    (void)q.push_back(gp);
                }
            }
        }
    }
    return {lookup_slot(bb_id, slot, guessed_rep)};
}

uint16_t slot_ssa_builder::eval_depth(uint32_t bb_id) const noexcept {
    if (bb_id >= tracked_blocks_) return 0u;
    return eval_depth_[bb_id];
}

void slot_ssa_builder::propagate_eval_stack(uint32_t target_bb, uint16_t depth) noexcept {
    if (target_bb == PRIM_RETURN_BB || !ensure_block_state(target_bb)) return;
    if (eval_seeded_[target_bb] == 0u) {
        eval_depth_[target_bb] = depth;
        eval_seeded_[target_bb] = 1u;
    } else if (eval_depth_[target_bb] != depth) {
        stack_mismatch_ = true;
    }
}

void slot_ssa_builder::emit_branch(val<bool> cond, uint32_t t_bb, uint32_t f_bb) noexcept {
    const uint32_t cur_bb = builder_.active_block();
    const uint16_t d = eval_depth(cur_bb);
    propagate_eval_stack(t_bb, d);
    propagate_eval_stack(f_bb, d);
    builder_.region_branch(cond, t_bb, f_bb);
}

void slot_ssa_builder::emit_jump(uint32_t target_bb) noexcept {
    const uint32_t cur_bb = builder_.active_block();
    const uint16_t d = eval_depth(cur_bb);
    propagate_eval_stack(target_bb, d);
    builder_.region_jump(target_bb);
}

void slot_ssa_builder::emit_return(std::span<const val<any_rep>> ret_vals) noexcept {
    builder_.emit_return(ret_vals);
}

bool slot_ssa_builder::finalize() noexcept {
    for (uint32_t b = 0; b < static_cast<uint32_t>(graph_->blocks.size()); b += 1u) {
        if ((graph_->blocks[b].flags & PRIM_BB_SEALED) == 0u) {
            seal_block(b);
        }
    }
    if (stack_mismatch_ || graph_->oom()) return false;

    if (!alias_retired_.empty()) {
        payload_subst_table subst{
            {alias_next_.data(), alias_next_.size()},
            {alias_retired_.data(), alias_retired_.size()},
            static_cast<uint32_t>(alias_retired_.size()),
            false,
        };
        subst.compress();
        subst.resolve_payload_slots({graph_->arg_pool.data(), graph_->arg_pool.size()});
        for (auto& bb : graph_->blocks) {
            subst.resolve_payload_slots(bb.edge_args[0].span());
            subst.resolve_payload_slots(bb.edge_args[1].span());
            if (!bb.insts.empty()) {
                auto& term = graph_->nodes[bb.insts.data[bb.insts.size - 1u]];
                if (static_cast<prim_op>(term.op) == prim_op::region_jump) {
                    term.extra_u16 = static_cast<uint16_t>(bb.edge_args[0].size);
                }
            }
        }
        for (auto& n : graph_->nodes) {
            remap_node_operands(*graph_, n, [&](uint32_t& v) noexcept { v = subst.lookup(v); });
        }
        for (auto& rp : graph_->rep_pairs) {
            rp.boxed_id = subst.lookup(rp.boxed_id);
            rp.unboxed_id = subst.lookup(rp.unboxed_id);
        }
        for (auto& ev : graph_->local_events) {
            if (ev.ssa_val_id != UINT32_MAX) ev.ssa_val_id = subst.lookup(ev.ssa_val_id);
        }
        for (auto& cp : graph_->cutpoints) {
            if (cp.slot_count == 0u) continue;
            auto binds = graph_->arena->alloc_array<slot_binding>(cp.slot_count);
            if (binds.empty() ||
                !decode_slot_map({graph_->slot_map_bytes.data(), graph_->slot_map_bytes.size()},
                                 cp.slot_map_offset, cp.slot_count, binds)) {
                return false;
            }
            bool cp_changed = false;
            for (auto& b : binds) {
                const uint32_t nv = subst.lookup(b.ssa_val_id);
                if (nv != b.ssa_val_id) {
                    b.ssa_val_id = nv;
                    cp_changed = true;
                }
            }
            if (cp_changed) cp.slot_map_offset = encode_slot_map(*graph_, binds);
        }
    }

    for (const auto& ev : graph_->local_events) {
        if (ev.at_prim_pc == UINT32_MAX) return false;
    }
    return !graph_->oom();
}

} // namespace v16::prim
