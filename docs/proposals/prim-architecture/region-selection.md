# When is a re-entry plan optimal?

An offline proof for [D13](observability-and-debugging.md#what-exit-feedback-can-tell-us). The runtime still uses [D2 and D5](runtime-and-deopt.md#selecting-native-regions). It runs no graph solver. The example below uses dimensionless costs and proves no speedup on hardware.

## Three different questions

**Earliest return.** Fix an activation, its committed history, the published plan and the actual source path. Number the opportunities at which V16 controls the transition. Let `j` be the first selected entry whose complete contract holds through the handoff. Every earlier opportunity lacks either a selected entry or a necessary premise. [D5](runtime-and-deopt.md#return-to-a-native-block) takes `j`, so it minimizes the delay to the next legal entry under that plan. A completed call can supply `j` with zero boxed steps. If no such opportunity exists, there is no finite guarantee. This proves nothing about the cost of selecting that entry.

**Fastest on every future input.** Suppose two continuations have identical permitted observations at the decision, including all cold history. In one, entering costs 2 and waiting costs 6. In the other, an external outcome makes them cost 8 and 2. In this example the two choices are exhaustive. Each cost includes all remaining work after that choice. Any deterministic selector makes the same choice in both worlds and loses in one. A randomized selector would need entry probability both one and zero to match both optima. Even with equal probabilities for the two worlds, the best fixed choice costs 4 on average, while a selector told the future pays 2. No counter rule can close this information gap.

**Lowest cost in a specified family.** Freeze the legal decisions, what each can observe, source scenarios, weights, cost terms and code budget before selecting. Minimize the weighted cost of **one executable policy** across the scenarios. Taking a different minimum inside each scenario uses information the policy may lack. The following certificate proves this third claim for binary region placement, including branches, cycles and exceptional edges.

## Production selection

At compile time price a **plan** against the best simpler legal alternative under consideration. For a boxed start include genuine stock from the original call. For an entrance inside a committed activation compare with the same legal continuation without that entrance. Stock restart after an effect is not a competitor. Also compare the complete invocation with stock before admitting it. Price interacting entries together when one changes another's traffic or liveness.

For a fixed workload mix, let `S` be the saving in work actually replaced and `H` the extra cost over the comparison plan, in the same units over the same horizon. Include the probability of reaching the entrance **and** of passing it. Charge boxed prefix and refused checks even on paths that never enter, plus synchronization, spills, reloads, later exits, compile and retirement costs, and lost CPython specialization. Count each difference once. Use offline calibration by target, build and workload class. Use a conservative lower estimate of `S - H` over the declared uncertainty set. Require it to exceed the predeclared margin (at least zero) and respect code and metadata budgets. With independent bounds a sufficient test is `S_low > H_high + margin`. An unknown sign keeps the simpler route. This is a selection rule, not a theorem about the next invocation. No runtime flow solver.

For example, suppose each attempted boxed start costs 6 extra units and a successful entrance costs 4 more but saves 24 units of work. With success fraction `p` the net is `20p - 6`. A strict zero-margin test requires `p > 0.30`, even if each *successful* transfer looks excellent. A loop reached only one time in ten loses here. A straight-line block reached half the time wins. These are invented units. Check both choices against matched runs, including never-reached, refused, alternating and stable cases. A trampoline's encoded byte size gives neither the bytes spilled per event nor the transfer latency.

## Build the cost model

Use one bit per independently selectable region. `N` keeps native control. It may perform a [generic host call](prim-ir-and-abi.md#the-source-operation-survives-specialization) if the operation permits it. `B` uses the existing boxed graph. A host call inside `N` still pays for the call. It need not pay for leaving and re-entering the region.

* Tie indistinguishable decisions to the same bit. Use only information available at the decision. Keep every required [coverage](verification-and-benchmarks.md#13-continuation-acceptance) and [compatibility](semantic-verification.md#two-top-level-theorems) constraint. Check all reachable paths, including ones with no profile weight. A missing contract forbids that placement. An unsupported activation can exclude the family entirely. Include earlier decisions and all their costs if feedback changes a plan across invocations.
* Fix the source occurrences and their weights independently of placement. Allow an eligibility mask only if the actual entrance can evaluate it from current state and its outcome is independent of placement. Map an eligible occurrence to the shared selection bit and an ineligible one to the boxed terminal. Only that occurrence is forced boxed. Compilation and size charges stay on the shared bit. Charge any attempted checks. Preserve actual successors, including caller returns. A freely running stock suffix has its own cost and no invented return edge.
* Sum execution costs across occurrences and charge setup, compilation, code and retirement once where applicable. Include lost host specialization and all transfers. Use nonnegative costs for a node in either state and directional changes of state on each edge. Include any common constant on both sides of a comparison. Count shared emitted bytes once. The proof below assumes additive sizes `m_i` per selected region after fixed costs, and a remaining hard budget `K`.
* A placement-dependent trace, shared layout, registration cost or representation that violates this decomposition needs separate cases or a different bound. To compare different lowerings, enumerate the declared families or bound every omitted one. Include genuine stock CPython as a separate plan with its own overheads. All-boxed V16 still runs the stepper. A within-family certificate cannot establish a win against stock or another JIT.

## A checkable lower bound

Write `C(X)` for cost and `M(X)` for size of selected set `X`, after common constants. Choose any nonnegative price `p` per size unit. Use exact integers or scaled rationals. Construct a directed network with source `s` on the native side of a cut and sink `t` on the boxed side.

| Arc | Capacity | Paid when |
|---|---|---|
| `s → i` | boxed cost of `i` | `i` is boxed |
| `i → t` | native cost of `i` plus `p m_i` | `i` is selected |
| `i → j` for source edge `i → j` | exit cost | native to boxed |
| `j → i` for that same source edge | entry cost | boxed to native |

Identify forced states with their terminal, retain constant charges and add parallel capacities. A forbidden direction can use a capacity strictly larger than the sum of all finite capacities at this price. A relaxed network may allow additional assignments for a lower bound. The proposed winner itself must satisfy every original constraint.

For every feasible plan the arcs crossing from source side to sink side sum to `C(X) + p M(X)`. For any feasible flow of value `F`, sum conservation over the source side. Internal arcs cancel. The net outgoing flow is `F`, at most the sum of outgoing capacities because incoming flows are nonnegative. This is [flow–cut weak duality](https://www.cs.princeton.edu/courses/archive/fall12/cos226/lectures/64MaxFlow-2x2.pdf). Hence

```text
F ≤ C(X) + p M(X) ≤ C(X) + p K
F − p K ≤ min feasible C(X) ≤ C(candidate)
```

Equality of the outer terms proves global optimality in the declared family. Otherwise the difference bounds the remaining possible improvement. No trust in a search algorithm is required. Verify nonnegative flow, capacity, conservation, the candidate's actual cost and size, and the link to the original graph. A negative gap indicates an invalid model or certificate.

**A price can leave a gap.** Two sites cost 4 each boxed and 0 native. Either switch costs 8. Each native site costs one size unit and `K = 1`. The feasible costs are 8, 12 and 12. Both native would cost 0. Even the best price gives at most `max_p min(8 − p, 12, p) = 4` as the lower bound. A gap of 4 does not justify changing the winner. Split on a site and bound both subfamilies, enumerate a small remaining family, or report the gap.

## One certificate for uncertain costs

Suppose costs are sums of terms `a_k(X) c_k`, where each indicator `a_k` is zero or one. Bound each `c_k` by a nonnegative interval. For candidate `P` set every term paid by `P` to its upper endpoint and every other term to its lower endpoint. Against **every** competitor `X`, the coefficient of `c_k` in `C(P) − C(X)` is nonnegative when `P` pays and nonpositive otherwise. Thus the same corner maximizes every difference over the box. A gap bound at that corner bounds regret everywhere inside it. Correlations can make the bound conservative. For a shared coefficient with different nonzero multiplicities, split occurrences into independently bounded terms for a conservative bound or prove another bound. Never treat point estimates as established intervals.

## Worked certificate

Consider `L → G → R → H₁ → D → H₂ → T`. The two `H` actions require boxed execution and return control. Omit their common cost. At `G` the native option keeps the generic call in the compiled caller. `D` is short. `T` is an independent tail. Boundary costs at the start and end are included in the node costs. Every native-to-boxed transition costs 20 and every boxed-to-native transition costs 30.

| Region | L | G | R | D | T |
|---|---:|---:|---:|---:|---:|
| Boxed | 80 | 20 | 80 | 40 | 100 |
| Native | 20 | 40 | 20 | 10 | 20 |
| Size | 2 | 1 | 2 | 1 | 2 |

Allow each original execution and directional transition cost to vary by ±1. Keep sizes exact. Selecting every available region costs 210 nominally and uses 8 units. Choosing the cheaper implementation at each site independently costs 240 and uses 7. Keeping `G` native pays 20 extra to avoid 50 in transitions. Leaving `D` boxed gives up 30 to avoid another 50.

| Budget | Native set | Nominal | Adverse corner | Price | Flow | Lower bound at corner |
|---|---|---:|---:|---:|---:|---:|
| 7 | L G R T | 190 | 197 | 0 | 197 | 197 |
| 4 | L T | 230 | 237 | 16 | 301 | 237 |

[Check the two flows](region_certificate.py) with `python3 docs/proposals/prim-architecture/region_certificate.py`. The checker also enumerates all 32 placements from the original path and rejects a broken flow. Both selected sets minimize cost throughout the stated uncertainty box. The example establishes no production cost bounds, universal choice of regions, or optimality of the feedback heuristic.
