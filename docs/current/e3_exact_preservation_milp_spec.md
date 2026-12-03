# Exact Preservation-First Repair MILP: Specification

**Status:** specification for implementation (2026-11-27)
**Decision:** add a fifth benchmark method, `exact_preservation_first_repair`, the
certified minimal-change reference for `progressive_sequential_lexicographic_repair`
(the user decided, AI proposed).

## Why

`progressive_sequential_lexicographic_repair` is "OPTIMAL" only over a candidate pool:
`progressive._generate_candidates` builds single-day route candidates per target day,
and `lexicographic.solve_lexicographically` selects among them. The two existing exact
methods (`context_blind_solver`, `full_reoptimization`) do not optimize preservation;
they compute `PlanDiff` afterwards. So no method in the benchmark can certify a minimum
change. This method fills that gap, and lets the paper report the optimality gap and the
speed-up of progressive repair against a certified optimum.

## Declared universe (must equal the existing exact baselines' universe)

Build the model exactly as `exact_baselines._plan_exact_baseline` does:

- `neighborhood = build_repair_neighborhood(parent, request, RepairRadius.FULL_REOPTIMIZATION)`
- `model = build_repair_master_model(parent, request, neighborhood, route_matrix,
  publication_mode=..., planner_context_mode=PlannerContextMode.AWARE)`
- stop domains: `_selection_day_choices(model, days)`; lodging domains: `_lodging_choices(model)`;
  `days = sorted(neighborhood.editable_days)`.
- No constraint relaxations: `relaxed_constraint_ids` is always empty (the existing
  enumeration and progressive candidates never relax; keep it that way).
- At least one stop is selected overall (the enumeration skips the empty assignment).

A candidate solution is feasible if and only if all of these hold. These are the rules
the enumeration applies; the MILP must encode each one:

1. `model.validate_solution(solution)` returns no violations (fixed selection/day/lodging
   bounds, context-required stops selected, context-excluded stops not selected,
   `context_selection_conflict` makes the whole model infeasible, unavailable lodgings
   unused, locked stops selected).
2. For every day `d`, `evaluate_route_sequence(route_matrix, day=d, stop_sequence=...,
   stop_records=..., config=config)` reports no violations, with
   `config = day_route_config or DayRouteSolverConfig(strict_route_matrix=publication_mode)`.
   That function's rules, which the MILP must reproduce:
   - optional start anchor `config.start_anchor_by_day[d]` and end anchor
     `config.end_anchor_by_day[d]`; with no start anchor the first stop has no inbound
     leg; with no end anchor the last stop has no outbound leg;
   - leg minutes = `route_matrix.cell(i, j).require_duration_s() / 60`; a missing cell is
     a violation (non-strict) or raises (strict). In the MILP an arc with no usable cell
     is not available. In strict mode, an existing but publication-ineligible cell on a
     candidate arc must fail closed (raise or return a failed result), not be silently
     dropped;
   - time starts at `config.day_start_time`; on arrival, if earlier than the opening
     window start, wait until it opens; if the (post-wait) time is later than the window
     end, it is a violation (`opening_window_missed`), only when
     `config.enforce_opening_windows`;
   - visit duration = `_visit_duration(stop, config.default_visit_minutes)`;
   - `travel + visit + waiting <= config.max_day_minutes` (the day may be empty).
3. Each selected stop whose record has a `lodging_id` is on a day whose chosen lodging
   equals that `lodging_id` (the enumeration's `lodging_mismatch` rule).
4. Budget: if `_budget_limit(request)` is set, the sum of `_stop_cost` over selected
   stops is at most that limit.

## Objective (lexicographic, same components as progressive repair)

Use `model.objective_components` in `priority` order (0..3:
`hard_and_booked_relaxation`, `ownership_weighted_change`, `contextual_burden_proxy`,
`utility_proxy_change`). Each component is a linear sum of change-indicator variables
with the coefficients already in `model.variables.change_variables`. The indicator
semantics are `master_model._change_indicator_value`:

- `delete_stop[s]` = 1 iff parent stop `s` is not selected;
- `add_stop[s]` = 1 iff candidate stop `s` is selected;
- `day_move[s]` = 1 iff `s` is selected and its day differs from the parent day;
- `lodging_change[d]` = 1 iff the chosen lodging of day `d` differs from the parent's;
- `road_change[d]` (only days in `neighborhood.boundary_route_days`) = 1 iff the route id
  of day `d` differs from the parent route id. Route ids follow
  `exact_baselines._route_ids_for_sequences`: the parent route id is kept iff the day's
  stop sequence equals the parent's sequence for that day and the parent route id is not
  in `context_closed_route_ids`; otherwise the id changes;
- `constraint_relaxation[c]` = 0 (no relaxations in this universe).

Solve stage k, then add `component_k <= optimum_k + tolerance_k`
(`ObjectiveTolerances`, default 0) and continue. After the four components add one final
stage that minimizes total travel minutes, so the selected plan is deterministic up to
exact ties. Ties beyond that are allowed; tests compare objective vectors, not plan ids.

## Independent-evaluator loop

Like `progressive._attempt_radius`: extract the child plan (`model.extract_plan`), run the
same evaluator the progressive executor receives. If the lexicographic optimum is
evaluator-ineligible, add a no-good cut that excludes exactly that (selection, day,
sequence, lodging) assignment and re-solve, up to a declared limit; record every rejected
candidate. If the limit is reached, the result is incomplete (no certificate).

## Solver and certification

- Backend: HiGHS (`highspy` or `scipy.optimize.milp`, both installed). Gurobi on this
  machine is a size-limited license, so it is not the default. Keep the backend behind a
  small interface so Gurobi can be added later.
- Set the MIP gap to 0 (absolute and relative) at every stage.
- `solver_certification = "OPTIMALITY_CERTIFIED"` only if every stage returns proven
  optimal and a feasible child passes the evaluator. Distinguish in the result: complete
  feasible optimum; complete infeasibility (proven by the solver); incomplete due to time
  limit; incomplete due to no-good limit; invalid input/route/contract failure.
- No candidate cap, and never fall back to enumeration or to progressive repair.

## Where it goes

- New module `src/itinerary_system/repair/exact_preservation_milp.py` with a public
  `plan_exact_preservation_first_repair(...)` that mirrors the signature style of
  `plan_full_reoptimization` and returns `ExactBaselinePlanningResult` (or a v2 record that
  keeps all v1 fields). Method id constant `EXACT_PRESERVATION_FIRST_REPAIR =
  "exact_preservation_first_repair"`. `solver_backend` names the backend, for example
  `"highs_lexicographic_milp"`.
- Reuse `gurobi_exact_v2.build_gurobi_exact_model_data_v2` for the variable index and
  route arcs if it fits; do not change its existing behavior or tests.
- Register the method in `src/itinerary_system/benchmark/methods.py` as a fifth adapter.
  The publication contract currently requires exactly four method ids; extend it to
  accept the five-method set, keep the four-method set valid, and update the contract
  tests. Do not change the semantics of the existing four methods.
- Do not edit the v14 diagnostic artifacts or any file under `tmp_test/`, `runs/`, `results/`.

## Acceptance

1. Tiny-fixture equivalence: a new test enumerates the same universe by brute force
   (selection x day x per-day permutation x lodging), judges feasibility with
   `model.validate_solution` and `evaluate_route_sequence` (not with the MILP's own
   constraints), and computes the lexicographic optimum of the component vector plus
   travel minutes. On at least 200 seeded random fixtures (2 to 6 stops incl. candidates,
   1 to 3 days, some opening windows, some stop `lodging_id`s, 1 to 2 lodging options,
   optional anchors, some missing route cells, optional budget, some locked stops), the
   MILP's objective vector equals the oracle's within 1e-6, and both agree on
   infeasibility. The MILP's returned solution, re-checked by the oracle's feasibility
   function, has no violations.
2. The existing fixtures in `tests/repair/test_exact_baselines.py` run through the new
   method and return a certified child plan with a `PlanDiff`.
3. A no-good-loop test with a stub evaluator that rejects the first optimum.
4. A time-limit test that cannot certify optimality.
5. `python -m pytest tests/repair tests/benchmark -q` passes, and
   `python -m ruff check --no-cache src tests scripts` passes.
