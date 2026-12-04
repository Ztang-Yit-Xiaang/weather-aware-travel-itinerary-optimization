"""Independent tiny-universe oracle and deterministic inputs for MILP tests."""

from dataclasses import replace
from itertools import permutations, product
from random import Random

from itinerary_system.plans import OwnedConstraint
from itinerary_system.repair.context import PlannerContextMode
from itinerary_system.repair.day_route_solver import DayRouteSolverConfig, evaluate_route_sequence
from itinerary_system.repair.exact_baselines import (
    _budget_limit,
    _lodging_choices,
    _route_ids_for_sequences,
    _selection_day_choices,
    _stop_cost,
    _stop_lookup,
)
from itinerary_system.repair.master_model import RepairSolution, build_repair_master_model, required_stop_lodging
from itinerary_system.repair.neighborhood import RepairRadius, build_repair_neighborhood
from itinerary_system.repair_planner import RepairRequest
from itinerary_system.research_artifacts import PlanArtifactV2
from itinerary_system.routing import RouteMatrix, RouteMatrixCell


def oracle_model(parent, request, matrix, publication_mode=False, radius=RepairRadius.FULL_REOPTIMIZATION):
    neighborhood = build_repair_neighborhood(parent, request, radius)
    return build_repair_master_model(
        parent,
        request,
        neighborhood,
        matrix,
        publication_mode=publication_mode,
        planner_context_mode=PlannerContextMode.AWARE,
    )


def oracle_feasibility(model, request, matrix, config, solution):
    """Check an assignment against the universe, master model and route evaluator.

    Route/contract exceptions intentionally propagate; they are not infeasibility.
    Use original model records, since extracting a moved stop can rewrite lodging_id.
    """
    editable = tuple(sorted(model.neighborhood.editable_days))
    choices = _selection_day_choices(model, editable)
    days = tuple(sorted(set(editable) | set(frozen_sequences(model))))
    lodging_choices = _lodging_choices(model)
    lookup = _stop_lookup(model)
    selected = set(solution.selected_stop_ids)
    violations = list(model.validate_solution(solution))
    if not selected or len(selected) != len(solution.selected_stop_ids):
        violations.append("empty_or_duplicate_selection")
    if selected != set(solution.day_assignments) or not selected <= choices.keys():
        violations.append("selection_day_domain_mismatch")
    for stop_id, options in choices.items():
        assigned = solution.day_assignments.get(stop_id) if stop_id in selected else None
        if assigned not in options or (stop_id in selected and assigned not in days):
            violations.append(f"selection_day_outside_domain:{stop_id}")
    if solution.relaxed_constraint_ids:
        violations.append("relaxation_outside_universe")
    if set(solution.lodging_assignments) != {str(day) for day in lodging_choices}:
        violations.append("lodging_day_domain_mismatch")
    for day, options in lodging_choices.items():
        if solution.lodging_assignments.get(str(day)) not in options:
            violations.append(f"lodging_outside_domain:{day}")
    sequences = {
        str(day): tuple(sid for sid in solution.selected_stop_ids if solution.day_assignments.get(sid) == day)
        for day in days
    }
    expected_routes = _route_ids_for_sequences(
        model,
        matrix,
        sequences,
        closed_route_ids=set(model.metadata.get("context_closed_route_ids", ())),
    )
    if solution.route_ids_by_day != expected_routes:
        violations.append("route_ids_outside_universe")
    travel = 0.0
    for day in days:
        evaluation = evaluate_route_sequence(
            matrix,
            day=day,
            stop_sequence=sequences[str(day)],
            stop_records=tuple(lookup.values()),
            config=config,
        )
        violations.extend(evaluation.violations)
        travel += evaluation.travel_minutes
        for sid in sequences[str(day)]:
            lodging = required_stop_lodging(model, sid, lookup.get(sid, {}), day)
            if lodging and lodging != solution.lodging_assignments.get(str(day), ""):
                violations.append(f"lodging_mismatch:{sid}:day:{day}")
    limit = _budget_limit(request)
    if limit is not None and sum(_stop_cost(lookup.get(sid, {})) for sid in selected) > limit:
        violations.append("budget_exceeded")
    return tuple(violations), travel


def oracle_vector(model, solution, travel):
    values = model.variable_values(solution)
    return tuple(
        component.evaluate(values) for component in sorted(model.objective_components, key=lambda c: c.priority)
    ) + (travel,)


def frozen_sequences(model):
    """Days outside the neighbourhood keep the parent's stops in the parent's order."""
    editable = set(model.neighborhood.editable_days)
    parent = model.metadata["parent_plan"]
    frozen = {}
    for sid in parent.sequence:
        day = int(parent.day_assignments[sid])
        if day not in editable:
            frozen.setdefault(day, []).append(sid)
    return {day: tuple(seq) for day, seq in frozen.items()}


def oracle_solve(parent, request, matrix, config, publication_mode=False, radius=RepairRadius.FULL_REOPTIMIZATION):
    """Return (lexicographic vector, solution), or (None, None) if infeasible.

    Enumerate selection/day, each editable day's permutation, and lodging independently;
    a frozen day (outside the radius) admits only the parent sequence.
    Only the six exact-baseline domain helpers above are shared with production.
    """
    model = oracle_model(parent, request, matrix, publication_mode, radius)
    best_vector = best_solution = best_key = None
    for solution, travel in oracle_feasible_solutions(model, request, matrix, config):
        vector = oracle_vector(model, solution, travel)
        key = tuple(round(value, 9) for value in vector)
        if best_key is None or key < best_key:
            best_vector, best_solution, best_key = vector, solution, key
    return best_vector, best_solution


def oracle_feasible_solutions(model, request, matrix, config):
    """Yield (solution, travel) for every feasible assignment in the tiny universe."""
    frozen = frozen_sequences(model)
    choices = _selection_day_choices(model, tuple(sorted(model.neighborhood.editable_days)))
    days = tuple(sorted(set(model.neighborhood.editable_days) | set(frozen)))
    lodgings = _lodging_choices(model)
    for assignment in product(*choices.values()):
        day_assignments = {sid: day for sid, day in zip(choices, assignment, strict=True) if day is not None}
        if not day_assignments:
            continue
        if any(day not in days for day in day_assignments.values()):
            raise ValueError("fixed day outside editable days")
        per_day = [
            tuple(permutations(sid for sid in choices if day_assignments.get(sid) == day))
            if day not in frozen
            else ((frozen[day],) if {sid for sid, d in day_assignments.items() if d == day} == set(frozen[day]) else ())
            for day in days
        ]
        for sequences in product(*per_day):
            day_sequences = {str(day): sequence for day, sequence in zip(days, sequences, strict=True)}
            route_ids = _route_ids_for_sequences(
                model,
                matrix,
                day_sequences,
                closed_route_ids=set(model.metadata.get("context_closed_route_ids", ())),
            )
            for lodging_values in product(*lodgings.values()):
                solution = RepairSolution(
                    selected_stop_ids=tuple(sid for sequence in sequences for sid in sequence),
                    day_assignments=day_assignments,
                    lodging_assignments={str(day): value for day, value in zip(lodgings, lodging_values, strict=True)},
                    route_ids_by_day=route_ids,
                    metadata={"day_sequences": day_sequences},
                )
                violations, travel = oracle_feasibility(model, request, matrix, config, solution)
                if not violations:
                    yield solution, travel


def seeded_fixture(seed):
    """2..6 stops; restrict larger cases to one day to bound enumeration."""
    rng = Random(seed)
    count = rng.randint(2, 6)
    day_count = rng.randint(1, 3) if count <= 4 else 1
    days = tuple(range(1, day_count + 1))
    parent_count = max(1, count - rng.randint(1, 2))
    hotels = tuple(f"hotel_{i}" for i in range(rng.randint(1, 2)))
    stops = []
    for i in range(count):
        stop = {
            "stop_id": f"s{i}",
            "name": f"Stop {i}",
            "day": rng.choice(days),
            "visit_duration_minutes": max(15, rng.randint(0, 4) * 10),
            "estimated_cost": rng.randint(0, 6) * 5,
            "utility": rng.randint(1, 10),
        }
        if rng.random() < 0.5:
            stop["lodging_id"] = rng.choice(hotels)
        if rng.random() < 0.5:
            stop["opening_start"] = 540 + rng.randint(0, 4) * 15
            stop["opening_end"] = stop["opening_start"] + rng.randint(0, 5) * 15
        stops.append(stop)
    # Ensure both declared lodging options appear in the actual domain.
    if len(hotels) == 2:
        stops[-1]["lodging_id"] = hotels[1]
    owned = ()
    if seed % 3 == 0:
        owned = (
            OwnedConstraint(
                constraint_id="locked_s0",
                origin="user",
                strength="locked",
                scope="stop",
                target_id="s0",
                relation="protect",
                value=True,
                confirmed=True,
                relaxation_policy="never",
            ).to_record(),
        )
    parent = PlanArtifactV2(
        plan_id=f"parent_{seed}",
        source_run_id=f"run_{seed}",
        planning_request_id=f"request_{seed}",
        catalog_snapshot_id="tiny_catalog",
        context_snapshot_id="tiny_context",
        selected_stops=tuple(stops[:parent_count]),
        day_assignments={s["stop_id"]: s["day"] for s in stops[:parent_count]},
        sequence=tuple(s["stop_id"] for s in stops[:parent_count]),
        lodging_assignments={str(day): hotels[0] for day in days},
        route_ids_by_day={day: f"parent_route_{day}" for day in days},
        owned_constraints=owned,
        created_at="2026-11-27T00:00:00+00:00",
    )
    constraints = {"parent_plan_id": parent.plan_id, "affected_days": days}
    if seed % 2 == 0:
        constraints["budget_limit"] = rng.randint(0, 12) * 5
    if seed % 4 == 0:
        excluded = rng.choice(stops)["stop_id"]
        constraints.update(weather_feasible={excluded: False}, weather_risk_overrides={excluded: 0.95})
    if seed % 7 == 0:
        constraints["closed_route_ids"] = ("parent_route_1",)
    request = RepairRequest(
        request_id=f"repair_{seed}",
        baseline_route=parent.selected_stops,
        user_intent="tiny preservation repair",
        confirmed_constraints=constraints,
        candidate_pois=tuple(stops[parent_count:]),
    )
    strict = seed % 10 == 0
    ids = tuple(s["stop_id"] for s in stops) + ("start", "end")
    cells = {}
    for origin in ids:
        for destination in ids:
            if origin == destination or (not strict and rng.random() < 0.12):
                continue
            cells[origin, destination] = RouteMatrixCell(
                origin_id=origin,
                destination_id=destination,
                distance_m=1000,
                duration_s=rng.randint(1, 6) * 60,
                provider="unit",
                road_validated=True,
            )
    matrix = RouteMatrix(
        matrix_id=f"matrix_{seed}",
        context_snapshot_id="tiny_context",
        entity_ids=ids,
        cells=cells,
    )
    config = DayRouteSolverConfig(
        day_start_time="09:00",
        max_day_minutes=rng.choice((30, 60, 120, 240)),
        default_visit_minutes=20,
        strict_route_matrix=strict,
        start_anchor_by_day={day: "start" for day in days if rng.random() < 0.5},
        end_anchor_by_day={day: "end" for day in days if rng.random() < 0.5},
    )
    return parent, request, matrix, config


def moves_fixture(seed):
    """Locked, hour-long parent visits overflow day 1 into spare days."""
    rng = Random(seed)
    count = rng.randint(3, 5)
    days = tuple(range(1, (3 if count == 5 else 2) + 1))
    hotels = tuple(f"hotel_{i}" for i in range(rng.randint(1, 2)))
    stops = []
    for i in range(count):
        stop = {
            "stop_id": f"s{i}",
            "name": f"Stop {i}",
            "day": 1 if i < 3 else 2,
            "visit_duration_minutes": 60,
            "estimated_cost": 5,
            "utility": rng.randint(1, 10),
        }
        if i % 3 != 1:
            stop["lodging_id"] = hotels[i % len(hotels)]
        stops.append(stop)
    owned = tuple(
        OwnedConstraint(
            constraint_id=f"locked_{stop['stop_id']}",
            origin="user",
            strength="locked",
            scope="stop",
            target_id=stop["stop_id"],
            relation="protect",
            value=True,
            confirmed=True,
            relaxation_policy="never",
        ).to_record()
        for stop in stops
    )
    parent = PlanArtifactV2(
        plan_id=f"moves_parent_{seed}",
        source_run_id=f"moves_run_{seed}",
        planning_request_id=f"moves_request_{seed}",
        catalog_snapshot_id="tiny_catalog",
        context_snapshot_id="tiny_context",
        selected_stops=tuple(stops),
        day_assignments={s["stop_id"]: s["day"] for s in stops},
        sequence=tuple(s["stop_id"] for s in stops),
        lodging_assignments={str(day): hotels[(day - 1) % len(hotels)] for day in days},
        route_ids_by_day={day: f"parent_route_{day}" for day in days},
        owned_constraints=owned,
        created_at="2026-11-27T00:00:00+00:00",
    )
    constraints = {"parent_plan_id": parent.plan_id, "affected_days": days}
    if seed % 10 == 9:
        constraints["budget_limit"] = 0
    request = RepairRequest(
        request_id=f"moves_repair_{seed}",
        baseline_route=parent.selected_stops,
        user_intent="move locked visits off the overloaded first day",
        confirmed_constraints=constraints,
    )
    ids = parent.sequence + ("start", "end")
    cells = {
        (origin, destination): RouteMatrixCell(
            origin_id=origin,
            destination_id=destination,
            distance_m=1000,
            duration_s=rng.randint(1, 6) * 60,
            provider="unit",
            road_validated=True,
        )
        for origin in ids
        for destination in ids
        if origin != destination
    }
    matrix = RouteMatrix(
        matrix_id=f"moves_matrix_{seed}",
        context_snapshot_id="tiny_context",
        entity_ids=ids,
        cells=cells,
    )
    config = DayRouteSolverConfig(
        day_start_time="09:00",
        max_day_minutes=rng.randint(150, 170),
        default_visit_minutes=60,
        strict_route_matrix=False,
        start_anchor_by_day={day: "start" for day in days},
        end_anchor_by_day={day: "end" for day in days},
    )
    return parent, request, matrix, config


def radius_fixture(seed):
    """A seeded fixture whose disruption touches one day of a multi-day trip."""
    for offset in range(0, 1000, 7):
        parent, request, matrix, config = seeded_fixture(seed + offset)
        days = sorted({int(day) for day in parent.lodging_assignments})
        if len(days) >= 2:
            break
    rng = Random(seed)
    affected = (rng.choice(days),)
    constraints = {**request.confirmed_constraints, "affected_days": affected}
    return parent, replace(request, confirmed_constraints=constraints), matrix, config
