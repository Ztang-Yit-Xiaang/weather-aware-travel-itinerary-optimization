"""Acceptance contract written before the preservation MILP implementation."""

from dataclasses import replace
from math import comb, factorial

import pytest
from _exact_preservation_fixtures import (
    moves_fixture,
    oracle_feasibility,
    oracle_model,
    oracle_solve,
    oracle_vector,
    seeded_fixture,
)

from itinerary_system.repair.master_model import RepairSolution
from itinerary_system.routing import RouteMatrixCellMissing


def _day_sequences(child):
    """The child's own per-day order, so order changes are scored as PlanDiff reads them."""
    days = sorted({int(day) for day in child.day_assignments.values()})
    return {str(day): tuple(sid for sid in child.sequence if int(child.day_assignments[sid]) == day) for day in days}


@pytest.mark.parametrize("seed", range(200))
def test_exact_preservation_milp_matches_oracle(seed):
    # Keep collection and the independent oracle usable before this module exists.
    from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair

    parent, request, matrix, config = seeded_fixture(seed)
    publication_mode = config.strict_route_matrix
    expected, _ = oracle_solve(parent, request, matrix, config, publication_mode)
    result = plan_exact_preservation_first_repair(
        parent,
        request,
        matrix,
        day_route_config=config,
        publication_mode=publication_mode,
    )
    if expected is None:
        assert result.status == "failed", (seed, result)
        assert result.search_complete is True, (seed, result.failure_reasons)
        assert result.child_plan is None
        assert result.failure_reasons
        assert all("no_feasible" in reason for reason in result.failure_reasons), (seed, result.failure_reasons)
        return
    assert result.status == "completed", (seed, result.failure_reasons)
    assert result.search_complete is True
    assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
    child = result.child_plan
    assert child is not None
    solution = RepairSolution(
        selected_stop_ids=child.sequence,
        day_assignments=child.day_assignments,
        lodging_assignments=child.lodging_assignments,
        route_ids_by_day=child.route_ids_by_day,
        metadata={"day_sequences": _day_sequences(child)},
    )
    model = oracle_model(parent, request, matrix, publication_mode)
    violations, travel = oracle_feasibility(model, request, matrix, config, solution)
    assert not violations, (seed, violations)
    assert oracle_vector(model, solution, travel) == pytest.approx(expected, abs=1e-6, rel=0), seed


def test_exact_preservation_milp_prints_nothing(capsys):
    from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair

    parent, request, matrix, config = seeded_fixture(1)
    plan_exact_preservation_first_repair(parent, request, matrix, day_route_config=config)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_oracle_fixture_universes_are_small_and_varied():
    sizes, day_counts, lodging_counts = set(), set(), set()
    for seed in range(200):
        parent, request, matrix, config = seeded_fixture(seed)
        assert seeded_fixture(seed) == (parent, request, matrix, config)
        n = len(parent.selected_stops) + len(request.candidate_pois)
        d = len(parent.route_ids_by_day)
        hotels = set(parent.lodging_assignments.values()) | {
            s["lodging_id"] for s in request.candidate_pois if s.get("lodging_id")
        }
        # Upper bound before fixed selections, budgets or route checks prune anything.
        candidates = sum(comb(n, k) * factorial(k) * comb(k + d - 1, d - 1) for k in range(1, n + 1))
        assert candidates * len(hotels) ** d < 20_000, seed
        sizes.add(n)
        day_counts.add(d)
        lodging_counts.add(len(hotels))
    assert sizes == {2, 3, 4, 5, 6}
    assert day_counts == {1, 2, 3}
    assert lodging_counts == {1, 2}


def test_oracle_known_parent_optimum_and_budget_infeasibility():
    parent, request, matrix, config = seeded_fixture(1)
    # Remove disruptions and schedule restrictions; keeping the parent is zero change.
    parent = replace(
        parent,
        selected_stops=tuple(
            {"stop_id": sid, "day": day, "estimated_cost": 5} for sid, day in parent.day_assignments.items()
        ),
    )
    request = replace(
        request, confirmed_constraints={"affected_days": tuple(parent.route_ids_by_day)}, candidate_pois=()
    )
    config = replace(
        config,
        max_day_minutes=10000,
        start_anchor_by_day={},
        end_anchor_by_day={},
        enforce_opening_windows=False,
        strict_route_matrix=False,
    )
    vector, solution = oracle_solve(parent, request, matrix, config)
    assert solution is not None
    assert solution.selected_stop_ids == parent.sequence
    assert vector[:4] == (0, 0, 0, 0)
    blocked = replace(request, confirmed_constraints={**request.confirmed_constraints, "budget_limit": -1})
    assert oracle_solve(parent, blocked, matrix, config) == (None, None)


def test_oracle_rechecks_original_lodging_and_budget():
    parent, request, matrix, config = seeded_fixture(1)
    sid = parent.sequence[0]
    parent = replace(
        parent,
        selected_stops=({"stop_id": sid, "day": 1, "lodging_id": "hotel_0", "estimated_cost": 5},),
        sequence=(sid,),
        day_assignments={sid: 1},
        lodging_assignments={"1": "hotel_0"},
        route_ids_by_day={1: "parent_route_1"},
    )
    request = replace(request, candidate_pois=(), confirmed_constraints={"affected_days": (1,), "budget_limit": 4})
    model = oracle_model(parent, request, matrix)
    solution = RepairSolution(
        selected_stop_ids=(sid,),
        day_assignments={sid: 1},
        lodging_assignments={"1": "wrong_hotel"},
        route_ids_by_day={1: "parent_route_1"},
    )
    config = replace(config, start_anchor_by_day={}, end_anchor_by_day={})
    violations, _ = oracle_feasibility(model, request, matrix, config, solution)
    assert f"lodging_mismatch:{sid}:day:1" in violations
    assert "budget_exceeded" in violations


def test_exact_preservation_milp_matches_oracle_for_cross_day_moves():
    from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair

    moved_count = infeasible_count = 0
    sizes, day_counts, lodging_counts = set(), set(), set()
    for seed in range(60):
        parent, request, matrix, config = moves_fixture(seed)
        assert moves_fixture(seed) == (parent, request, matrix, config)
        assert not config.strict_route_matrix
        sizes.add(len(parent.selected_stops))
        day_counts.add(len(parent.route_ids_by_day))
        lodging_counts.add(len(set(parent.lodging_assignments.values())))
        expected, optimum = oracle_solve(parent, request, matrix, config)
        result = plan_exact_preservation_first_repair(parent, request, matrix, day_route_config=config)
        if expected is None:
            infeasible_count += 1
            assert result.status == "failed", (seed, result)
            assert result.search_complete is True, (seed, result.failure_reasons)
            assert result.child_plan is None
            assert result.failure_reasons
            assert all("no_feasible" in reason for reason in result.failure_reasons), (seed, result.failure_reasons)
            continue
        model = oracle_model(parent, request, matrix)
        values = model.variable_values(optimum)
        moved_count += any(name.startswith("day_move[") and value > 0 for name, value in values.items())
        assert result.status == "completed", (seed, result.failure_reasons)
        assert result.search_complete is True
        assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
        child = result.child_plan
        assert child is not None
        solution = RepairSolution(
            selected_stop_ids=child.sequence,
            day_assignments=child.day_assignments,
            lodging_assignments=child.lodging_assignments,
            route_ids_by_day=child.route_ids_by_day,
            metadata={"day_sequences": _day_sequences(child)},
        )
        violations, travel = oracle_feasibility(model, request, matrix, config, solution)
        assert not violations, (seed, violations)
        assert oracle_vector(model, solution, travel) == pytest.approx(expected, abs=1e-6, rel=0), seed
    assert moved_count >= 50, moved_count
    assert infeasible_count == 6
    assert sizes == {3, 4, 5}
    assert day_counts == {2, 3}
    assert lodging_counts == {1, 2}
    print(f"Cross-day fixtures: {moved_count}/60 oracle optima move; {infeasible_count}/60 infeasible")


def test_strict_missing_candidate_arc_oracle_raises_but_milp_completes():
    from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair

    parent, request, matrix, config = seeded_fixture(0)
    parent = replace(
        parent,
        selected_stops=tuple(
            {"stop_id": sid, "day": day, "visit_duration_minutes": 60} for sid, day in parent.day_assignments.items()
        ),
    )
    request = replace(
        request,
        baseline_route=parent.selected_stops,
        confirmed_constraints={"affected_days": tuple(parent.route_ids_by_day)},
        candidate_pois=tuple(
            {"stop_id": stop["stop_id"], "day": 1, "visit_duration_minutes": 60} for stop in request.candidate_pois
        ),
    )
    config = replace(
        config,
        max_day_minutes=10000,
        start_anchor_by_day={},
        end_anchor_by_day={},
        enforce_opening_windows=False,
        strict_route_matrix=True,
    )
    arc = (parent.sequence[0], request.candidate_pois[0]["stop_id"])
    matrix = replace(matrix, cells={pair: cell for pair, cell in matrix.cells.items() if pair != arc})
    with pytest.raises(RouteMatrixCellMissing, match=f"'{arc[0]}' -> '{arc[1]}'"):
        oracle_solve(parent, request, matrix, config, publication_mode=True)
    result = plan_exact_preservation_first_repair(
        parent,
        request,
        matrix,
        day_route_config=config,
        publication_mode=True,
    )
    assert result.status == "completed", result.failure_reasons
    assert result.search_complete is True
    assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
    child = result.child_plan
    assert child is not None
    assert child.sequence == parent.sequence
    assert child.day_assignments == parent.day_assignments
    model = oracle_model(parent, request, matrix, publication_mode=True)
    solution = RepairSolution(
        selected_stop_ids=child.sequence,
        day_assignments=child.day_assignments,
        lodging_assignments=child.lodging_assignments,
        route_ids_by_day=child.route_ids_by_day,
        metadata={"day_sequences": _day_sequences(child)},
    )
    violations, travel = oracle_feasibility(model, request, matrix, config, solution)
    assert not violations
    assert oracle_vector(model, solution, travel)[:4] == (0, 0, 0, 0)


RADII = (
    "same_stop_time_shift",
    "same_day_replacement",
    "adjacent_day_move",
    "hotel_preserving_reroute",
    "hotel_changing_repair",
)


@pytest.mark.parametrize("radius", RADII)
@pytest.mark.parametrize("seed", range(40))
def test_radius_restricted_milp_matches_radius_oracle(seed, radius):
    from _exact_preservation_fixtures import radius_fixture

    from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair
    from itinerary_system.repair.neighborhood import RepairRadius

    parent, request, matrix, config = radius_fixture(seed)
    publication_mode = config.strict_route_matrix
    expected, _ = oracle_solve(parent, request, matrix, config, publication_mode, RepairRadius(radius))
    result = plan_exact_preservation_first_repair(
        parent,
        request,
        matrix,
        day_route_config=config,
        publication_mode=publication_mode,
        radius=RepairRadius(radius),
    )
    if expected is None:
        assert result.status == "failed" and result.search_complete is True, (seed, result.failure_reasons)
        return
    assert result.status == "completed", (seed, result.failure_reasons)
    child = result.child_plan
    solution = RepairSolution(
        selected_stop_ids=child.sequence,
        day_assignments=child.day_assignments,
        lodging_assignments=child.lodging_assignments,
        route_ids_by_day=child.route_ids_by_day,
        metadata={"day_sequences": _day_sequences(child)},
    )
    model = oracle_model(parent, request, matrix, publication_mode, RepairRadius(radius))
    violations, travel = oracle_feasibility(model, request, matrix, config, solution)
    assert not violations, (seed, radius, violations)
    assert oracle_vector(model, solution, travel) == pytest.approx(expected, abs=1e-6, rel=0), (seed, radius)
