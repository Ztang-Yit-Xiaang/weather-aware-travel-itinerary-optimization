"""Audit findings 3, 5 and 8: route windows, tolerated certificates and the enumeration bound."""

import heapq
from itertools import product

from _exact_preservation_fixtures import seeded_fixture

from itinerary_system.repair.day_route_solver import DayRouteSolverConfig, evaluate_route_sequence
from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair
from itinerary_system.repair.lexicographic import ObjectiveTolerances
from itinerary_system.repair.progressive import _ranked_choices
from itinerary_system.routing import RouteMatrix, RouteMatrixCell


def _window(latest):
    return {
        "schema_version": "stop-time-window-constraint-v1",
        "earliest_arrival": None,
        "latest_departure": latest,
        "early_arrival_policy": "wait_until_earliest_arrival",
        "latest_departure_semantics": "departure_after_visit",
    }


def _check(latest):
    matrix = RouteMatrix(
        matrix_id="m",
        context_snapshot_id="c",
        entity_ids=("start", "a"),
        cells={("start", "a"): RouteMatrixCell("start", "a", 1000, 600, provider="unit", road_validated=True)},
    )
    stop = {"stop_id": "a", "visit_duration_minutes": 30, "time_window_constraint": _window(latest)}
    config = DayRouteSolverConfig(day_start_time="09:00", start_anchor_by_day={1: "start"})
    return evaluate_route_sequence(matrix, day=1, stop_sequence=("a",), stop_records=(stop,), config=config)


def test_route_recheck_enforces_required_latest_departure():
    # 09:00 start, 10 minutes driving, 30 minutes visiting: departure at 09:40.
    assert "time_window_latest_departure_exceeded:a" in _check("09:39").violations
    assert _check("09:40").feasible


def _completed_seed():
    for seed in range(40):
        parent, request, matrix, config = seeded_fixture(seed)
        result = plan_exact_preservation_first_repair(parent, request, matrix, day_route_config=config)
        if result.status == "completed":
            return parent, request, matrix, config
    raise AssertionError("no completed fixture")


def test_positive_stage_tolerance_is_not_an_optimality_certificate():
    parent, request, matrix, config = _completed_seed()
    exact = plan_exact_preservation_first_repair(parent, request, matrix, day_route_config=config)
    tolerated = plan_exact_preservation_first_repair(
        parent, request, matrix, day_route_config=config, tolerances=ObjectiveTolerances(default_fixed_tolerance=1.0)
    )
    assert exact.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
    assert exact.planner_run.optimality_gap == 0.0
    assert tolerated.status == "completed"
    assert tolerated.planner_run.solver_certification == "FEASIBILITY_CERTIFIED"
    assert tolerated.planner_run.optimality_gap is None


def _rank(choice):
    changed = [index for index in choice if index >= 0]
    return (len(changed), sum(changed), choice)


def test_joint_enumeration_over_the_bound_matches_brute_force_order():
    days = [(-1, 0)] * 17  # 2**17 combinations exceed MAX_JOINT_ENUMERATION.
    brute = heapq.nsmallest(300, (c for c in product(*days) if sum(i >= 0 for i in c) >= 2), key=_rank)
    assert _ranked_choices(days, _rank, 300) == brute


def test_joint_enumeration_under_the_bound_is_unchanged():
    days = [(-1, 0, 1), (-1, 0), (-1, 0, 1)]
    brute = heapq.nsmallest(5, (c for c in product(*days) if sum(i >= 0 for i in c) >= 2), key=_rank)
    assert _ranked_choices(days, _rank, 5) == brute
