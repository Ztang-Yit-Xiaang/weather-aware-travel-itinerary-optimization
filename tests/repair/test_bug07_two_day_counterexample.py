from __future__ import annotations

from itertools import product
from pathlib import Path
from types import SimpleNamespace

from itinerary_system.plans.repository import PlanRepository
from itinerary_system.repair import DayRouteSolverConfig, ProgressiveRepairController, RepairRadius
from itinerary_system.repair.day_route_solver import solve_day_route_subproblem
from itinerary_system.repair.master_model import RepairModel, RepairSolution, build_repair_master_model
from itinerary_system.repair.neighborhood import REPAIR_RADIUS_ORDER, build_repair_neighborhood
from itinerary_system.repair.progressive import _generate_candidates
from itinerary_system.research_artifacts import PlanArtifactV2
from itinerary_system.routing import RouteMatrix, RouteMatrixCell


def parent_plan() -> PlanArtifactV2:
    # An overlong visit on each day makes unchanged/appended routes locally
    # infeasible. Replacing X or Y is feasible; the other day stays untouched.
    stops = tuple(
        {
            "stop_id": stop_id,
            "name": stop_id,
            "day": day,
            "stop_order": order,
            "lodging_id": f"hotel_{day}",
            "visit_duration_minutes": 300 if order == 1 else 30,
        }
        for day, ids in ((1, ("X", "a")), (2, ("Y", "b")))
        for order, stop_id in enumerate(ids, start=1)
    )
    return PlanArtifactV2(
        plan_id="parent_bug07",
        source_run_id="run_parent",
        planning_request_id="request_bug07",
        catalog_snapshot_id="catalog_bug07",
        context_snapshot_id="context_bug07",
        selected_stops=stops,
        day_assignments={stop["stop_id"]: stop["day"] for stop in stops},
        sequence=tuple(stop["stop_id"] for stop in stops),
        lodging_assignments={"1": "hotel_1", "2": "hotel_2"},
        route_ids_by_day={1: "route_1", 2: "route_2"},
        created_at="2026-12-01T00:00:00+00:00",
    )


def repair_request() -> SimpleNamespace:
    return SimpleNamespace(
        request_id="repair_bug07",
        parent_plan_id="parent_bug07",
        allowed_radii=REPAIR_RADIUS_ORDER,
        confirmed_constraints={"affected_days": (1, 2)},
        candidate_pois=tuple(
            {
                "stop_id": f"indoor_{day}_{option}",
                "name": f"Indoor {day} {option}",
                "day": day,
                "stop_order": 1,
                "lodging_id": f"hotel_{day}",
                "visit_duration_minutes": 30,
            }
            for day in (1, 2)
            for option in (1, 2)
        ),
    )


def route_matrix() -> RouteMatrix:
    entities = (
        "X",
        "a",
        "Y",
        "b",
        "indoor_1_1",
        "indoor_1_2",
        "indoor_2_1",
        "indoor_2_2",
        "start_1",
        "end_1",
        "start_2",
        "end_2",
    )
    return RouteMatrix(
        matrix_id="matrix_bug07",
        context_snapshot_id="context_bug07",
        entity_ids=entities,
        cells={
            (origin, destination): RouteMatrixCell(
                origin_id=origin,
                destination_id=destination,
                distance_m=1000.0,
                duration_s=300.0,
                provider="unit",
                road_validated=True,
            )
            for origin, destination in product(entities, repeat=2)
        },
    )


def day_route_config() -> DayRouteSolverConfig:
    return DayRouteSolverConfig(
        max_day_minutes=120,
        day_start_time="09:00",
        default_visit_minutes=30,
        start_anchor_by_day={1: "start_1", 2: "start_2"},
        end_anchor_by_day={1: "end_1", 2: "end_2"},
    )


def day_sequence(plan: PlanArtifactV2, day: int) -> tuple[str, ...]:
    return tuple(stop_id for stop_id in plan.sequence if plan.day_assignments[stop_id] == day)


class TwoDayGateEvaluator:
    def evaluate(self, child_plan: PlanArtifactV2) -> dict[str, object]:
        # Eligibility depends solely on stop membership on each problem day.
        eligible = "X" not in day_sequence(child_plan, 1) and "Y" not in day_sequence(child_plan, 2)
        return {
            "plan_id": child_plan.plan_id,
            "comparison_eligibility": "eligible" if eligible else "ineligible",
            "evaluation_status": "PASSED" if eligible else "FAILED",
        }


def full_model(parent: PlanArtifactV2, matrix: RouteMatrix) -> RepairModel:
    request = repair_request()
    neighborhood = build_repair_neighborhood(parent, request, RepairRadius.FULL_REOPTIMIZATION)
    return build_repair_master_model(parent, request, neighborhood, matrix)


def is_joint(candidate: RepairSolution) -> bool:
    return str(candidate.metadata.get("candidate_id", "")).startswith("day_route_joint:")


def test_one_day_candidates_are_rejected_and_joint_candidates_change_both_days() -> None:
    parent, matrix = parent_plan(), route_matrix()
    model = full_model(parent, matrix)
    results, candidates = _generate_candidates(model, matrix, day_route_config())
    assert {result.day for result in results} == {1, 2}
    assert all(len(result.feasible_candidates) == 2 for result in results)
    singles = [candidate for candidate in candidates if not is_joint(candidate)]
    joints = [candidate for candidate in candidates if is_joint(candidate)]
    assert (len(singles), len(joints)) == (4, 4)
    evaluator = TwoDayGateEvaluator()
    assert evaluator.evaluate(parent)["comparison_eligibility"] == "ineligible"
    for candidate in joints:
        assert not model.validate_solution(candidate)
        child = model.extract_plan(candidate)
        for day in (1, 2):
            assert day_sequence(child, day) != day_sequence(parent, day)
        assert evaluator.evaluate(child)["comparison_eligibility"] == "eligible"
    for candidate in singles:
        sequences = candidate.metadata["day_sequences"]
        assert len(sequences) == 1
        changed_day = int(next(iter(sequences)))
        assert not model.validate_solution(candidate)
        child = model.extract_plan(candidate)
        assert day_sequence(child, changed_day) != day_sequence(parent, changed_day)
        for other_day in {1, 2} - {changed_day}:
            assert day_sequence(child, other_day) == day_sequence(parent, other_day)
            assert tuple(stop for stop in child.selected_stops if stop["day"] == other_day) == tuple(
                stop for stop in parent.selected_stops if stop["day"] == other_day
            )
            assert child.route_ids_by_day[other_day] == parent.route_ids_by_day[other_day]
        assert evaluator.evaluate(child)["comparison_eligibility"] == "ineligible"


def test_exhaustive_joint_day_oracle_finds_eligible_plans() -> None:
    parent, matrix = parent_plan(), route_matrix()
    model = full_model(parent, matrix)
    per_day = tuple(
        solve_day_route_subproblem(model, matrix, day=day, config=day_route_config()).feasible_candidates
        for day in (1, 2)
    )
    evaluator = TwoDayGateEvaluator()
    product_size = eligible_count = 0
    for candidates in product(*per_day):
        product_size += 1
        sequences = {str(candidate.day): candidate.stop_sequence for candidate in candidates}
        assignments = {stop_id: candidate.day for candidate in candidates for stop_id in candidate.stop_sequence}
        solution = RepairSolution(
            selected_stop_ids=tuple(assignments),
            day_assignments=assignments,
            lodging_assignments=dict(parent.lodging_assignments),
            route_ids_by_day={
                candidate.day: candidate.repair_solution.route_ids_by_day[candidate.day] for candidate in candidates
            },
            metadata={"day_sequences": sequences},
        )
        assert not model.validate_solution(solution)
        child = model.extract_plan(solution, child_plan_id=f"joint_{product_size}")
        for day in (1, 2):
            assert day_sequence(child, day) == sequences[str(day)]
            assert day_sequence(child, day) != day_sequence(parent, day)
        eligible_count += evaluator.evaluate(child)["comparison_eligibility"] == "eligible"
    counts = (tuple(len(candidates) for candidates in per_day), product_size, eligible_count)
    print(f"BUG-07 per-day feasible candidates={counts[0]}, product size={counts[1]}, eligible joint plans={counts[2]}")
    assert counts == ((2, 2), 4, 4), f"per-day candidates, product size, eligible joint plans: {counts}"


def test_progressive_repair_fixes_two_days_at_once(tmp_path: Path) -> None:
    """2026-12-01 audit BUG-07: before joint day candidates, every radius failed on this trip.

    Now the smallest radius that holds both days accepts a joint child, and only after the
    one-day candidates (smaller edits) were evaluated and rejected.
    """
    repository = PlanRepository(tmp_path / "plans")
    repository.save(parent_plan())
    outcome = ProgressiveRepairController(
        plan_repository=repository,
        route_matrix=route_matrix(),
        evaluator=TwoDayGateEvaluator(),
        day_route_config=day_route_config(),
    ).repair_progressively(repair_request())
    assert outcome.status == "accepted", [attempt.failure_reasons for attempt in outcome.attempts]
    child = outcome.child_plan
    assert child is not None
    assert "X" not in day_sequence(child, 1) and "Y" not in day_sequence(child, 2)
    accepted = outcome.attempts[-1]
    assert accepted.radius == outcome.accepted_radius
    assert accepted.radius != RepairRadius.FULL_REOPTIMIZATION
    records = accepted.candidate_evaluations
    assert records[-1].eligible and str(records[-1].candidate_id).startswith("day_route_joint:")
    # Every one-day candidate was tried first and rejected: smaller edits still come first.
    one_day = [record for record in records if not str(record.candidate_id).startswith("day_route_joint:")]
    assert len(one_day) == 4 and not any(record.eligible for record in one_day)
    assert records.index(one_day[-1]) < len(records) - 1
    assert repository.load(child.plan_id).plan_id == child.plan_id


def test_joint_candidates_stay_bounded_on_a_long_trip() -> None:
    from itinerary_system.repair.progressive import MAX_JOINT_CANDIDATES, _joint_day_candidates

    parent, matrix = parent_plan(), route_matrix()
    model = full_model(parent, matrix)
    result = solve_day_route_subproblem(model, matrix, day=1, config=day_route_config())
    # Ten days of the same options: 4**10 combinations before the per-day cap shrinks them.
    many = [SimpleNamespace(feasible_candidates=result.feasible_candidates * 2)] * 10
    assert len(_joint_day_candidates(model, many)) <= MAX_JOINT_CANDIDATES
