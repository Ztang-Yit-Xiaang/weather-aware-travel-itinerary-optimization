"""Fast solver lifecycle checks beyond the independent seeded oracle."""

from dataclasses import replace

from itinerary_system.plans import compute_plan_diff
from itinerary_system.repair.day_route_solver import DayRouteSolverConfig
from itinerary_system.repair.exact_baselines import plan_full_reoptimization
from itinerary_system.repair.exact_preservation_milp import (
    EXACT_PRESERVATION_FIRST_REPAIR,
    HighsBackend,
    plan_exact_preservation_first_repair,
)
from itinerary_system.repair_planner import RepairRequest
from itinerary_system.research_artifacts import PlanArtifactV2
from itinerary_system.routing import RouteMatrix, RouteMatrixCell


def parent_plan() -> PlanArtifactV2:
    return PlanArtifactV2(
        plan_id="parent_exact",
        source_run_id="run_parent_exact",
        planning_request_id="request_parent_exact",
        catalog_snapshot_id="catalog_exact",
        context_snapshot_id="context_exact",
        selected_stops=(
            {"stop_id": "outdoor", "name": "Outdoor", "day": 1, "lodging_id": "hotel", "utility": 8},
            {"stop_id": "museum", "name": "Museum", "day": 1, "lodging_id": "hotel", "utility": 7},
        ),
        day_assignments={"outdoor": 1, "museum": 1},
        sequence=("outdoor", "museum"),
        lodging_assignments={"1": "hotel"},
        ordered_days=({"day": 1, "stop_ids": ("outdoor", "museum")},),
        route_ids_by_day={1: "route_parent"},
        created_at="2026-07-13T00:00:00+00:00",
    )


def request() -> RepairRequest:
    return RepairRequest(
        request_id="repair_exact",
        baseline_route=parent_plan().selected_stops,
        user_intent="repair weather disruption",
        confirmed_constraints={
            "parent_plan_id": "parent_exact",
            "affected_days": (1,),
            "weather_risk_overrides": {"outdoor": 0.95},
            "weather_feasible": {"outdoor": False},
        },
        candidate_pois=({"stop_id": "indoor", "name": "Indoor", "day": 1, "lodging_id": "hotel", "utility": 6},),
    )


def matrix() -> RouteMatrix:
    ids = ("start", "outdoor", "museum", "indoor", "end")
    cells = {
        (origin, destination): RouteMatrixCell(
            origin_id=origin,
            destination_id=destination,
            distance_m=5000,
            duration_s=300,
            provider="unit",
            road_validated=True,
        )
        for origin in ids
        for destination in ids
        if origin != destination
    }
    return RouteMatrix(matrix_id="matrix_exact", context_snapshot_id="context_exact", entity_ids=ids, cells=cells)


def config() -> DayRouteSolverConfig:
    return DayRouteSolverConfig(
        max_day_minutes=240,
        default_visit_minutes=30,
        start_anchor_by_day={1: "start"},
        end_anchor_by_day={1: "end"},
        strict_route_matrix=True,
    )


def solve(**kwargs):
    return plan_exact_preservation_first_repair(
        parent_plan(),
        request(),
        matrix(),
        day_route_config=config(),
        publication_mode=True,
        **kwargs,
    )


def test_certified_child_has_diff_and_baseline_provenance():
    result = solve()
    assert result.status == "completed"
    assert result.method_id == EXACT_PRESERVATION_FIRST_REPAIR
    assert result.search_complete
    assert result.child_plan is not None
    assert result.diff_record is not None
    assert result.diff_record["parent_plan_id"] == parent_plan().plan_id
    assert result.child_plan.source_run_id == "repair_exact:exact_preservation_first_repair"
    assert result.child_plan.created_at == parent_plan().created_at
    assert "outdoor" not in result.child_plan.sequence
    assert "museum" in result.child_plan.sequence
    assert result.decision_records[-1].selected
    assert result.planner_run.solver_backend == "highs_lexicographic_milp"
    assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"

    full = plan_full_reoptimization(
        parent_plan(),
        request(),
        matrix(),
        day_route_config=config(),
        publication_mode=True,
    )
    assert full.status == "completed"
    assert full.child_plan is not None
    repair_diff = compute_plan_diff(parent_plan(), result.child_plan)
    full_diff = compute_plan_diff(parent_plan(), full.child_plan)
    assert repair_diff.weighted_edit_cost <= full_diff.weighted_edit_cost


def test_evaluator_rejection_cuts_assignment_and_restarts_all_stages():
    seen = []

    def evaluate(child):
        key = (child.sequence, child.day_assignments, child.lodging_assignments)
        assert key not in seen
        seen.append(key)
        return len(seen) > 1

    result = solve(evaluator=evaluate)
    assert result.status == "completed"
    assert result.search_complete
    assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
    assert len(seen) == 2
    assert seen[0] != seen[1]
    assert result.candidate_count == 2
    assert len(result.decision_records) == 2
    assert result.decision_records[0].violations == ("evaluation_ineligible",)
    assert not result.decision_records[0].selected
    assert not result.decision_records[0].feasible
    assert result.decision_records[0].candidate_id != result.decision_records[1].candidate_id
    assert result.decision_records[1].selected


def test_no_good_limit_never_certifies_rejected_child():
    result = solve(evaluator=lambda child: False, max_no_good_cuts=2)
    assert result.status == "failed"
    assert not result.search_complete
    assert result.failure_reasons == ("no_good_limit_reached",)
    assert len(result.decision_records) == 3
    assert result.candidate_count == 3
    assert all(record.violations == ("evaluation_ineligible",) for record in result.decision_records)
    assert all(not record.selected for record in result.decision_records)
    assert result.child_plan is None
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"


def test_time_limit_never_certifies():
    result = solve(time_limit_s=1e-9)
    assert result.status == "failed"
    assert not result.search_complete
    assert result.failure_reasons == ("solver_time_limit",)
    assert "time limit" in result.planner_run.solver_status_raw.lower()
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"


def test_proven_infeasibility_is_complete_without_certificate():
    blocked = replace(request(), confirmed_constraints={**request().confirmed_constraints, "budget_limit": -1})
    result = plan_exact_preservation_first_repair(parent_plan(), blocked, matrix(), day_route_config=config())
    assert result.status == "failed"
    assert result.search_complete
    assert result.child_plan is None
    assert result.failure_reasons == ("no_feasible_complete_candidate",)
    assert result.planner_run.solver_status_raw == "Infeasible"
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"


def test_strict_mode_fails_closed_on_ineligible_candidate_arc():
    routes = matrix()
    arc = ("museum", "indoor")
    routes = replace(routes, cells={**routes.cells, arc: replace(routes.cell(*arc), road_validated=False)})
    result = plan_exact_preservation_first_repair(
        parent_plan(),
        request(),
        routes,
        day_route_config=config(),
        publication_mode=True,
    )
    assert result.status == "failed"
    assert not result.search_complete
    assert result.child_plan is None
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"
    assert len(result.failure_reasons) == 1
    assert result.failure_reasons[0].startswith("RouteMatrixNotPublicationEligible:")
    assert "'museum' -> 'indoor'" in result.failure_reasons[0]


def test_backend_contract_exception_is_incomplete():
    class BrokenBackend:
        def solve(self, program, objective, time_limit_s):
            raise RuntimeError("backend contract failure")

    result = solve(backend=BrokenBackend())
    assert not result.search_complete
    assert result.failure_reasons == ("RuntimeError:backend contract failure",)
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"


def test_later_stage_infeasibility_is_incomplete():
    class LaterInfeasibleBackend:
        calls = 0

        def solve(self, program, objective, time_limit_s):
            self.calls += 1
            status, values = HighsBackend().solve(program, objective, time_limit_s)
            return ("Infeasible" if self.calls == 2 else status), values

    backend = LaterInfeasibleBackend()
    result = solve(backend=backend)
    assert backend.calls == 2
    assert result.status == "failed"
    assert not result.search_complete
    assert result.child_plan is None
    assert result.failure_reasons == ("solver_numerical_failure",)
    assert result.planner_run.solver_status_raw == "Infeasible"
    assert result.planner_run.solver_certification == "NO_CERTIFICATE"
    assert result.planner_run.optimality_gap is None


def test_stage_bounds_use_rounded_integer_values(monkeypatch):
    import itinerary_system.repair.exact_preservation_milp as module

    expected = {}
    bounds = []
    original_row = module._Program.row

    def row(program, expression, lower=-float("inf"), upper=float("inf")):
        if id(expression) in expected:
            assert upper == expected[id(expression)]
            bounds.append(upper)
        original_row(program, expression, lower, upper)

    class PerturbedBackend:
        def solve(self, program, objective, time_limit_s):
            status, values = HighsBackend().solve(program, objective, time_limit_s)
            if status == "Optimal":
                for index, integer in enumerate(program.integer):
                    if integer:
                        values[index] += 1e-7 if index % 2 else -1e-7
                expected[id(objective)] = sum(
                    coefficient * round(values[index]) for index, coefficient in objective.items()
                )
            return status, values

    monkeypatch.setattr(module._Program, "row", row)
    result = solve(backend=PerturbedBackend())
    assert result.status == "completed", result.failure_reasons
    assert len(bounds) == 5
    assert result.search_complete
    assert result.planner_run.solver_certification == "OPTIMALITY_CERTIFIED"
    assert result.planner_run.optimality_gap == 0.0


def test_self_recheck_violation_is_rejected(monkeypatch):
    import itinerary_system.repair.exact_preservation_milp as module

    original = module._recheck
    calls = []

    def recheck(*args):
        violations, travel = original(*args)
        calls.append(1)
        return (violations + ["injected_schedule_violation"] if len(calls) == 1 else violations), travel

    monkeypatch.setattr(module, "_recheck", recheck)
    result = solve()
    assert result.status == "completed"
    assert len(result.decision_records) == 2
    assert result.decision_records[0].violations == ("injected_schedule_violation",)
    assert not result.decision_records[0].selected
    assert result.decision_records[1].selected
