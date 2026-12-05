"""Audit findings 2 and 6: the evaluator checks the budget and empty anchored days on its own."""

from __future__ import annotations

from dataclasses import replace

from test_plan_evaluator import cell, plan, planner_run, route_matrix

from itinerary_system.evaluation import PlanEvaluator, PlanEvaluatorConfig


def _evaluator(matrix=None, **config):
    settings = {
        "start_anchor_by_day": {1: "hotel_start"},
        "end_anchor_by_day": {1: "hotel_end"},
        "max_day_minutes": 120,
        **config,
    }
    return PlanEvaluator(
        route_matrix=matrix or route_matrix(),
        planner_runs={"run_verify_001": planner_run()},
        config=PlanEvaluatorConfig(**settings),
    )


def _costed(costs, *, reported=None):
    base = plan()
    stops = tuple(
        {**stop, "estimated_cost": cost} if cost is not None else stop
        for stop, cost in zip(base.selected_stops, costs, strict=True)
    )
    metrics = {} if reported is None else {"total_cost": reported}
    return replace(base, selected_stops=stops, modeled_metrics=metrics)


def _codes(findings):
    return {finding.code for finding in findings}


def test_understated_modeled_total_cannot_pass_the_budget():
    certificate = _evaluator(budget_limit=50).evaluate_final_plan(_costed((30, 30), reported=10))
    assert "budget_exceeded" in _codes(certificate.failures)


def test_budget_within_limit_passes_and_uncosted_stops_are_named():
    certificate = _evaluator(budget_limit=50).evaluate_final_plan(_costed((30, None)))
    assert "budget_exceeded" not in _codes(certificate.failures)
    warning = next(w for w in certificate.warnings if w.code == "budget_stop_cost_missing")
    assert warning.evidence_refs == ("poi_b",)


def test_anchored_day_without_lodging_or_stops_is_still_driven():
    # Day 2 has anchors but no hotel and no stops, like a last day driven to the airport.
    slow = replace(
        route_matrix(),
        cells={**route_matrix().cells, ("hotel_end", "airport"): cell("hotel_end", "airport", 200)},
    )
    two_days = {
        "start_anchor_by_day": {1: "hotel_start", 2: "hotel_end"},
        "end_anchor_by_day": {1: "hotel_end", 2: "airport"},
    }
    certificate = _evaluator(slow, **two_days).evaluate_final_plan(plan())
    assert certificate.comparison_eligibility == "ineligible"
    assert any(
        "2" in finding.evidence_refs or "day 2" in finding.message.lower() or "Day 2" in finding.message
        for finding in certificate.failures
    ), [(f.code, f.message) for f in certificate.failures]
