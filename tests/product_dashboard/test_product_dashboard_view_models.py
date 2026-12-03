from __future__ import annotations

from types import SimpleNamespace

import pytest

from itinerary_system.product_dashboard_adapter import load_product_dashboard_source
from itinerary_system.product_dashboard_view_models import (
    _repair_summary,
    build_product_dashboard_view_model,
)


def test_customer_and_research_views_share_one_artifact_model(product_run_factory) -> None:
    model = build_product_dashboard_view_model(load_product_dashboard_source(product_run_factory()))

    assert model["repair"]["status"] == "Eligible repair"
    assert model["timeline"][0]["states"] == ["unchanged"]
    assert {"affected", "changed"} <= set(model["timeline"][1]["states"])
    assert model["research"]["lineage"]["parent_plan_id"] == "parent"
    assert model["research"]["lineage"]["child_plan_id"] == "child"
    assert model["interaction"]["enabled"] is False


def test_exact_failures_have_reasons_and_never_receive_ranks(product_run_factory) -> None:
    model = build_product_dashboard_view_model(load_product_dashboard_source(product_run_factory()))
    exact = next(row for row in model["alternatives"] if row["method_id"] == "context_blind_solver")

    assert exact["display_status"] == "Exact search incomplete"
    assert "candidate_limit_exceeded" in exact["failure_reason"]
    assert exact["ranking_eligible"] is False
    assert "rank" not in exact


def test_comparison_metrics_keep_owner_and_directionality(product_run_factory) -> None:
    model = build_product_dashboard_view_model(load_product_dashboard_source(product_run_factory()))
    metrics = {metric["id"]: metric for metric in model["comparison"]}

    assert metrics["weighted_edit_cost"]["owner"] == "plan_diff"
    assert metrics["weighted_edit_cost"]["direction"] == "lower"
    assert metrics["utility_retained"]["owner"] == "independent_evaluator"
    assert metrics["route_validity"]["child"]["value"] == "1/1"


def test_map_has_original_repaired_and_text_alternative(product_run_factory) -> None:
    model = build_product_dashboard_view_model(load_product_dashboard_source(product_run_factory()))

    assert model["map"]["parent"]["segments"]
    assert model["map"]["child"]["segments"]
    assert model["map"]["evidence"]["label"] == "Weather Deterioration"
    assert model["map"]["child"]["stops"][1]["ownership_strength"] == "preferred"
    assert "Day 2 (affected)" in model["map_alternative"]


def test_missing_evaluator_metric_remains_unavailable_not_zero(
    product_run_factory,
) -> None:
    model = build_product_dashboard_view_model(
        load_product_dashboard_source(
            product_run_factory(
                certificate_updates={
                    "metrics": {
                        "preservation_rate": 0.5,
                        "utility_retained": None,
                        "weather_risk_delta": None,
                    }
                }
            )
        )
    )
    metrics = {metric["id"]: metric for metric in model["comparison"]}

    assert metrics["utility_retained"]["child"]["value"] is None
    assert metrics["utility_retained"]["child"]["state"] == "unavailable"
    assert {"null_metric", "unavailable_metric"} <= {state["id"] for state in model["truth_states"]}


@pytest.mark.parametrize(
    ("added", "removed", "expected"),
    [
        (["point_lobos_state_natural_reserve"], [], "Added Point Lobos State Natural Reserve."),
        ([], ["bixby_creek_bridge_viewpoint"], "Removed Bixby Creek Bridge Viewpoint."),
        (
            ["pfeiffer_big_sur_state_park"],
            ["bixby_creek_bridge_viewpoint"],
            "Replaced Bixby Creek Bridge Viewpoint with Pfeiffer Big Sur State Park.",
        ),
        ([], [], "The artifact records no stop changes."),
    ],
)
def test_repair_summary_uses_actual_added_and_removed_stops(added, removed, expected) -> None:
    bundle = SimpleNamespace(
        diff={
            "added_stops": [{"stop_id": stop, "day": 5} for stop in added],
            "deleted_stops": [{"stop_id": stop, "day": 5} for stop in removed],
        },
        certificate={"eligible": True},
        metrics={},
    )
    summary = _repair_summary(bundle)
    assert summary["result"] == expected
    assert summary["status"] == "Eligible repair"
    assert len(summary["changed"]["added"]) == len(added)
    assert len(summary["changed"]["removed"]) == len(removed)


def test_repair_summary_describes_day_moves_without_membership_changes() -> None:
    bundle = SimpleNamespace(
        diff={"day_moves": [{"stop_id": "golden_gate_bridge", "from_day": 1, "to_day": 2}]},
        certificate={"eligible": True},
        metrics={},
    )
    summary = _repair_summary(bundle)
    assert summary["result"] == "Moved Golden Gate Bridge from Day 1 to Day 2."
    assert summary["changed"]["added"] == summary["changed"]["removed"] == []
