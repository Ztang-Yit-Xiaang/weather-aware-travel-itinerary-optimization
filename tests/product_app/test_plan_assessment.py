"""Independent numeric and lifecycle contracts for saved-plan assessments."""

import json
import socket
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from itinerary_system.evaluation import PlanEvaluator, PlanEvaluatorConfig
from itinerary_system.plans import PlanDiffBuilder
from itinerary_system.product_app.draft_compiler import FrozenDraftCompiler
from itinerary_system.product_app.product_demo import load_product_demo_package
from itinerary_system.product_app.registry import ProductRunRegistry
from itinerary_system.product_app.service import ProductService
from itinerary_system.product_dashboard_view_models import build_plan_assessment
from itinerary_system.research_artifacts import PlanArtifactV2, PlannerRun, stable_content_hash
from itinerary_system.routing import RouteMatrix, RouteMatrixCell

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "california_coast_coherent_demo_v1"
BIXBY = "bixby_creek_bridge_viewpoint"
PFEIFFER = "pfeiffer_big_sur_state_park"


def _plan(plan_id="parent", *, risks=(0.1, 0.3, 0.5, 0.7), parent_id=None, context="assessment_context"):
    stops = tuple(
        {
            "stop_id": stop_id,
            "day": index // 2 + 1,
            "stop_order": index % 2 + 1,
            "visit_duration_minutes": 30,
            "weather_risk": risk,
        }
        for index, (stop_id, risk) in enumerate(zip(("a", "b", "c", "d"), risks, strict=True))
    )
    return PlanArtifactV2(
        plan_id=plan_id,
        parent_plan_id=parent_id,
        source_run_id=f"run_{plan_id}",
        planning_request_id=f"request_{plan_id}",
        catalog_snapshot_id="assessment_catalog",
        context_snapshot_id=context,
        selected_stops=stops,
        sequence=("a", "b", "c", "d"),
        day_assignments={stop["stop_id"]: stop["day"] for stop in stops},
        ordered_days=({"day": 1, "stop_ids": ("a", "b")}, {"day": 2, "stop_ids": ("c", "d")}),
        route_ids_by_day={1: "route_day_1", 2: "route_day_2"},
        created_at="2026-11-07T00:00:00+00:00",
    )


def _certificate(parent, plan):
    """Evaluate real artifacts against an injected local road matrix, without providers."""
    cells = {}
    for day in plan.ordered_days:
        path = (f"start_{day['day']}", *day["stop_ids"], f"end_{day['day']}")
        for origin, destination in zip(path, path[1:], strict=False):
            cells[origin, destination] = RouteMatrixCell(
                origin_id=origin,
                destination_id=destination,
                distance_m=1000,
                duration_s=60,
                provider="unit",
                road_validated=True,
                fallback_used=False,
            )
    run = PlannerRun(
        run_id=plan.source_run_id,
        planning_request_id=plan.planning_request_id,
        catalog_snapshot_id=plan.catalog_snapshot_id,
        context_snapshot_id=plan.context_snapshot_id,
        planner_specification_id="assessment-test",
        method_requested="deterministic_context_aware_heuristic",
        method_executed="deterministic_context_aware_heuristic",
        execution_status="COMPLETED",
        solver_certification="HEURISTIC_ONLY",
        result_plan_id=plan.plan_id,
    )
    return (
        PlanEvaluator(
            route_matrix=RouteMatrix(
                matrix_id=f"matrix_{plan.plan_id}",
                context_snapshot_id=plan.context_snapshot_id,
                entity_ids=(),
                cells=cells,
            ),
            planner_runs={run.run_id: run},
            config=PlanEvaluatorConfig(
                start_anchor_by_day={day["day"]: f"start_{day['day']}" for day in plan.ordered_days},
                end_anchor_by_day={day["day"]: f"end_{day['day']}" for day in plan.ordered_days},
                require_lodging_assignments=False,
                enforce_opening_windows=False,
            ),
            reference_plan=parent,
        )
        .evaluate_final_plan(plan)
        .to_record()
    )


def _inputs(parent=None, plan=None):
    parent = parent if parent is not None else _plan()
    plan = plan if plan is not None else replace(parent, plan_id="child", parent_plan_id=parent.plan_id)
    diff = PlanDiffBuilder(allow_snapshot_transition=parent.context_snapshot_id != plan.context_snapshot_id).diff(
        parent, plan
    )
    return parent.to_record(), plan.to_record(), diff.to_record(), _certificate(parent, plan)


def _assert_identity(assessment, parent, plan, diff, certificate):
    assert assessment["schema_version"] == "plan-assessment-v1"
    assert assessment["source_scope"] == "saved_plan_context"
    assert assessment["plan_id"] == plan["plan_id"]
    assert assessment["plan_content_hash"] == plan["content_hash"]
    assert assessment["parent_plan_id"] == parent["plan_id"]
    assert assessment["parent_plan_content_hash"] == parent["content_hash"]
    assert assessment["context_snapshot_id"] == plan["context_snapshot_id"]
    assert assessment["certificate_id"] == certificate["certificate_id"]
    assert assessment["certificate_content_hash"] == certificate["content_hash"]
    assert assessment["certificate"] == certificate
    assert assessment["diff_id"] == diff["diff_id"]
    assert assessment["diff_content_hash"] == stable_content_hash(diff)
    assert assessment["content_hash"] == stable_content_hash(
        {key: value for key, value in assessment.items() if key != "content_hash"}
    )


def test_complete_weather_uses_raw_scores_without_changing_legacy_metrics_or_inputs():
    parent = _plan()
    child = _plan("child", risks=(0.2, 0.4, 0.6, 0.8), parent_id=parent.plan_id)
    inputs = _inputs(parent, child)
    before = deepcopy(inputs)

    assessment = build_plan_assessment(*inputs)

    _assert_identity(assessment, *inputs)
    assert inputs == before
    weather = assessment["weather"]
    assert weather["state"] == "complete"
    assert weather["total"] == pytest.approx(2.0)
    assert weather["mean"] == pytest.approx(0.5)
    assert weather["reference_mean"] == pytest.approx(0.4)
    assert weather["mean_change"] == pytest.approx(0.1)
    assert weather["known_stop_count"] == weather["stop_count"] == 4
    assert weather["missing_stop_ids"] == []
    assert weather["comparable"] is True
    # The evaluator's historical total-risk reduction retains its opposite sign/scale.
    assert inputs[3]["metrics"]["weather_risk_delta"] == pytest.approx(-0.4)
    assert assessment["certificate"]["metrics"] == before[3]["metrics"]


@pytest.mark.parametrize("risks,expected", [((0.1, 0.3, 0.5, 0.7), 0.0), ((0.0, 0.2, 0.4, 0.6), -0.1)])
def test_complete_same_context_different_plan_ids_preserve_zero_and_negative_changes(risks, expected):
    parent = _plan()
    child = _plan("different_plan", risks=risks, parent_id=parent.plan_id)
    weather = build_plan_assessment(*_inputs(parent, child))["weather"]
    assert weather["comparable"] is True
    assert weather["mean_change"] == pytest.approx(expected)


def test_shorter_plan_compares_means_rather_than_total_exposure():
    parent = _plan()
    child = replace(
        parent,
        plan_id="shorter_child",
        parent_plan_id=parent.plan_id,
        selected_stops=parent.selected_stops[1:],
        sequence=("b", "c", "d"),
        day_assignments={"b": 1, "c": 2, "d": 2},
        ordered_days=({"day": 1, "stop_ids": ("b",)}, {"day": 2, "stop_ids": ("c", "d")}),
        route_ids_by_day={1: "shorter_day_1", 2: "route_day_2"},
    )
    assessment = build_plan_assessment(*_inputs(parent, child))
    assert assessment["weather"]["total"] == pytest.approx(1.5)
    assert assessment["weather"]["mean"] == pytest.approx(0.5)
    assert assessment["weather"]["mean_change"] == pytest.approx(0.1)
    assert "weather_risk_delta" not in assessment["certificate"]["metrics"]
    assert assessment["preservation"]["rate"] == 3 / 4
    assert assessment["preservation"]["reference_stop_count"] == 4
    assert assessment["preservation"]["preserved_stop_count"] == 3


@pytest.mark.parametrize("invalid", [None, "0.2", True, -0.1, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("side", ["parent", "plan"])
def test_incomplete_raw_weather_never_fabricates_a_mean_or_comparison(invalid, side):
    parent = _plan(risks=(invalid, 0.3, 0.5, 0.7)) if side == "parent" else _plan()
    child = _plan("child", risks=(invalid, 0.3, 0.5, 0.7), parent_id=parent.plan_id)
    if side == "parent":
        child = _plan("child", parent_id=parent.plan_id)

    weather = build_plan_assessment(*_inputs(parent, child))["weather"]

    assert weather["comparable"] is False
    assert weather.get("mean_change") is None
    if side == "plan":
        assert weather["state"] == "partial"
        assert weather["known_stop_count"] == 3
        assert weather["stop_count"] == 4
        assert weather["missing_stop_ids"] == ["a"]
        assert weather.get("mean") is None
    else:
        assert weather["state"] == "complete"
        assert weather.get("reference_mean") is None


def test_absent_weather_is_unavailable_even_when_modeled_metrics_claim_a_score():
    parent = _plan()
    child = _plan("child", parent_id=parent.plan_id)
    child = replace(
        child,
        selected_stops=tuple(
            {key: value for key, value in stop.items() if key != "weather_risk"} for stop in child.selected_stops
        ),
        modeled_metrics={"weather_risk": 0.0, "weather_risk_delta": 1.0},
    )
    weather = build_plan_assessment(*_inputs(parent, child))["weather"]
    assert weather["state"] == "unavailable"
    assert weather["known_stop_count"] == 0
    assert weather["stop_count"] == 4
    assert weather["missing_stop_ids"] == ["a", "b", "c", "d"]
    assert weather.get("mean") is None
    assert weather.get("mean_change") is None
    assert weather["comparable"] is False


def test_off_sequence_records_cannot_inflate_weather_or_preservation():
    parent = _plan()
    extra = {"stop_id": "off_sequence", "day": 1, "weather_risk": 1000.0}
    child = replace(_plan("child", parent_id=parent.plan_id), selected_stops=parent.selected_stops + (extra,))
    assessment = build_plan_assessment(*_inputs(parent, child))
    assert assessment["weather"]["mean"] == pytest.approx(0.4)
    assert assessment["weather"]["total"] == pytest.approx(1.6)
    assert assessment["weather"]["stop_count"] == 4
    assert assessment["preservation"]["preserved_stop_count"] == 4
    assert assessment["preservation"]["reference_stop_count"] == 4
    assert assessment["preservation"]["rate"] == 1.0
    assert assessment["certificate"]["evaluation_status"] == "FAILED"


def test_missing_selected_stop_record_still_counts_toward_sequence_weather_coverage():
    plan = _plan()
    plan = replace(plan, selected_stops=plan.selected_stops[1:])
    inputs = _inputs(plan, plan)
    assessment = build_plan_assessment(*inputs)
    assert assessment["weather"]["state"] == "partial"
    assert assessment["weather"]["stop_count"] == 4
    assert assessment["weather"]["known_stop_count"] == 3
    assert assessment["weather"]["missing_stop_ids"] == ["a"]
    assert assessment["weather"].get("mean") is None
    assert assessment["weather"].get("mean_change") is None
    assert assessment["weather"]["comparable"] is False
    assert assessment["certificate"] == inputs[3]
    assert assessment["certificate"]["evaluation_status"] == "FAILED"


def test_complete_scores_from_different_context_snapshots_are_not_comparable():
    parent = _plan()
    child = _plan("child", parent_id=parent.plan_id, context="new_saved_context")
    weather = build_plan_assessment(*_inputs(parent, child))["weather"]
    assert weather["state"] == "complete"
    assert weather["mean"] == weather["reference_mean"] == pytest.approx(0.4)
    assert weather["comparable"] is False
    assert weather.get("mean_change") is None


def test_self_comparison_has_full_preservation_zero_edits_and_real_weather_failure():
    parent = _plan()
    stops = deepcopy(parent.selected_stops)
    stops[0]["weather_feasible"] = False
    parent = replace(parent, selected_stops=stops)
    inputs = _inputs(parent, parent)
    assessment = build_plan_assessment(*inputs)
    _assert_identity(assessment, *inputs)
    assert assessment["preservation"] == {
        "preserved_stop_count": 4,
        "reference_stop_count": 4,
        "rate": 1.0,
        "unchanged_day_count": 2,
        "reference_day_count": 2,
    }
    assert assessment["edit_cost"] == {"weighted": 0.0, "change_count": 0, "components": []}
    assert assessment["weather"]["mean_change"] == 0.0
    assert assessment["certificate"]["evaluation_status"] == "FAILED"
    assert "weather_infeasible" in {row["code"] for row in assessment["certificate"]["failures"]}


@pytest.mark.parametrize("record_index", [0, 1, 3], ids=["parent", "plan", "certificate"])
@pytest.mark.parametrize("mutation", ["content", "missing_hash"])
def test_unverified_raw_records_are_rejected(record_index, mutation):
    inputs = deepcopy(_inputs())
    if mutation == "missing_hash":
        inputs[record_index].pop("content_hash")
    elif record_index == 3:
        inputs[record_index]["metrics"]["weather_risk_delta"] = 999.0
    else:
        inputs[record_index]["selected_stops"][0]["weather_risk"] = 999.0
    with pytest.raises(ValueError):
        build_plan_assessment(*inputs)


@pytest.mark.parametrize(
    "record_index,field,foreign_index,foreign_field",
    [
        (3, "plan_id", 0, "plan_id"),
        (3, "plan_content_hash", 0, "content_hash"),
        (2, "parent_plan_id", 1, "plan_id"),
        (2, "child_plan_id", 0, "plan_id"),
    ],
)
def test_coherently_rehashed_certificate_or_diff_cannot_cross_plan_lineage(
    record_index, field, foreign_index, foreign_field
):
    inputs = deepcopy(_inputs())
    record = inputs[record_index]
    record[field] = inputs[foreign_index][foreign_field]
    if record_index == 3:
        record["content_hash"] = stable_content_hash(
            {key: value for key, value in record.items() if key != "content_hash"}
        )
    with pytest.raises(ValueError):
        build_plan_assessment(*inputs)


def test_duration_and_window_edit_costs_do_not_lower_stop_retention():
    parent = _plan()
    stops = deepcopy(parent.selected_stops)
    stops[0]["visit_duration_minutes"] = 60
    stops[1]["time_window_constraint"] = {
        "schema_version": "stop-time-window-constraint-v1",
        "earliest_arrival": "10:00",
        "latest_departure": None,
        "early_arrival_policy": "wait_until_earliest_arrival",
        "latest_departure_semantics": "departure_after_visit",
    }
    child = replace(parent, plan_id="typed_child", parent_plan_id=parent.plan_id, selected_stops=stops)
    inputs = _inputs(parent, child)
    assessment = build_plan_assessment(*inputs)
    assert assessment["preservation"]["rate"] == 1.0
    assert assessment["preservation"]["unchanged_day_count"] == 1
    assert assessment["edit_cost"] == {
        "weighted": 0.5,
        "change_count": 2,
        "components": [
            {"kind": "duration_changes", "count": 1, "cost": 0.25},
            {"kind": "time_window_changes", "count": 1, "cost": 0.25},
        ],
    }


@pytest.mark.parametrize("invalid", [None, True, -1.0, float("nan"), float("inf")])
def test_invalid_edit_costs_are_not_presented_as_real_assessments(invalid):
    inputs = deepcopy(_inputs())
    inputs[2]["weighted_edit_cost"] = invalid
    with pytest.raises(ValueError):
        build_plan_assessment(*inputs)


def test_edit_component_total_must_agree_with_canonical_weighted_cost():
    inputs = deepcopy(_inputs())
    inputs[2]["weighted_edit_cost"] = 1.0
    with pytest.raises(ValueError):
        build_plan_assessment(*inputs)


@pytest.fixture(scope="module")
def saved_weather_package():
    return load_product_demo_package(ROOT, ROOT / "runs/california-coast-coherent-demo-v1")


@pytest.fixture
def saved_weather_compiler(saved_weather_package):
    return FrozenDraftCompiler(
        deepcopy(saved_weather_package.primary_bundle.parent_plan),
        deepcopy(saved_weather_package.evidence_bundles),
        repository_root=ROOT,
    )


def _requested_pfeiffer(compiler):
    before_candidates = deepcopy(compiler._candidates)
    before_bundles = deepcopy(compiler._bundles_by_plan)
    request, _ = compiler._compile_request(
        (
            {
                "type": "replace_nearby",
                "target": BIXBY,
                "parameters": {"candidate_id": PFEIFFER},
            },
        )
    )
    assert compiler._candidates == before_candidates
    assert compiler._bundles_by_plan == before_bundles
    assert len(request.candidate_pois) == 1
    row = request.candidate_pois[0]
    assert (row.get("stop_id") or row.get("poi_id")) == PFEIFFER
    return row


def _replace_saved_weather(bundle, score, **snapshot_fields):
    child = deepcopy(bundle.child_plan)
    child.update(snapshot_fields)
    stop = next(stop for stop in child["selected_stops"] if (stop.get("stop_id") or stop.get("poi_id")) == PFEIFFER)
    stop["weather_risk"] = score
    child["content_hash"] = stable_content_hash({key: value for key, value in child.items() if key != "content_hash"})
    return replace(bundle, child_plan=child)


@pytest.mark.parametrize("missing", [True, False], ids=["absent", "null"])
def test_missing_candidate_weather_carries_unique_saved_same_snapshot_score(saved_weather_compiler, missing):
    compiler = saved_weather_compiler
    record = deepcopy(compiler._candidates[PFEIFFER].record)
    if missing:
        record.pop("weather_risk", None)
    else:
        record["weather_risk"] = None
    compiler._candidates[PFEIFFER] = replace(compiler._candidates[PFEIFFER], record=record)
    assert _requested_pfeiffer(compiler)["weather_risk"] == pytest.approx(0.18)


@pytest.mark.parametrize("explicit", [0.0, 0.42])
def test_explicit_candidate_weather_is_never_overwritten_by_saved_score(saved_weather_compiler, explicit):
    compiler = saved_weather_compiler
    record = {**compiler._candidates[PFEIFFER].record, "weather_risk": explicit}
    compiler._candidates[PFEIFFER] = replace(compiler._candidates[PFEIFFER], record=record)
    assert _requested_pfeiffer(compiler)["weather_risk"] == explicit


@pytest.mark.parametrize("snapshot_field", ["context_snapshot_id", "catalog_snapshot_id"])
def test_candidate_weather_cannot_be_borrowed_from_a_foreign_snapshot(saved_weather_compiler, snapshot_field):
    compiler = saved_weather_compiler
    for key, bundle in list(compiler._bundles_by_plan.items()):
        if any((stop.get("stop_id") or stop.get("poi_id")) == PFEIFFER for stop in bundle.child_plan["selected_stops"]):
            compiler._bundles_by_plan[key] = _replace_saved_weather(
                bundle, 0.18, **{snapshot_field: compiler.parent_plan[snapshot_field] + "_foreign"}
            )
    assert _requested_pfeiffer(compiler).get("weather_risk") is None


@pytest.mark.parametrize("scores", [(0.18, 0.42), (0.42, 0.18)])
def test_conflicting_saved_same_snapshot_scores_remain_unknown_regardless_of_order(saved_weather_compiler, scores):
    compiler = saved_weather_compiler
    source = compiler._candidates[PFEIFFER].bundle
    compiler._bundles_by_plan = {
        str(index): _replace_saved_weather(source, score) for index, score in enumerate(scores)
    }
    assert _requested_pfeiffer(compiler).get("weather_risk") is None


def test_repeated_identical_saved_scores_are_one_unique_value(saved_weather_compiler):
    compiler = saved_weather_compiler
    source = compiler._candidates[PFEIFFER].bundle
    compiler._bundles_by_plan = {"first": source, "second": deepcopy(source)}
    assert _requested_pfeiffer(compiler)["weather_risk"] == pytest.approx(0.18)


@pytest.mark.parametrize("invalid", [None, -0.1, True, "0.18", float("nan"), float("inf")])
def test_invalid_saved_weather_is_not_used_to_fill_a_candidate(saved_weather_compiler, invalid):
    compiler = saved_weather_compiler
    source = compiler._candidates[PFEIFFER].bundle
    compiler._bundles_by_plan = {"controlled_source": _replace_saved_weather(source, invalid)}
    assert _requested_pfeiffer(compiler).get("weather_risk") is None


def test_registered_preview_and_accepted_chain_keep_numeric_and_evidence_ownership(tmp_path, monkeypatch):
    def deny_connect(*args, **kwargs):
        pytest.fail("Plan assessments and saved repair fixtures must not connect to providers")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_connect)
    monkeypatch.setenv("PRODUCT_COPILOT_ADAPTER", "deterministic")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    state_root = tmp_path / "state"

    def service():
        return ProductService(ProductRunRegistry(ROOT, ROOT / "configs/product_app_registry.json"), state_root)

    current = service()
    session, token, _ = current.create_session(RUN_ID)
    original_id = session.accepted_plan_id
    initial = current.workspace_view_for_session(session)
    assessments = initial["plan_assessments"]
    original = assessments[original_id]
    assert len(assessments) == 3
    assert original["weather"]["mean"] == pytest.approx(0.2825)
    assert original["preservation"]["rate"] == 1.0
    assert original["edit_cost"]["weighted"] == 0.0
    assert original["certificate"]["evaluation_status"] == "FAILED"
    assert {"source_run_not_found", "weather_infeasible"} <= {
        row["code"] for row in original["certificate"]["failures"]
    }
    assert sorted(item["weather"]["mean"] for item in assessments.values()) == pytest.approx([0.19, 0.1975, 0.2825])
    frozen_recommended = next(item for item in assessments.values() if item["weather"]["mean"] == pytest.approx(0.1975))
    assert frozen_recommended["weather"]["mean_change"] == pytest.approx(-0.085)
    assert frozen_recommended["preservation"]["rate"] == 7 / 8
    replacement_cost = {
        "weighted": 6.0,
        "change_count": 3,
        "components": [
            {"kind": "added_stops", "count": 1, "cost": 1.0},
            {"kind": "deleted_stops", "count": 1, "cost": 2.0},
            {"kind": "road_changes", "count": 1, "cost": 3.0},
        ],
    }
    assert frozen_recommended["edit_cost"] == replacement_cost

    def preview(operation):
        active = current.workspace.get(session.session_id)
        current.workspace.add_operation(
            active,
            {"expected_revision": active.revision, "source": "typed_stop_editor", **operation},
            valid_stop_ids=current.valid_stops(RUN_ID),
            day_count=7,
        )
        return json.loads(json.dumps(current.preview(active.session_id, active.revision), allow_nan=False))

    def accept(proposal, key):
        active = current.workspace.get(session.session_id)
        current.accept_evaluated(
            active,
            expected_revision=active.revision,
            confirmation="accept_evaluated_repair",
            idempotency_key=key,
            mutation_token=token,
        )
        pointer = current.acceptance.load_pointer(active.trip_id)
        snapshot = current.acceptance.load_snapshot(pointer["decision_id"])
        assert snapshot["certificate"] == proposal["repair"]["plan_assessment"]["certificate"]
        assert snapshot["diff"] == (proposal.get("plan_diff") or proposal["runtime_execution"]["plan_diff"])
        assert stable_content_hash(snapshot["diff"]) == proposal["repair"]["plan_assessment"]["diff_content_hash"]
        return deepcopy(snapshot)

    proposal_b = preview({"type": "replace_nearby", "target": BIXBY, "parameters": {"candidate_id": PFEIFFER}})
    assessment_b = deepcopy(proposal_b["repair"]["plan_assessment"])
    assert assessment_b["weather"]["state"] == "complete"
    assert assessment_b["weather"]["known_stop_count"] == 8
    assert assessment_b["weather"]["stop_count"] == 8
    assert assessment_b["weather"]["missing_stop_ids"] == []
    assert assessment_b["weather"]["mean"] == pytest.approx(0.1975)
    assert assessment_b["weather"]["reference_mean"] == pytest.approx(0.2825)
    assert assessment_b["weather"]["mean_change"] == pytest.approx(-0.085)
    assert assessment_b["weather"]["comparable"] is True
    actual_pfeiffer = next(
        stop for stop in proposal_b["runtime_execution"]["child_plan"]["selected_stops"] if stop["stop_id"] == PFEIFFER
    )
    assert actual_pfeiffer["weather_risk"] == pytest.approx(0.18)
    assert assessment_b["preservation"]["preserved_stop_count"] == 7
    assert assessment_b["preservation"]["reference_stop_count"] == 8
    assert assessment_b["preservation"]["rate"] == 7 / 8
    # Rule A: a same-day delete plus add is one change, so the live preview waives the added stop's cost.
    same_day_replacement_cost = {
        **replacement_cost,
        "weighted": 5.0,
        "components": [{**replacement_cost["components"][0], "cost": 0.0}, *replacement_cost["components"][1:]],
    }
    assert assessment_b["edit_cost"] == same_day_replacement_cost
    snapshot_b = accept(proposal_b, "assessment_accept_baseline_b")

    current = service()
    session = current.workspace.get(session.session_id)
    assert current.workspace_view_for_session(session)["plan_assessments"][session.accepted_plan_id] == assessment_b
    minutes = 60
    proposal_c = preview(
        {
            "type": "set_stop_duration",
            "target": PFEIFFER,
            "parameters": {
                "duration": {
                    "mode": "exact",
                    "preferred_minutes": minutes,
                    "minimum_minutes": minutes,
                    "maximum_minutes": minutes,
                }
            },
        }
    )
    assessment_c = deepcopy(proposal_c["repair"]["plan_assessment"])
    assert assessment_c["parent_plan_id"] == snapshot_b["plan"]["plan_id"] != original_id
    assert assessment_c["parent_plan_content_hash"] == snapshot_b["plan"]["content_hash"]
    assert assessment_c["weather"]["state"] == "complete"
    assert assessment_c["weather"]["known_stop_count"] == assessment_c["weather"]["stop_count"] == 8
    assert assessment_c["weather"]["missing_stop_ids"] == []
    assert assessment_c["weather"]["mean"] == assessment_c["weather"]["reference_mean"] == pytest.approx(0.1975)
    assert assessment_c["weather"]["mean_change"] == 0.0
    assert assessment_c["weather"]["comparable"] is True
    assert assessment_c["preservation"]["rate"] == 1.0
    assert assessment_c["preservation"]["preserved_stop_count"] == 8
    assert assessment_c["preservation"]["reference_stop_count"] == 8
    assert assessment_c["edit_cost"]["weighted"] == proposal_c["plan_diff"]["weighted_edit_cost"] > 0
    snapshot_c = accept(proposal_c, "assessment_accept_baseline_c")
    assert snapshot_c["plan"]["owned_constraints"] == snapshot_b["plan"]["owned_constraints"]

    current = service()
    session = current.workspace.get(session.session_id)
    restored = current.workspace_view_for_session(session)
    assert restored["plan_assessments"][session.accepted_plan_id] == assessment_c
    assert restored["alternative_evidence"][session.accepted_plan_id]["certificate"] == snapshot_c["certificate"]
    assert restored["alternative_evidence"][session.accepted_plan_id]["diff"] == snapshot_c["diff"]
    assert current.acceptance.load_snapshot(snapshot_b["decision_id"]) == snapshot_b
