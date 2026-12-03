from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from itinerary_system.product_app.api import create_product_app
from itinerary_system.product_app.draft_compiler import FrozenDraftCompiler
from itinerary_system.product_app.evaluated_stop_edits import EvaluatedStopDurationCompiler
from itinerary_system.product_app.models import DraftOperationV1
from itinerary_system.product_app.product_demo import load_product_demo_package
from itinerary_system.product_app.workspace import WorkspaceError, WorkspaceStore
from itinerary_system.research_artifacts import stable_content_hash

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "california-coast-product-demo-v2"
REGISTRY = ROOT / "configs" / "product_app_registry.json"
PARENT_ID = "plan_e1c4f803691e3188"
TARGET = "stearns_wharf"


def _duration(mode: str = "exact", minutes: int = 90) -> dict:
    if mode == "exact":
        return {
            "mode": mode,
            "preferred_minutes": minutes,
            "minimum_minutes": minutes,
            "maximum_minutes": minutes,
        }
    if mode == "preferred":
        return {
            "mode": mode,
            "preferred_minutes": minutes,
            "minimum_minutes": None,
            "maximum_minutes": None,
        }
    raise AssertionError(mode)


def _operation(*, mode: str = "exact", minutes: int = 90, target: str = TARGET) -> DraftOperationV1:
    return DraftOperationV1(
        operation_id=f"operation_duration_{mode}_{minutes}_{target}",
        type="set_stop_duration",
        target=target,
        parameters={"duration": _duration(mode, minutes)},
        source="typed_stop_editor",
    )


def _compiler() -> FrozenDraftCompiler:
    package = load_product_demo_package(ROOT, RUN)
    return FrozenDraftCompiler(
        package.primary_bundle.parent_plan,
        package.evidence_bundles,
        repository_root=ROOT,
    )


def _client(state_root: Path) -> TestClient:
    return TestClient(
        create_product_app(
            repository_root=ROOT,
            registry_path=REGISTRY,
            state_root=state_root,
            additional_allowed_authorities=("testserver",),
        )
    )


def _append(
    client: TestClient,
    session_id: str,
    headers: dict[str, str],
    *,
    revision: int,
    duration: dict,
    target: str = TARGET,
):
    return client.post(
        f"/api/sessions/{session_id}/draft/operations",
        headers=headers,
        json={
            "expected_revision": revision,
            "type": "set_stop_duration",
            "target": target,
            "parameters": {"duration": duration},
            "source": "typed_stop_editor",
            "evidence_refs": [],
        },
    )


def test_exact_duration_builds_versioned_diff_schedule_and_certificate() -> None:
    package = load_product_demo_package(ROOT, RUN)
    parent_before = deepcopy(package.primary_bundle.parent_plan)
    matrix_before = deepcopy(package.primary_bundle.route_matrix)

    compiled = _compiler().compile([_operation()], accepted_plan_id=PARENT_ID)

    assert compiled.state == "eligible"
    assert compiled.execution_mode == "typed_direct_edit_independent_evaluation"
    child = compiled.child_plan
    assert child["plan_id"] != PARENT_ID
    assert child["parent_plan_id"] == PARENT_ID
    assert child["content_hash"] != parent_before["content_hash"]
    assert child["created_at"] == ""
    target = next(row for row in child["selected_stops"] if row["poi_id"] == TARGET)
    assert target["visit_duration_minutes"] == 90
    assert target["duration_constraint"] == _duration()
    assert child["sequence"] == parent_before["sequence"]
    assert child["ordered_days"] == parent_before["ordered_days"]
    assert child["route_ids_by_day"] == parent_before["route_ids_by_day"]
    assert child["modeled_metrics"] == {"selected_attractions": 9.0}

    diff = compiled.diff
    assert diff["schema_version"] == "plan-diff-v2"
    assert not diff["time_shifts"]
    assert not diff["road_changes"]
    assert len(diff["duration_changes"]) == 1
    change = diff["duration_changes"][0]
    assert change == {
        "stop_id": TARGET,
        "day": 4,
        "from_constraint": None,
        "to_constraint": _duration(),
        "from_minutes": None,
        "to_minutes": 90.0,
        "from_source": "unavailable",
        "to_source": "visit_duration_minutes",
        "accounting_from_minutes": 45.0,
        "accounting_to_minutes": 90.0,
        "accounting_from_source": "configured_evaluator_default",
        "accounting_to_source": "visit_duration_minutes",
        "delta_minutes": 45.0,
        "owner_strength": "",
        "cost": 0.25,
    }

    certificate = compiled.certificate
    assert certificate["plan_id"] == child["plan_id"]
    assert certificate["plan_content_hash"] == child["content_hash"]
    assert certificate["comparison_eligibility"] == "eligible"
    assert certificate["evaluation_status"] == "PASSED_WITH_WARNINGS"
    assert [row["code"] for row in certificate["warnings"]] == ["opening_window_evidence_missing"]
    assert certificate["route_validation"]["required_leg_count"] == 16
    assert certificate["route_validation"]["road_validated_leg_count"] == 16
    assert certificate["route_validation"]["missing_leg_count"] == 0
    assert certificate["route_validation"]["fallback_leg_count"] == 0
    assert compiled.parent_route_legs == compiled.route_legs

    schedule = compiled.schedule_impact
    assert schedule is not None
    payload = dict(schedule)
    assert payload.pop("content_hash") == stable_content_hash(payload)
    assert schedule["affected_days"] == [4]
    assert schedule["configured_default_visit_minutes"] == 45.0
    assert schedule["duration_cost_policy"]["base_change_cost"] == 0.25
    assert schedule["target_stop_ids"] == [TARGET]
    assert schedule["parent"]["status"] == "incomplete_evidence"
    assert schedule["child"]["status"] == "incomplete_evidence"
    assert len(schedule["parent"]["missing_opening_window_stop_ids"]) == 9
    assert schedule["parent"]["modeled_components"] == [
        "road_travel",
        "visit_duration",
        "opening_wait_when_window_available",
        "day_limit",
    ]
    assert schedule["parent"]["unavailable_components"] == [
        "parking_dropoff",
        "walking_transfer",
        "queue_wait",
        "service_buffer",
    ]
    assert schedule["parent"]["metrics"]["day_4_total_minutes"] == pytest.approx(206.835)
    assert schedule["child"]["metrics"]["day_4_total_minutes"] == pytest.approx(251.835)
    assert package.primary_bundle.parent_plan == parent_before
    assert package.primary_bundle.route_matrix == matrix_before


def test_duration_only_overrun_is_ineligible_with_exact_failed_accounting() -> None:
    package = load_product_demo_package(ROOT, RUN)
    parent_before = deepcopy(package.primary_bundle.parent_plan)
    compiled = _compiler().compile(
        [
            _operation(minutes=480, target="stearns_wharf"),
            _operation(minutes=480, target="surf_n_wear_s_beach_house"),
        ],
        accepted_plan_id=PARENT_ID,
    )

    assert compiled.state == "ineligible"
    assert compiled.reason == "independent_evaluation_failed"
    assert compiled.certificate["evaluation_status"] == "FAILED"
    assert compiled.certificate["comparison_eligibility"] == "ineligible"
    assert "day_time_exceeded" in {row["code"] for row in compiled.certificate["failures"]}
    assert compiled.certificate["route_validation"]["required_leg_count"] == 16
    assert compiled.certificate["route_validation"]["road_validated_leg_count"] == 16
    assert compiled.certificate["route_validation"]["missing_leg_count"] == 0
    assert compiled.certificate["route_validation"]["fallback_leg_count"] == 0
    assert len(compiled.diff["duration_changes"]) == 2
    assert compiled.schedule_impact is not None
    child_metrics = compiled.schedule_impact["child"]["metrics"]
    assert child_metrics["day_4_total_minutes"] == pytest.approx(1076.835)
    assert child_metrics["day_4_slack_minutes"] == 0.0
    assert child_metrics["day_4_overrun_minutes"] == pytest.approx(356.835)
    assert compiled.schedule_impact["child"]["status"] == "failed"
    assert package.primary_bundle.parent_plan == parent_before


def test_ineligible_duration_preview_api_preserves_evidence_and_w5_block(tmp_path: Path) -> None:
    with _client(tmp_path / "ineligible") as client:
        created = client.post("/api/sessions", json={}).json()
        session_id = created["session"]["session_id"]
        headers = {"X-Session-Token": created["mutation_token"]}
        for revision, target in enumerate(("sequoia_national_park", "kings_canyon_national_park")):
            assert (
                _append(
                    client,
                    session_id,
                    headers,
                    revision=revision,
                    duration=_duration(minutes=480),
                    target=target,
                ).status_code
                == 200
            )
        response = client.post(
            f"/api/sessions/{session_id}/preview",
            headers=headers,
            json={"expected_revision": 2},
        )
        accept = client.post(
            f"/api/sessions/{session_id}/accept",
            headers=headers,
            json={
                "expected_revision": 3,
                "confirmation": "accept_evaluated_repair",
                "idempotency_key": "duration-decision-0001",
            },
        )

    assert response.status_code == 200
    proposal = response.json()["proposal"]
    assert proposal["state"] == "ineligible"
    assert proposal["evaluation_status"] == "FAILED"
    assert proposal["eligibility"] == "ineligible"
    assert proposal["decision_eligible"] is False
    assert proposal["ranking_eligible"] is False
    assert proposal["acceptance_eligible"] is False
    assert proposal["acceptance_blocking_code"] == "proposal_not_eligible"
    assert len(proposal["plan_diff"]["duration_changes"]) == 2
    assert proposal["schedule_impact"]["child"]["status"] == "failed"
    assert proposal["schedule_impact"]["child"]["blocking_codes"] == ["day_time_exceeded"]
    metrics = proposal["schedule_impact"]["child"]["metrics"]
    assert metrics["day_4_overrun_minutes"] == pytest.approx(
        metrics["day_4_total_minutes"] - metrics["day_4_limit_minutes"]
    )
    assert proposal["certificate_schedule_evidence"]["failure_codes"] == [
        "weather_infeasible",
        "day_time_exceeded",
    ]
    assert proposal["route_validation"]["required_leg_count"] == 15
    assert proposal["route_validation"]["road_validated_leg_count"] == 15
    assert accept.status_code == 409
    assert accept.json() == {"detail": "acceptance_proposal_invalid"}


def test_missing_to_explicit_default_is_material_but_explicit_exact_same_is_no_effect() -> None:
    first = _compiler().compile([_operation(minutes=45)], accepted_plan_id=PARENT_ID)
    assert first.state == "eligible"
    assert first.diff["duration_changes"][0]["delta_minutes"] == 0.0

    compiler = _compiler()
    parent = compiler._parent_artifact
    stops = []
    for stop in parent.selected_stops:
        row = dict(stop)
        if row.get("poi_id") == TARGET:
            row["duration_constraint"] = _duration(minutes=45)
            row["visit_duration_minutes"] = 45
        stops.append(row)
    explicit_parent = replace(parent, selected_stops=tuple(stops))
    route_matrix, day_config, _ = compiler._runtime_inputs()
    direct = EvaluatedStopDurationCompiler(
        parent=explicit_parent,
        route_matrix=route_matrix,
        start_anchor_by_day=day_config.start_anchor_by_day,
        end_anchor_by_day=day_config.end_anchor_by_day,
        max_day_minutes=day_config.max_day_minutes,
        default_visit_minutes=day_config.default_visit_minutes,
    )

    with pytest.raises(WorkspaceError, match="draft_no_effect"):
        direct.compile(
            (
                {
                    "type": "set_stop_duration",
                    "target": TARGET,
                    "parameters": {"duration": _duration(minutes=45)},
                },
            )
        )


@pytest.mark.parametrize(
    "mutation",
    [
        {"duration_constraint": {"mode": "bad"}},
        {"duration_constraint": _duration(minutes=45)},
        {"visit_duration_minutes": 45, "duration_minutes": 60},
        {"visit_duration_minutes": True},
        {"visit_duration_minutes": float("nan")},
        {"visit_duration_minutes": float("inf")},
        {"visit_duration_minutes": 0},
    ],
)
def test_parent_duration_corruption_fails_closed(mutation: dict) -> None:
    compiler = _compiler()
    parent = compiler._parent_artifact
    stops = []
    for stop in parent.selected_stops:
        row = dict(stop)
        if row.get("poi_id") == TARGET:
            row.update(mutation)
        stops.append(row)
    route_matrix, day_config, _ = compiler._runtime_inputs()
    direct = EvaluatedStopDurationCompiler(
        parent=replace(parent, selected_stops=tuple(stops)),
        route_matrix=route_matrix,
        start_anchor_by_day=day_config.start_anchor_by_day,
        end_anchor_by_day=day_config.end_anchor_by_day,
        max_day_minutes=day_config.max_day_minutes,
        default_visit_minutes=day_config.default_visit_minutes,
    )

    with pytest.raises(WorkspaceError, match="draft_parent_duration_invalid"):
        direct.compile(
            (
                {
                    "type": "set_stop_duration",
                    "target": TARGET,
                    "parameters": {"duration": _duration()},
                },
            )
        )


def test_changed_child_canonicalizes_consistent_legacy_scalar_aliases() -> None:
    compiler = _compiler()
    parent = compiler._parent_artifact
    stops = []
    for stop in parent.selected_stops:
        row = dict(stop)
        if row.get("poi_id") == TARGET:
            row["duration_minutes"] = 45
            row["service_minutes"] = 45
        stops.append(row)
    route_matrix, day_config, _ = compiler._runtime_inputs()
    direct = EvaluatedStopDurationCompiler(
        parent=replace(parent, selected_stops=tuple(stops)),
        route_matrix=route_matrix,
        start_anchor_by_day=day_config.start_anchor_by_day,
        end_anchor_by_day=day_config.end_anchor_by_day,
        max_day_minutes=day_config.max_day_minutes,
        default_visit_minutes=day_config.default_visit_minutes,
    )

    compiled = direct.compile(
        (
            {
                "type": "set_stop_duration",
                "target": TARGET,
                "parameters": {"duration": _duration()},
            },
        )
    )
    changed = next(row for row in compiled.child_plan.selected_stops if row.get("poi_id") == TARGET)
    assert changed["visit_duration_minutes"] == 90
    assert "duration_minutes" not in changed
    assert "service_minutes" not in changed


@pytest.mark.parametrize("value", [True, "45", float("nan"), float("inf"), 0, 14, 481])
def test_invalid_configured_duration_default_fails_closed(value) -> None:
    compiler = _compiler()
    route_matrix, day_config, _ = compiler._runtime_inputs()
    with pytest.raises(WorkspaceError, match="draft_evaluator_duration_config_invalid"):
        EvaluatedStopDurationCompiler(
            parent=compiler._parent_artifact,
            route_matrix=route_matrix,
            start_anchor_by_day=day_config.start_anchor_by_day,
            end_anchor_by_day=day_config.end_anchor_by_day,
            max_day_minutes=day_config.max_day_minutes,
            default_visit_minutes=value,
        )


@pytest.mark.parametrize(
    "duration",
    [
        {**_duration(), "preferred_minutes": True},
        {**_duration(), "preferred_minutes": 90.0},
        {**_duration(), "preferred_minutes": "90"},
        {**_duration(), "preferred_minutes": None},
        _duration(minutes=14),
        _duration(minutes=481),
        {**_duration(), "maximum_minutes": 91},
        {**_duration(), "extra": 1},
    ],
)
def test_invalid_exact_duration_append_writes_nothing(tmp_path: Path, duration: dict) -> None:
    with _client(tmp_path / str(len(repr(duration)))) as client:
        created = client.post("/api/sessions", json={}).json()
        session = created["session"]
        headers = {"X-Session-Token": created["mutation_token"]}
        response = _append(
            client,
            session["session_id"],
            headers,
            revision=0,
            duration=duration,
        )
        restored = client.get(
            f"/api/sessions/{session['session_id']}",
            headers=headers,
        ).json()["session"]

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_stop_duration"}
    assert restored["revision"] == 0
    assert restored["draft"] == []


def test_preferred_duration_can_be_evaluated_and_mixed_with_exact(tmp_path: Path) -> None:
    with _client(tmp_path / "preferred") as client:
        created = client.post("/api/sessions", json={}).json()
        session_id = created["session"]["session_id"]
        headers = {"X-Session-Token": created["mutation_token"]}
        appended = _append(client, session_id, headers, revision=0, duration=_duration("preferred"))
        assert appended.status_code == 200
        impact = client.post(
            f"/api/sessions/{session_id}/draft/impact-preview", headers=headers, json={"expected_revision": 1}
        ).json()
        assert impact["summary"]["can_run_evaluated_preview"] is True
        assert impact["summary"]["blocking_codes"] == []
        response = client.post(f"/api/sessions/{session_id}/preview", headers=headers, json={"expected_revision": 1})
        assert response.status_code == 200, response.text
        assert response.json()["proposal"]["plan_diff"]["duration_changes"][0]["to_constraint"] == _duration(
            "preferred"
        )
    compiled = _compiler().compile(
        [
            _operation(target="stearns_wharf"),
            _operation(mode="preferred", target="surf_n_wear_s_beach_house"),
        ],
        accepted_plan_id=PARENT_ID,
    )
    assert len(compiled.diff["duration_changes"]) == 2


def test_duration_preview_api_exposes_hash_bound_diff_and_schedule(tmp_path: Path) -> None:
    with _client(tmp_path / "proposal") as client:
        created = client.post("/api/sessions", json={}).json()
        session_id = created["session"]["session_id"]
        headers = {"X-Session-Token": created["mutation_token"]}
        appended = _append(
            client,
            session_id,
            headers,
            revision=0,
            duration=_duration(),
        )
        assert appended.status_code == 200
        impact = client.post(
            f"/api/sessions/{session_id}/draft/impact-preview",
            headers=headers,
            json={"expected_revision": 1},
        )
        response = client.post(
            f"/api/sessions/{session_id}/preview",
            headers=headers,
            json={"expected_revision": 1},
        )

    assert impact.json()["summary"]["can_run_evaluated_preview"] is True
    assert response.status_code == 200
    proposal = response.json()["proposal"]
    assert proposal["decision_eligible"] is False
    assert proposal["ranking_eligible"] is False
    assert proposal["acceptance_eligible"] is False
    assert proposal["acceptance_blocking_code"] == "proposal_not_eligible"
    assert proposal["repair"]["tradeoffs"]["utility_retained"] is None
    assert proposal["repair"]["tradeoffs"]["weather_risk_delta"] == 0.0
    assert proposal["plan_diff"]["schema_version"] == "plan-diff-v2"
    assert proposal["plan_diff"]["duration_changes"]
    assert proposal["diff_identity"]["content_hash"] == stable_content_hash(proposal["plan_diff"])
    assert proposal["schedule_impact_identity"] == {
        "content_hash": proposal["schedule_impact"]["content_hash"],
        "evaluator_version": proposal["schedule_impact"]["evaluator_version"],
        "route_matrix_id": proposal["schedule_impact"]["route_matrix_id"],
        "parent_plan_id": proposal["schedule_impact"]["parent"]["plan_id"],
        "parent_plan_content_hash": proposal["schedule_impact"]["parent"]["plan_content_hash"],
        "child_plan_id": proposal["schedule_impact"]["child"]["plan_id"],
        "child_plan_content_hash": proposal["schedule_impact"]["child"]["plan_content_hash"],
        "certificate_id": proposal["certificate_id"],
        "certificate_content_hash": proposal["certificate_content_hash"],
    }
    assert proposal["geography_plan"]["coverage"]["required_leg_count"] == 15
    assert proposal["geography_plan"]["coverage"]["gap_count"] == 0
    certificate_schedule = proposal["certificate_schedule_evidence"]
    certificate_payload = dict(certificate_schedule)
    assert certificate_payload.pop("content_hash") == stable_content_hash(certificate_payload)
    assert certificate_schedule["certificate_id"] == proposal["certificate_id"]
    assert certificate_schedule["warning_codes"] == ["opening_window_evidence_missing"]
    assert certificate_schedule["failure_codes"] == ["weather_infeasible"]
    assert certificate_schedule["schedule_metrics"]["schedule_missing_opening_window_count"] == 8.0


def test_mixed_duration_and_order_impact_matches_evaluated_preview(tmp_path: Path) -> None:
    with _client(tmp_path / "mixed") as client:
        creation = client.post("/api/sessions", json={})
        created = creation.json()
        session_id = created["session"]["session_id"]
        headers = {"X-Session-Token": created["mutation_token"]}
        duration = _append(
            client,
            session_id,
            headers,
            revision=0,
            duration=_duration(),
        )
        assert duration.status_code == 200
        order = client.post(
            f"/api/sessions/{session_id}/draft/operations",
            headers=headers,
            json={
                "expected_revision": 1,
                "type": "set_stop_order",
                "target": "kings_canyon_national_park",
                "parameters": {"day": 4, "sequence_index": 0},
                "source": "typed_stop_editor",
                "evidence_refs": [],
            },
        )
        assert order.status_code == 200
        impact = client.post(
            f"/api/sessions/{session_id}/draft/impact-preview",
            headers=headers,
            json={"expected_revision": 2},
        )
        preview = client.post(
            f"/api/sessions/{session_id}/preview",
            headers=headers,
            json={"expected_revision": 2},
        )
        restored = client.get(f"/api/sessions/{session_id}", headers=headers)

    destination = os.environ.get("OWNED_ATTRIBUTE_PRODUCT_IO")
    if destination:
        exchanges = []
        for response in (creation, duration, order, impact, preview, restored):
            body = response.json()
            body.pop("mutation_token", None)
            exchanges.append(
                {
                    "method": response.request.method,
                    "path": response.request.url.path,
                    "input_body_utf8": response.request.content.decode("utf-8"),
                    "status": response.status_code,
                    "output": body,
                }
            )
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(exchanges), encoding="utf-8")
    assert impact.json()["summary"]["can_run_evaluated_preview"] is True
    assert impact.json()["summary"]["blocking_codes"] == []
    assert preview.status_code == 200
    proposal = preview.json()["proposal"]
    assert proposal["execution_mode"] == "atomic_combined_independent_evaluation"
    child = proposal["runtime_execution"]["child_plan"]
    certificate = proposal["runtime_execution"]["evaluation_certificate"]
    assert child["plan_id"] == certificate["plan_id"] == proposal["runtime_execution"]["plan_diff"]["child_plan_id"]
    assert child["content_hash"] == certificate["plan_content_hash"]
    target = next(row for row in child["selected_stops"] if row.get("stop_id", row.get("poi_id")) == TARGET)
    assert target["visit_duration_minutes"] == 90
    assert child["ordered_days"][3]["stop_ids"][0] == "kings_canyon_national_park"
    assert proposal["state"] == "ineligible" and proposal["acceptance_eligible"] is False
    assert restored.json()["session"]["accepted_plan_id"] == created["session"]["accepted_plan_id"]
    assert len(restored.json()["session"]["draft"]) == 2


def test_workspace_explicit_exact_no_effect_and_stale_revision_write_nothing(tmp_path: Path) -> None:
    store = WorkspaceStore(tmp_path / "workspace")
    session, _ = store.create_session("run", "plan", 4)
    exact = _duration(minutes=45)
    kwargs = {
        "valid_stop_ids": {TARGET},
        "day_count": 7,
        "parent_stop_ids": {TARGET},
        "parent_day_by_stop": {TARGET: 4},
        "parent_order_by_day": {4: (TARGET,)},
        "parent_duration_by_stop": {
            TARGET: {
                "duration_constraint": exact,
                "visit_duration_minutes": 45,
            }
        },
    }
    payload = {
        "expected_revision": 0,
        "type": "set_stop_duration",
        "target": TARGET,
        "parameters": {"duration": exact},
        "source": "test",
        "evidence_refs": [],
    }
    with pytest.raises(WorkspaceError, match="draft_no_effect"):
        store.add_operation(session, payload, **kwargs)
    assert session.revision == 0
    assert session.draft == []

    changed = deepcopy(payload)
    changed["parameters"] = {"duration": _duration(minutes=60)}
    changed["expected_revision"] = 1
    with pytest.raises(WorkspaceError, match="stale_session_revision"):
        store.add_operation(session, changed, **kwargs)
    assert session.revision == 0
    assert session.draft == []

    wrong_target = deepcopy(payload)
    wrong_target["target"] = "not_in_parent"
    with pytest.raises(WorkspaceError, match="invalid_draft_target"):
        store.add_operation(session, wrong_target, **kwargs)
    assert session.revision == 0
    assert session.draft == []


def _mode_duration(mode, minutes=60, maximum=120):
    return {
        "mode": mode,
        "preferred_minutes": minutes if mode in {"exact", "preferred"} else None,
        "minimum_minutes": minutes if mode in {"exact", "minimum", "range"} else None,
        "maximum_minutes": minutes if mode in {"exact", "maximum"} else maximum if mode == "range" else None,
    }


@pytest.mark.parametrize("mode", ["exact", "preferred", "minimum", "maximum", "range"])
def test_flexible_duration_preserves_request_and_evaluated_scalar(mode):
    request = _mode_duration(mode)
    compiler = _compiler()
    compiled = compiler.compile(
        [
            DraftOperationV1(
                operation_id="duration_mode",
                type="set_stop_duration",
                target=TARGET,
                parameters={"duration": request},
                source="typed_stop_editor",
            )
        ],
        accepted_plan_id=PARENT_ID,
    )
    change = compiled.diff["duration_changes"][0]
    chosen = change["to_minutes"]
    assert change["to_constraint"] == request
    assert (request["minimum_minutes"] or 15) <= chosen <= (request["maximum_minutes"] or 480)
    assert change["accounting_to_minutes"] == chosen
    assert compiled.child_plan["sequence"] == compiler.parent_plan["sequence"]
    assert compiled.parent_route_legs == compiled.route_legs
    assert len(compiled.diff["duration_changes"]) == 1
    assert change["cost"] == pytest.approx(0.25 * max(1, abs(chosen - 45) / 60))


def test_flexible_allocation_shrinks_only_requested_stops_and_fails_at_infeasible_minimum():
    compiler = _compiler()
    operations = [
        _operation(mode="preferred", minutes=480, target=target)
        for target in ("stearns_wharf", "surf_n_wear_s_beach_house")
    ]
    compiled = compiler.compile(operations, accepted_plan_id=PARENT_ID)
    changes = compiled.diff["duration_changes"]
    assert len(changes) == 2
    assert any(row["to_minutes"] < 480 for row in changes)
    assert compiled.schedule_impact["child"]["metrics"]["day_4_total_minutes"] <= 720
    assert {row["stop_id"] for row in changes} == {row.target for row in operations}
    assert compiled.child_plan["lodging_assignments"] == compiler.parent_plan["lodging_assignments"]
    impossible = [
        DraftOperationV1(
            operation_id="minimum_" + row.target,
            type=row.type,
            target=row.target,
            parameters={"duration": _mode_duration("minimum", 480)},
            source="typed_stop_editor",
        )
        for row in operations
    ]
    failed = compiler.compile(impossible, accepted_plan_id=PARENT_ID)
    assert failed.state == "ineligible"
    assert "day_time_exceeded" in {row["code"] for row in failed.certificate["failures"]}


def test_all_duration_modes_actual_api_acceptance_history_and_combination(tmp_path):
    import subprocess

    from test_evaluated_stop_day import accept, append, preview

    cases = []
    state = tmp_path / "mode-state"
    with _client(state) as client:
        created = client.post("/api/sessions", json={}).json()
        headers = {"X-Session-Token": created["mutation_token"]}
        session = append(
            client,
            created["session"],
            headers,
            "replace_nearby",
            "bixby_creek_bridge_viewpoint",
            {"candidate_id": "pfeiffer_big_sur_state_park"},
        )
        accept(client, preview(client, session, headers), headers, "duration-repair-baseline")
        accepted_id = None
        for mode in ["exact", "preferred", "minimum", "maximum", "range", "equal_range", "combined", "history_exact"]:
            created = client.post("/api/sessions", json={}).json()
            headers = {"X-Session-Token": created["mutation_token"]}
            request = _mode_duration(
                "range" if mode in {"equal_range", "combined"} else "exact" if mode == "history_exact" else mode,
                75 if mode == "history_exact" else 30 if mode == "maximum" else 60,
                60 if mode == "equal_range" else 120,
            )
            if mode == "combined":
                request = _mode_duration("range", 90, 150)
            session = append(
                client, created["session"], headers, "set_stop_duration", "golden_gate_bridge", {"duration": request}
            )
            if mode == "combined":
                session = append(
                    client,
                    session,
                    headers,
                    "set_stop_time_window",
                    "golden_gate_bridge",
                    {"earliest_arrival": "09:00", "latest_departure": "18:00"},
                )
            impact = client.post(
                f"/api/sessions/{session['session_id']}/draft/impact-preview",
                headers=headers,
                json={"expected_revision": session["revision"]},
            ).json()
            assert impact["summary"]["can_run_evaluated_preview"] is True
            payload = preview(client, session, headers)
            assert payload["proposal"]["state"] == "eligible", payload["proposal"].get("reason")
            expected = {
                key: session[key]
                for key in (
                    "session_id",
                    "trip_id",
                    "run_id",
                    "revision",
                    "accepted_plan_id",
                    "draft",
                    "permission_decisions",
                    "conversation_id",
                )
            }
            expected["parent_plan_content_hash"] = impact["parent_plan_content_hash"]
            cases.append(
                {
                    "workspace": created["workspace"],
                    "before_session": session,
                    "impact": impact,
                    "preview": payload,
                    "expected": expected,
                }
            )
            if mode in {"range", "history_exact"}:
                accepted = accept(client, payload, headers, "duration-mode-accept-" + mode)
                accepted_id = accepted["session"]["accepted_plan_id"]
        fixture = tmp_path / "actual-duration-modes.json"
        fixture.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("typed_edit_frontend_contract.test.mjs"))],
            cwd=ROOT,
            env={**os.environ, "ACTUAL_EVALUATED_DURATION_MODES_CONTRACT_PATH": str(fixture)},
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert result.returncode == 0, result.stdout + result.stderr
    with _client(state) as client:
        restored = client.post("/api/sessions", json={}).json()
        assert restored["session"]["accepted_plan_id"] == accepted_id
        assert restored["workspace"]["plan_assessments"][accepted_id]["certificate"]["eligible"] is True


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        ({"visit_duration_minutes": None}, 45),
        ({"duration_minutes": 60}, 60),
        ({"service_minutes": 75}, 75),
        ({"dwell_minutes": 50}, 50),
    ],
)
def test_range_allocation_retains_historical_scalar_or_evaluator_default(patch, expected):
    compiler = _compiler()
    parent = compiler._parent_artifact
    stops = tuple({**stop, **patch} if stop.get("poi_id") == TARGET else stop for stop in parent.selected_stops)
    matrix, config, _ = compiler._runtime_inputs()
    compiled = EvaluatedStopDurationCompiler(
        parent=replace(parent, selected_stops=stops),
        route_matrix=matrix,
        start_anchor_by_day=config.start_anchor_by_day,
        end_anchor_by_day=config.end_anchor_by_day,
        max_day_minutes=config.max_day_minutes,
        default_visit_minutes=config.default_visit_minutes,
    ).compile(
        ({"type": "set_stop_duration", "target": TARGET, "parameters": {"duration": _mode_duration("range", 30, 90)}},)
    )
    change = compiled.diff.to_record()["duration_changes"][0]
    assert change["to_minutes"] == expected
    assert change["accounting_from_minutes"] == expected
    assert change["delta_minutes"] == 0


def test_range_allocation_respects_protected_owned_duration_bounds():
    from itinerary_system.plans import OwnedConstraint

    compiler = _compiler()
    rule = OwnedConstraint(
        constraint_id="booked_duration",
        origin="user_booking",
        strength="booked",
        scope="stop",
        target_id=TARGET,
        relation="duration",
        value=_mode_duration("range", 90, 120),
        confirmed=True,
        relaxation_policy="never",
    )
    parent = replace(
        compiler._parent_artifact, owned_constraints=(*compiler._parent_artifact.owned_constraints, rule.to_record())
    )
    matrix, config, _ = compiler._runtime_inputs()
    direct = EvaluatedStopDurationCompiler(
        parent=parent,
        route_matrix=matrix,
        start_anchor_by_day=config.start_anchor_by_day,
        end_anchor_by_day=config.end_anchor_by_day,
        max_day_minutes=config.max_day_minutes,
        default_visit_minutes=config.default_visit_minutes,
    )
    result = direct.compile(
        ({"type": "set_stop_duration", "target": TARGET, "parameters": {"duration": _mode_duration("range", 30, 150)}},)
    )
    assert (
        next(stop for stop in result.child_plan.selected_stops if stop.get("poi_id") == TARGET)[
            "visit_duration_minutes"
        ]
        == 90
    )
    evidence = result.diff.to_record()["attribute_ownership_evidence"]["changes"]
    change = next(row for row in evidence if row["change_kind"] == "duration_change")
    assert change["constraint_satisfaction"][0]["satisfaction_after"] == "satisfied"
    assert result.child_plan.owned_constraints == parent.owned_constraints
