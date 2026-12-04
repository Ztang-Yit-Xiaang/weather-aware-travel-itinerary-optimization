from __future__ import annotations

import json
import os
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geopy.distance import geodesic

from itinerary_system.plans import (
    ConstraintOrigin,
    ConstraintScope,
    ConstraintStrength,
    OwnedConstraint,
    RelaxationPolicy,
)
from itinerary_system.product_app.api import create_product_app
from itinerary_system.product_app.draft_compiler import _plan_artifact
from itinerary_system.product_app.registry import ProductRunRegistry
from itinerary_system.product_app.route_delta import apply_edit_route_evidence, edit_route_evidence
from itinerary_system.product_app.routing_runtime import RuntimeRoutingError, RuntimeRoutingService
from itinerary_system.product_app.service import ProductService
from itinerary_system.product_app.workspace import WorkspaceError
from itinerary_system.routing.models import RouteLegResult

ROOT = Path(__file__).resolve().parents[2]
# These tests exercise the runtime road path, so the demo must not already hold the move legs.
pytestmark = pytest.mark.usefixtures("without_frozen_move_legs")


def compiler(tmp_path):
    service = ProductService(ProductRunRegistry(ROOT, ROOT / "configs/product_app_registry.json"), tmp_path / "state")
    service.load("california_coast_coherent_demo_v1")
    original = service._draft_compilers["california_coast_coherent_demo_v1"]
    parent = next(
        bundle.child_plan
        for bundle in original._bundles_by_plan.values()
        if (bundle.metrics or {}).get("role") == "recommended"
    )
    return original.for_parent(parent)


@pytest.mark.parametrize(
    "operations,code",
    [
        ([{"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": 1}}], "draft_no_effect"),
        (
            [{"type": "move_day", "target": "golden_gate_bridge", "parameters": {"day": 99}}],
            "draft_destination_day_invalid",
        ),
        (
            [{"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": True}}],
            "draft_destination_day_invalid",
        ),
        ([{"type": "move_day", "target": "missing", "parameters": {"day": 2}}], "draft_target_not_in_parent"),
        (
            [
                {"type": "move_day", "target": "golden_gate_bridge", "parameters": {"day": 2}},
                {"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": 3}},
            ],
            "draft_conflicting_day_moves",
        ),
    ],
)
def test_invalid_day_edits_fail_before_any_routing(tmp_path, roads, operations, code):
    current = compiler(tmp_path)
    with pytest.raises(WorkspaceError, match=code):
        current.compile(operations, accepted_plan_id=current.parent_plan_id)
    assert roads == []


def test_missing_roads_fail_without_altering_parent_or_acceptance(tmp_path, monkeypatch):
    current = compiler(tmp_path)
    before = deepcopy(current.parent_plan)

    def unavailable(*_args):
        raise RuntimeRoutingError("routing_timeout")

    monkeypatch.setattr(RuntimeRoutingService, "route", unavailable)
    operation = {"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": 2}}
    with pytest.raises(WorkspaceError, match="route_edit_evidence_required"):
        current.compile([operation], accepted_plan_id=current.parent_plan_id, read_only=True)
    with pytest.raises(WorkspaceError, match="routing_timeout"):
        current.compile([operation], accepted_plan_id=current.parent_plan_id)
    assert current.parent_plan == before
    assert not (current.planning_state_root / "route_edits").exists()


@pytest.mark.parametrize("strength,eligible", [(ConstraintStrength.SOFT, True), (ConstraintStrength.HARD, False)])
def test_day_ownership_is_costed_and_independently_enforced(tmp_path, roads, strength, eligible):
    current = compiler(tmp_path)
    parent = _plan_artifact(current.parent_plan)
    rule = OwnedConstraint(
        constraint_id="keep_original_day",
        origin=ConstraintOrigin.USER,
        strength=strength,
        scope=ConstraintScope.STOP,
        target_id="golden_gate_bridge",
        relation="day",
        value=1,
        confirmed=True,
        relaxation_policy=RelaxationPolicy.ALWAYS,
    ).to_record()
    parent = replace(parent, owned_constraints=(*parent.owned_constraints, rule))
    current = current.for_parent(parent.to_record())
    result = current.compile(
        [{"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": 2}}],
        accepted_plan_id=current.parent_plan_id,
    )
    assert (result.state == "eligible") is eligible
    assert result.child_plan["owned_constraints"] == list(parent.owned_constraints)
    assert result.diff["schema_version"] == "plan-diff-v5"
    findings = result.certificate["warnings" if eligible else "failures"]
    assert any(row["code"] == "owned_attribute_constraint_unsatisfied" for row in findings)


@pytest.fixture
def roads(monkeypatch):
    """Synthetic transport evidence; live road verification is a separate check."""
    calls = []

    def route(_self, request):
        calls.append((request.origin_id, request.destination_id))
        distance = float(geodesic(request.origin_point, request.destination_point).meters)
        return RouteLegResult(
            origin_id=request.origin_id,
            destination_id=request.destination_id,
            geometry=(request.origin_point, request.destination_point),
            distance_m=distance,
            duration_s=distance / 20.0,
            routing_status="osrm_route_validated",
            provider="runtime_osrm",
            routing_profile="driving",
            geometry_source="runtime_osrm_geojson",
            distance_source="runtime_osrm_route",
            duration_source="runtime_osrm_route",
            road_validated=True,
            fallback_used=False,
            query_hash="a" * 64,
        )

    monkeypatch.setattr(RuntimeRoutingService, "route", route)
    return calls


def append(client, session, headers, kind, target, parameters):
    response = client.post(
        f"/api/sessions/{session['session_id']}/draft/operations",
        headers=headers,
        json={
            "expected_revision": session["revision"],
            "type": kind,
            "target": target,
            "parameters": parameters,
            "source": "typed_stop_editor",
            "evidence_refs": [],
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["session"]


def preview(client, session, headers):
    response = client.post(
        f"/api/sessions/{session['session_id']}/preview",
        headers=headers,
        json={"expected_revision": session["revision"]},
    )
    assert response.status_code == 200, response.text
    return response.json()


def accept(client, payload, headers, key):
    session = payload["session"]
    response = client.post(
        f"/api/sessions/{session['session_id']}/accept",
        headers=headers,
        json={
            "expected_revision": session["revision"],
            "confirmation": "accept_evaluated_repair",
            "idempotency_key": key,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_day_api_frontend_and_accepted_roads_survive_restart(tmp_path, roads):
    state = tmp_path / "state"

    def app():
        return create_product_app(
            repository_root=ROOT, state_root=state, additional_allowed_authorities=("testserver",)
        )

    cases = []
    with TestClient(app()) as client:
        first = client.post("/api/sessions", json={}).json()
        token = {"X-Session-Token": first["mutation_token"]}
        session = append(
            client,
            first["session"],
            token,
            "replace_nearby",
            "bixby_creek_bridge_viewpoint",
            {"candidate_id": "pfeiffer_big_sur_state_park"},
        )
        accept(client, preview(client, session, token), token, "day-baseline-repair")
        accepted_case = None
        for kind, target, day, mixed in [
            ("set_stop_day", "golden_gate_bridge", 2, False),
            ("move_day", "stanford_university_main_quad", 1, False),
            ("set_stop_day", "golden_gate_bridge", 2, True),
        ]:
            created = client.post("/api/sessions", json={}).json()
            headers = {"X-Session-Token": created["mutation_token"]}
            session = append(client, created["session"], headers, kind, target, {"day": day})
            if mixed:
                session = append(
                    client,
                    session,
                    headers,
                    "set_stop_duration",
                    target,
                    {
                        "duration": {
                            "mode": "exact",
                            "preferred_minutes": 60,
                            "minimum_minutes": 60,
                            "maximum_minutes": 60,
                        }
                    },
                )
            impact = client.post(
                f"/api/sessions/{session['session_id']}/draft/impact-preview",
                headers=headers,
                json={"expected_revision": session["revision"]},
            ).json()
            payload = preview(client, session, headers)
            proposal = payload["proposal"]
            assert proposal["state"] == "eligible", proposal.get("reason")
            assert proposal["route_validation"]["matrix_id"].startswith("route_matrix_edit_")
            assert proposal["route_validation"]["fallback_leg_count"] == 0
            diff = proposal.get("plan_diff") or proposal["runtime_execution"]["plan_diff"]
            assert [(row["stop_id"], row["to_day"]) for row in diff["day_moves"]] == [(target, day)]
            assert not diff["added_stops"] and not diff["deleted_stops"]
            assert not diff["lodging_changes"]
            assert diff["weighted_edit_cost"] > 0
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
            if not mixed and kind == "set_stop_day":
                accepted_case = (payload, headers)
        fixture = tmp_path / "actual-day-api.json"
        fixture.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        environment = {**os.environ, "ACTUAL_EVALUATED_DAY_CONTRACT_PATH": str(fixture)}
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("evaluated_day_frontend_contract.test.mjs"))],
            env=environment,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        before = len(roads)
        payload, headers = accepted_case
        evidence_hash = payload["proposal"]["route_validation"]["source_content_sha256"]
        cache = next(
            path
            for path in (state / "trip_plans/route_edits").glob("*.json")
            if json.loads(path.read_text())["content_hash"] == evidence_hash
        )
        held = cache.with_suffix(".held")
        cache.rename(held)
        rejected = client.post(
            f"/api/sessions/{payload['session']['session_id']}/accept",
            headers=headers,
            json={
                "expected_revision": payload["session"]["revision"],
                "confirmation": "accept_evaluated_repair",
                "idempotency_key": "day-missing-cache",
            },
        )
        assert rejected.status_code == 409
        assert rejected.json() == {"detail": "route_edit_evidence_required"}
        assert len(roads) == before, "Accept must never replace missing inspected evidence with another provider call"
        held.rename(cache)
        accepted = accept(client, payload, headers, "day-accepted-road-evidence")
        assert len(roads) == before, "acceptance must replay the exact road snapshot"
        accepted_id = accepted["session"]["accepted_plan_id"]
    with TestClient(app()) as client:
        created = client.post("/api/sessions", json={}).json()
        assert created["session"]["accepted_plan_id"] == accepted_id
        assessment = created["workspace"]["plan_assessments"][accepted_id]
        assert assessment["preservation"]["rate"] == 1
        assert assessment["weather"]["mean_change"] == 0
        assert assessment["edit_cost"]["weighted"] > 0
        plan = next(row for row in created["workspace"]["geography"]["plans"] if row["plan_id"] == accepted_id)
        assert (
            next(row for row in plan["stops"]["features"] if row["properties"]["stop_id"] == "golden_gate_bridge")[
                "properties"
            ]["day"]
            == 2
        )
        assert len(roads) == before


def test_edit_route_evidence_rejects_rehashed_foreign_or_invalid_roads():
    base = {
        "matrix_id": "base",
        "context_snapshot_id": "context",
        "source_content_sha256": "b" * 64,
        "entity_ids": ["a", "b"],
        "cells": [],
    }
    cell = {
        "origin_id": "a",
        "destination_id": "b",
        "distance_m": 10.0,
        "duration_s": 5.0,
        "geometry": [[1, 2], [2, 3]],
        "context_snapshot_id": "context",
        "provider": "runtime_osrm",
        "road_validated": True,
        "fallback_used": False,
        "routing_profile": "driving",
        "routing_status": "osrm_route_validated",
        "geometry_source": "runtime_osrm_geojson",
        "distance_source": "runtime_osrm_route",
        "duration_source": "runtime_osrm_route",
        "query_hash": "a" * 64,
        "route_leg_id": "leg_a_b",
        "fallback_reason": None,
    }
    assert apply_edit_route_evidence(base, edit_route_evidence(base, [cell]))["cells"] == [cell]
    for patch in [
        {"context_snapshot_id": "foreign"},
        {"fallback_used": True},
        {"distance_m": True},
        {"geometry": [[1, 2], [float("inf"), 3]]},
        {"provider": "openrouteservice"},
        {"destination_id": "unknown"},
        {"geometry": []},
        {"origin_id": " a "},
        {"route_leg_id": "foreign_leg"},
        {"query_hash": ""},
    ]:
        changed = {**cell, **patch}
        with pytest.raises((WorkspaceError, ValueError)):
            apply_edit_route_evidence(base, edit_route_evidence(base, [changed]))
    with pytest.raises(WorkspaceError):
        apply_edit_route_evidence(base, edit_route_evidence(base, [cell, deepcopy(cell)]))


def test_forked_planning_baseline_retains_day_anchors(tmp_path):
    current = compiler(tmp_path)
    scenario = current._base_bundle.run_manifest["scenario"]
    days = deepcopy(scenario["days"])
    days[0]["start_anchor_id"] = "hotel_zephyr_san_francisco"
    bundle = {
        "plan": current.parent_plan,
        "route_matrix": current._base_bundle.route_matrix,
        "days": days,
        "place_sources": scenario["place_sources"],
        "excluded_stop_ids": [],
    }
    bound = current.for_parent(current.parent_plan, planning_bundle=bundle)
    inherited = bound.for_parent(bound.parent_plan)
    assert inherited._planning_baseline_bundle == bundle
    assert inherited._runtime_inputs()[1].start_anchor_by_day[1] == "hotel_zephyr_san_francisco"


def test_corrupt_route_cache_fails_without_retrying_provider(tmp_path, roads):
    current = compiler(tmp_path)
    operation = {"type": "set_stop_day", "target": "golden_gate_bridge", "parameters": {"day": 2}}
    current.compile([operation], accepted_plan_id=current.parent_plan_id)
    before = len(roads)
    cache = next((current.planning_state_root / "route_edits").glob("*.json"))
    saved = json.loads(cache.read_text())
    for raw in ["invalid-json", json.dumps({**saved, "content_hash": "0" * 64})]:
        cache.write_text(raw)
        with pytest.raises(WorkspaceError, match="route_edit_evidence_invalid"):
            current.compile([operation], accepted_plan_id=current.parent_plan_id)
        assert len(roads) == before
