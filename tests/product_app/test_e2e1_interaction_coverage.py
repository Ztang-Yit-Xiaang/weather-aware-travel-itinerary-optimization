"""Synthetic coverage-projection tests; no browser, server, router or provider calls."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import e2e1_interaction_coverage as coverage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _registry():
    return json.loads((ROOT / "configs/e2e1_interaction_coverage.json").read_text(encoding="utf-8"))


def _snapshot(context="accepted_child"):
    return {
        "context": context,
        "session_id": "session_unit",
        "plan_id": "parent_unit",
        "plan_content_hash": "parent_hash_unit",
        "artifact": "unit_fixture.json",
        "capabilities": {
            "typed_edit_capabilities": {
                "operations": {
                    "set_stop_duration": {
                        "enabled": True,
                        "preview_executable": True,
                        "feedback_tier": "conditional",
                        "supported_evaluated_modes": ["exact"],
                        "draft_only_modes": ["preferred", "minimum", "maximum", "range"],
                    }
                }
            }
        },
    }


def _fixture(tmp_path, *, context="accepted_child"):
    registry = _registry()
    mapping = next(row for row in registry["rows"] if row["operation"] == "set_stop_duration")
    registry.update(rows=[mapping], unverified_requirements=[], required_contexts=[context])
    journey = mapping["journeys"][0]
    base = tmp_path / "suites" / journey["browser_mode"] / journey["case_directory"]
    base.mkdir(parents=True)
    for name in journey["evidence"]:
        (base / name).write_text(json.dumps({"assertions_passed": True}), encoding="utf-8")
    operation = {
        "type": "set_stop_duration",
        "target": "griffith_observatory",
        "parameters": {"duration": {"mode": "exact", "preferred_minutes": 60}},
        "source": "map",
    }
    stored = {**operation, "operation_id": "operation_unit"}
    session = {"session_id": "session_unit", "accepted_plan_id": "parent_unit", "draft": [stored]}
    stage = {
        "schema_version": "e2e1-product-http-io-v1",
        "method": "POST",
        "response_status_code": 200,
        "url": "http://127.0.0.1:8127/api/sessions/session_unit/draft/operations",
        "request_body_utf8": json.dumps(operation),
        "response_body_utf8": json.dumps({"operation": stored, "session": session}),
    }
    preview = {
        **stage,
        "url": "http://127.0.0.1:8127/api/sessions/session_unit/preview",
        "request_body_utf8": '{"expected_revision": 1}',
        "response_body_utf8": json.dumps(
            {
                "session": session,
                "proposal": {
                    "state": "eligible",
                    "parent_plan_id": "parent_unit",
                    "parent_plan_content_hash": "parent_hash_unit",
                    "child_plan_id": "child_unit",
                },
            }
        ),
    }
    (base / "http_001.json").write_text(json.dumps(stage), encoding="utf-8")
    (base / "http_002.json").write_text(json.dumps(preview), encoding="utf-8")
    suites = [
        {
            "mode": journey["browser_mode"],
            "status": "passed",
            "test_nodeids": ["explicit_synthetic_unit_fixture::" + journey["test_name"]],
        }
    ]
    return registry, suites, [_snapshot(context)], base, stage, preview


def test_source_inventory_names_all_three_authoritative_operation_groups():
    from itinerary_system.product_app.draft_compiler import LEGACY_CAPABILITY_OPERATIONS
    from itinerary_system.product_app.interaction_contracts import TYPED_EDIT_OPERATION_NAMES
    from itinerary_system.product_app.workspace import WorkspaceStore

    registry = _registry()
    groups = {
        name: {row["operation"] for row in registry["rows"] if row["capability_group"] == name}
        for name in ("draft_capabilities", "typed_edit_capabilities", "map_edit_capabilities")
    }
    # remove_stop is one of the legacy repair operations again: it may combine with other edits,
    # except on a dated whole-trip plan, where the compiler keeps it in its own draft.
    assert "remove_stop" in LEGACY_CAPABILITY_OPERATIONS
    assert groups["draft_capabilities"] - {"replan_trip"} == LEGACY_CAPABILITY_OPERATIONS
    replans = [row for row in registry["rows"] if row["operation"] == "replan_trip"]
    assert len(replans) == 1
    fields = (
        "action_id",
        "operation",
        "capability_group",
        "source_file",
        "selector",
        "contexts",
        "external_gate",
        "variant_source",
        "journeys",
    )
    assert {key: replans[0][key] for key in fields} == {
        "action_id": "copilot_replan_trip",
        "operation": "replan_trip",
        "capability_group": "draft_capabilities",
        "source_file": "src/itinerary_system/product_app/static/js/copilot.js",
        "selector": '.copilot-proposal-actions button[aria-label="Add to draft: trip plan"]',
        "contexts": ["original", "accepted_child"],
        "external_gate": "official_live_replan_original_and_accepted_child_required",
        "variant_source": "operation",
        "journeys": [],
    }
    assert groups["typed_edit_capabilities"] == set(TYPED_EDIT_OPERATION_NAMES)
    assert groups["map_edit_capabilities"] == WorkspaceStore.CONFIRMED_MAP_OPERATIONS
    expected_count = (
        len(LEGACY_CAPABILITY_OPERATIONS)
        + len(TYPED_EDIT_OPERATION_NAMES)
        + len(WorkspaceStore.CONFIRMED_MAP_OPERATIONS)
        + 1
    )
    assert len({row["action_id"] for row in registry["rows"]}) == len(registry["rows"]) == expected_count
    assert all(all(row.get(field) for field in coverage.MAPPING_FIELDS) for row in registry["rows"])
    assert all(row["contexts"] == ["original", "accepted_child"] for row in registry["rows"])
    assert registry["unverified_requirements"]
    assert registry["status"] == "source_inventory_complete_runtime_coverage_incomplete"


def test_one_exact_mode_does_not_cover_four_draft_only_modes(tmp_path):
    registry, suites, snapshots, *_ = _fixture(tmp_path)
    result = coverage.coverage_report(snapshots, suites, registry, tmp_path)
    assert result["passed"] is False
    variants = {row["id"]: row["covered"] for row in result["enabled_interactions"][0]["variants"]}
    assert variants == {"exact": True, "preferred": False, "minimum": False, "maximum": False, "range": False}
    (proof,) = result["runtime_operation_evidence"]
    assert proof["parent_plan_id"] == "parent_unit"
    assert proof["parent_plan_content_hash"] == "parent_hash_unit"


def test_foreign_parent_operation_cannot_cover_authoritative_snapshot(tmp_path, monkeypatch):
    registry = _registry()
    mapping = next(row for row in registry["rows"] if row["operation"] == "set_stop_duration")
    registry.update(rows=[mapping], unverified_requirements=[], required_contexts=["accepted_child"])
    observation = {
        "action_id": mapping["action_id"],
        "context": "accepted_child",
        "variant": "exact",
        "feedback_tier": "evaluated",
        "parent_plan_id": "transient_parent",
        "parent_plan_content_hash": "transient_hash",
    }
    monkeypatch.setattr(coverage, "collect_verified_operations", lambda *args: [observation])
    result = coverage.coverage_report([_snapshot()], [], registry, tmp_path)
    exact = next(row for row in result["enabled_interactions"][0]["variants"] if row["id"] == "exact")
    assert exact["covered"] is False and exact["runtime_evidence"] == []
    assert result["passed"] is False


def test_cross_suite_parent_binding_ignores_disposable_session_but_not_identity():
    parent = _snapshot()
    other_session = {**parent, "session_id": "independent_browser_session"}
    assert coverage.same_authoritative_parent(parent, other_session)
    for key in ("context", "plan_id", "plan_content_hash"):
        assert not coverage.same_authoritative_parent(parent, {**other_session, key: "foreign"})


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "accepted_hash",
        "accepted_id",
        "operation_id",
        "returned_parameters",
        "test_name",
        "missing_artifact",
        "wrong_context",
        "failed_suite",
        "path_escape",
        "malformed_http",
    ],
)
def test_plausible_but_unbound_evidence_never_covers_exact_mode(tmp_path, fault):
    registry, suites, snapshots, base, stage, preview = _fixture(tmp_path)
    if fault == "source":
        request = json.loads(stage["request_body_utf8"])
        request["source"] = "copilot"
        stage["request_body_utf8"] = json.dumps(request)
    elif fault in {"accepted_hash", "accepted_id"}:
        response = json.loads(preview["response_body_utf8"])
        response["proposal"]["parent_plan_content_hash" if fault == "accepted_hash" else "parent_plan_id"] = "other"
        preview["response_body_utf8"] = json.dumps(response)
    elif fault == "operation_id":
        response = json.loads(preview["response_body_utf8"])
        response["session"]["draft"][0]["operation_id"] = "other"
        preview["response_body_utf8"] = json.dumps(response)
    elif fault == "returned_parameters":
        response = json.loads(stage["response_body_utf8"])
        response["operation"]["parameters"] = {"duration": {"mode": "preferred"}}
        stage["response_body_utf8"] = json.dumps(response)
    elif fault == "test_name":
        suites[0]["test_nodeids"] = ["unit_fixture::unrelated_green_test"]
    elif fault == "missing_artifact":
        registry["rows"][0]["journeys"][0]["evidence"].append("not_captured.json")
    elif fault == "wrong_context":
        snapshots[0]["context"] = "original"
    elif fault == "failed_suite":
        suites[0]["status"] = "failed"
    elif fault == "path_escape":
        registry["rows"][0]["journeys"][0]["case_directory"] = "../outside"
    elif fault == "malformed_http":
        stage["request_body_utf8"] = "not JSON"
    (base / "http_001.json").write_text(json.dumps(stage), encoding="utf-8")
    (base / "http_002.json").write_text(json.dumps(preview), encoding="utf-8")
    result = coverage.coverage_report(snapshots, suites, registry, tmp_path)
    assert result["passed"] is False
    assert result["runtime_operation_evidence"] == []
    assert not any(row["covered"] for row in result["enabled_interactions"][0]["variants"])
    if fault == "malformed_http":
        assert {"code": "interaction_runtime_evidence_invalid"} in result["findings"]


def test_passed_node_without_actual_http_is_not_coverage(tmp_path):
    registry, suites, snapshots, base, *_ = _fixture(tmp_path)
    registry["rows"][0]["journeys"][0]["case_directory"] = "unrecorded_case"
    result = coverage.coverage_report(snapshots, suites, registry, tmp_path)
    assert result["passed"] is False
    assert result["runtime_operation_evidence"] == []


def test_unsupported_role_and_map_tier_are_not_reported_as_evaluated():
    from itinerary_system.product_app.interaction_contracts import typed_edit_capabilities

    group = typed_edit_capabilities()
    role = coverage.required_variants("set_stop_role", group["operations"]["set_stop_role"], group)
    assert len(role) == 10
    assert {row["id"] for row in role if row["feedback_tier"] == "evaluated"} == {
        "attraction",
        "activity",
        "meal",
        "rest_stop",
        "scenic_stop",
        "origin",
        "destination",
    }
    assert {row["id"] for row in role if row["feedback_tier"] == "draft_only"} == {
        "lodging",
        "transport_hub",
        "route_waypoint",
    }
    result = coverage.required_variants(
        "add_custom_waypoint", {"enabled": True, "feedback_tier": "route_checked", "preview_executable": False}, {}
    )
    assert result == [{"id": "default", "feedback_tier": "route_checked"}]


def test_capability_cannot_remove_conditional_modes_to_bypass_gate():
    capability = deepcopy(_snapshot()["capabilities"]["typed_edit_capabilities"]["operations"]["set_stop_duration"])
    del capability["draft_only_modes"]
    assert coverage.required_variants("set_stop_duration", capability, {}) == [
        {"id": "invalid_conditional_contract", "feedback_tier": "invalid"}
    ]


def test_missing_registry_or_malformed_capability_returns_stable_finding():
    assert coverage.coverage_report([], [], None)["findings"] == [{"code": "interaction_registry_invalid"}]
    snapshot = _snapshot()
    snapshot["capabilities"]["typed_edit_capabilities"]["operations"]["set_stop_duration"] = None
    result = coverage.coverage_report(
        [snapshot], [], {"required_contexts": [], "rows": [], "unverified_requirements": []}
    )
    assert result["findings"] == [{"code": "runtime_capability_operation_invalid", "operation": "set_stop_duration"}]


def test_exact_chat_sse_is_not_misparsed_as_an_operation_response(tmp_path):
    registry, suites, snapshots, base, *_ = _fixture(tmp_path)
    chat = {
        "schema_version": "e2e1-product-http-io-v1",
        "method": "POST",
        "response_status_code": 200,
        "url": "http://127.0.0.1:8127/api/sessions/session_unit/copilot/messages",
        "request_body_utf8": '{"text": "unit fixture"}',
        "response_body_utf8": "event: done\ndata: {}\n\n",
    }
    (base / "http_003.json").write_text(json.dumps(chat), encoding="utf-8")
    result = coverage.coverage_report(snapshots, suites, registry, tmp_path)
    assert len(result["runtime_operation_evidence"]) == 1
    assert not any(row["code"] == "interaction_runtime_evidence_invalid" for row in result["findings"])


def _official_gate_fixture():
    registry = _registry()
    mapping = next(row for row in registry["rows"] if row["operation"] == "replan_trip")
    registry.update(rows=[mapping], unverified_requirements=[], required_contexts=["original", "accepted_child"])
    snapshots = []
    cases = []
    for context in ("original", "accepted_child"):
        snapshot = _snapshot(context)
        snapshot.update(
            plan_id="parent_" + context,
            plan_content_hash="hash_" + context,
            capabilities={
                "draft_capabilities": {"operations": {"replan_trip": {"enabled": True, "preview_executable": True}}}
            },
        )
        snapshots.append(snapshot)
        cases.append(
            {
                "context": context,
                "parent_plan_id": snapshot["plan_id"],
                "parent_plan_content_hash": snapshot["plan_content_hash"],
                "test_name": "test_official_live_replan_preserves_accepted_plan[" + context + "]",
                "operation_artifact": context + "/browser_assertions.json",
                "preview_artifact": context + "/replan_preview.json",
                "child_plan_id": "new_" + context,
            }
        )
    result = {
        "verified": True,
        "required_for_full_phase": True,
        "zero_egress_claimed": False,
        "official_GETs": 26,
        "OpenAI_calls": 0,
        "cases": cases,
        "guide_positive_verified": False,
        "guide_gate_status": "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS",
        "yosemite_outcomes": [
            {"context": context, "outcome": "safe_refusal"} for context in ("original", "accepted_child")
        ],
        "guide_control_proofs": [],
    }
    return registry, snapshots, result


def test_core_success_keeps_missing_official_lane_explicitly_required_and_uncovered():
    registry, snapshots, _ = _official_gate_fixture()
    conditional = registry["external_gate_policy"]["conditional_control_requirements"]
    assert conditional == {
        binding: {
            "gate": gate,
            "contexts": ["original", "accepted_child"],
            "required_for_full_phase": True,
            "required_for_deterministic_aggregate": False,
        }
        for bindings, gate in (
            (("hosted_sign_in", "hosted_sign_out"), "hosted_auth_controls_runtime_acceptance_pending"),
            (("yosemite_guide_open", "yosemite_guide_day"), "official_live_yosemite_positive_guide_controls_required"),
        )
        for binding in bindings
    }
    report = coverage.coverage_report(snapshots, [], registry)
    assert report["passed"] is True  # Core scope, like its separate paid-website requirement.
    assert report["full_phase_completion_claimed"] is False
    assert report["official_live_replan_verified"] is False
    gate = next(row for row in report["external_gates"] if row["requirement"].startswith("official_live_replan"))
    assert gate["required_for_full_phase"] is True and gate["verified"] is False
    assert gate["contexts"] == ["original", "accepted_child"]
    assert all(
        row["capability"]["enabled"] is True
        and row["covered"] is False
        and row["status"] == "required_official_live_pending"
        for row in report["enabled_interactions"]
    )
    assert report["runtime_operation_evidence"] == []
    assert report["official_live_positive_guide_verified"] is False


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "one_context",
        "duplicate_context",
        "foreign_parent",
        "core_zero_egress_claim",
        "OpenAI",
        "no_official_GETs",
        "failed_verification",
    ],
)
def test_only_both_canonical_official_contexts_close_required_external_rows(tmp_path, monkeypatch, fault):
    import verify_e2e1_official_live_replan as official

    registry, snapshots, result = _official_gate_fixture()
    if fault == "one_context":
        result["cases"].pop()
    elif fault == "duplicate_context":
        result["cases"][1] = result["cases"][0]
    elif fault == "foreign_parent":
        result["cases"][1]["parent_plan_content_hash"] = "foreign"
    elif fault == "core_zero_egress_claim":
        result["zero_egress_claimed"] = True
    elif fault == "OpenAI":
        result["OpenAI_calls"] = 1
    elif fault == "no_official_GETs":
        result["official_GETs"] = 0
    elif fault == "failed_verification":
        result["verified"] = False
    monkeypatch.setattr(official, "verify", lambda root: result)
    report = coverage.coverage_report(snapshots, [], registry, official_live_directory=tmp_path)
    assert report["official_live_replan_verified"] is (fault is None)
    assert all(row["covered"] is (fault is None) for row in report["enabled_interactions"])
    assert report["official_live_positive_guide_verified"] is False
    guide = next(
        row
        for row in report["external_gates"]
        if row["requirement"] == "official_live_yosemite_positive_guide_controls_required"
    )
    assert guide["required_for_full_phase"] is True and guide["verified"] is False
    if fault is None:
        assert guide["status"] == "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS" and guide["positive_control_proofs"] == []
    if fault is not None:
        assert report["runtime_operation_evidence"] == []


@pytest.mark.parametrize(
    "fault",
    [
        "required_false",
        "required_int",
        "required_string",
        "core_lane",
        "guide_waiver",
        "one_context",
        "other_verifier",
        "malformed_policy",
        "removed_policy",
        "conditional_missing",
        "conditional_wrong_gate",
        "conditional_core_true",
        "conditional_nonbool",
        "hosted_wrong_gate",
        "hosted_waiver",
    ],
)
def test_registry_cannot_waive_or_relabel_required_official_and_guide_gates(fault):
    registry, snapshots, _ = _official_gate_fixture()
    policy = registry["external_gate_policy"]
    if fault == "required_false":
        policy["official_live_replan_required_for_full_phase"] = False
    elif fault == "required_int":
        policy["official_live_replan_required_for_full_phase"] = 1
    elif fault == "required_string":
        policy["official_live_replan_required_for_full_phase"] = "true"
    elif fault == "core_lane":
        policy["official_live_replan_required_for_deterministic_aggregate"] = True
    elif fault == "guide_waiver":
        policy["official_live_positive_yosemite_guide_required_for_full_phase"] = False
    elif fault == "one_context":
        policy["official_live_replan_contexts"] = ["original"]
    elif fault == "other_verifier":
        policy["official_live_replan_verifier"] = "scripts/verify_e2e1_live_copilot_chat.py"
    elif fault == "malformed_policy":
        registry["external_gate_policy"] = []
    elif fault == "removed_policy":
        del registry["external_gate_policy"]
    elif fault == "conditional_missing":
        del policy["conditional_control_requirements"]
    elif fault == "conditional_wrong_gate":
        policy["conditional_control_requirements"]["yosemite_guide_open"]["gate"] = (
            "official_live_replan_runtime_acceptance"
        )
    elif fault == "conditional_core_true":
        policy["conditional_control_requirements"]["yosemite_guide_day"]["required_for_deterministic_aggregate"] = True
    elif fault == "conditional_nonbool":
        policy["conditional_control_requirements"]["yosemite_guide_day"]["required_for_full_phase"] = 1
    elif fault == "hosted_wrong_gate":
        policy["conditional_control_requirements"]["hosted_sign_in"]["gate"] = (
            "official_live_yosemite_positive_guide_controls_required"
        )
    elif fault == "hosted_waiver":
        policy["conditional_control_requirements"]["hosted_sign_out"]["required_for_full_phase"] = False
    report = coverage.coverage_report(snapshots, [], registry)
    assert report["passed"] is False and report["official_live_replan_verified"] is False
    assert {"code": "official_live_registry_policy_invalid"} in report["findings"]
    assert all(row["covered"] is False for row in report["enabled_interactions"])
    assert (
        len([row for row in report["external_gates"] if row["required_for_full_phase"] and row["verified"] is False])
        >= 2
    )
