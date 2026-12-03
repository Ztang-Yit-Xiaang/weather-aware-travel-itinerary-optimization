"""Synthetic verified-receipt fixtures; no actual browser/provider claims."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import e2e1_interaction_coverage as coverage  # noqa: E402
import e2e1_runtime_gate_coverage as gates  # noqa: E402


def bundle(directory, mode, artifacts, *, source_inputs=()):
    root = directory / "suites" / mode
    files = []
    for name, value in artifacts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        path.write_bytes(data)
        files.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
    data = json.dumps({"provider_calls": 0, "files": files, "source_inputs": list(source_inputs)}).encode()
    (root / "file_io_manifest.json").write_bytes(data)
    return {
        "mode": mode,
        "status": "passed",
        "verification": {"verified": True, "provider_calls": 0, "manifest_sha256": hashlib.sha256(data).hexdigest()},
    }


def lifecycle(directory):
    artifacts = {}
    original_cases = (
        "clarification_reload",
        "preference_memory",
        "capacity_turns",
        "capacity_bytes",
        "fake_sdk_cancel",
    )
    for case in (
        *original_cases,
        *(name + "_accepted_child" for name in original_cases if name != "clarification_reload"),
    ):
        original_name = case.removesuffix("_accepted_child")
        prefix = "conversation/" + case + "/"
        artifacts[prefix + "trace.json"] = {
            "schema_version": "conversation-browser-v1",
            "scenario": case,
            "assertions_passed": True,
            "blocked_attempt_delta": 0,
            "old_conversation_id": "old",
            "new_conversation_id": "new",
        }
        artifacts[prefix + "provider_scope.json"] = {
            "real_chat_endpoint": True,
            "internal_api_mocked": False,
            "live_provider_call_count": 0,
            "live_openai_connectivity_proven": False,
            "fake_sdk_attempt_count": int(original_name == "fake_sdk_cancel"),
        }
        if original_name != case:
            identity = {"active_plan_id": "child", "active_plan_content_hash": "hash"}
            artifacts[prefix + "trace.json"].update(context="accepted_child", initial=identity, final=identity)
            artifacts[prefix + "accepted_baseline_artifacts.json"] = {
                "context": "accepted_child",
                "accepted_map": identity,
                "original": {"active_plan_id": "parent"},
            }
            artifacts[prefix + "context_control_final.json"] = {
                "accepted_plan_id": "child",
                "accepted_plan_content_hash": "hash",
                "draft_operations": [],
            }
        if original_name == "fake_sdk_cancel":
            for phase in ("cancel", "retry"):
                artifacts[prefix + f"dispatch_after_{phase}.json"] = {"attempt_count": 1, "outcome": "unknown"}
    return [
        bundle(directory, "conversation", artifacts),
        bundle(
            directory,
            "chat-closure",
            {
                "chat_closure/accepted_child/browser_assertions.json": {
                    "assertions_passed": True,
                    "context": "accepted_child",
                },
                "chat_closure/accepted_child/context_accepted_transition.json": {
                    "accepted_plan_id": "child",
                    "accepted_plan_content_hash": "hash",
                    "conversation_memory": {"plan_id": "child", "plan_content_hash": "hash"},
                },
            },
        ),
    ]


def negatives(directory):
    artifacts = {}
    for context in ("original", "accepted_child"):
        prefix = "capability_controls/" + context + "/"
        duration = {
            "type": "set_stop_duration",
            "target": "stop",
            "parameters": {
                "duration": {"mode": "range", "preferred_minutes": None, "minimum_minutes": 45, "maximum_minutes": 90}
            },
        }
        replacement = {"type": "replace_nearby", "target": "other", "parameters": {"candidate_id": "candidate"}}
        cross = [
            {
                "first": first,
                "context": context,
                "assertions_passed": True,
                "second_operation_disabled": True,
                "second_stage_request_delta": 0,
                "first_operation": duration if first == "duration" else replacement,
                "second_operation": replacement if first == "duration" else duration,
                "selected_candidate_id": "candidate",
                "second_control": {
                    "control": {
                        "id": "draft-replace" if first == "duration" else None,
                        "operation": None if first == "duration" else "set_stop_duration",
                        "path": "/app/itinerary",
                        "visible": True,
                        "disabled": True,
                        "fields": None
                        if first == "duration"
                        else {"duration_mode": "range", "duration-minimum": "45", "duration-maximum": "90"},
                    }
                },
            }
            for first in (("duration", "replacement") if context == "original" else ())
        ]
        artifacts[prefix + "browser_assertions.json"] = {"assertions_passed": True, "cross_family_cases": cross}
        artifacts[prefix + "cross_family_assertions.json"] = cross
        artifacts[prefix + "capability_snapshot.json"] = {
            "capabilities": {
                "typed_edit_capabilities": {
                    "operations": {
                        "set_stop_duration": {
                            "enabled": True,
                            "supported_evaluated_modes": ["exact"],
                            "draft_only_modes": ["range"],
                        }
                    }
                }
            }
        }
        artifacts[prefix + "operation_assertions.json"] = [
            {
                "operation": "set_stop_duration",
                "variant": "range",
                "assertions_passed": True,
                "context": context,
                "feedback_tier": "draft_only",
            }
        ]
    return [bundle(directory, "capability-controls", artifacts)]


def report(root, suites, requirement):
    return gates.gate_report(root, suites, {"unverified_requirements": [requirement]}, coverage.required_variants)


@pytest.mark.parametrize(
    "factory,requirement", [(lifecycle, gates.CONVERSATION_GATE), (negatives, gates.NEGATIVE_GATE)]
)
def test_only_complete_bound_runtime_receipts_discharge_requirement(tmp_path, factory, requirement):
    result = report(tmp_path, factory(tmp_path), requirement)
    assert result["findings"] == [] and result["requirements"][0]["passed"] is True
    assert result["requirements"][0]["evidence"]
    assert result["full_phase_completion_claimed"] is False
    assert result["external_gates"][0]["verified"] is False


@pytest.mark.parametrize("fault", ["exact_mode", "missing_input", "enabled_control", "second_post", "foreign_context"])
def test_cross_family_negative_gate_rejects_hash_bound_but_misleading_receipts(tmp_path, fault):
    suites = negatives(tmp_path)
    directory = tmp_path / "suites/capability-controls"
    manifest = json.loads((directory / "file_io_manifest.json").read_text())
    artifacts = {row["path"]: json.loads((directory / row["path"]).read_text()) for row in manifest["files"]}
    prefix = "capability_controls/original/"
    rows = artifacts[prefix + "cross_family_assertions.json"]
    if fault == "exact_mode":
        rows[0]["first_operation"]["parameters"]["duration"]["mode"] = "exact"
    elif fault == "missing_input":
        rows[0].pop("second_operation")
    elif fault == "enabled_control":
        rows[0]["second_control"]["control"]["disabled"] = False
    elif fault == "second_post":
        rows[0]["second_stage_request_delta"] = 1
    else:
        rows[0]["context"] = "accepted_child"
    artifacts[prefix + "browser_assertions.json"]["cross_family_cases"] = rows
    suites[0] = bundle(tmp_path, "capability-controls", artifacts)
    result = report(tmp_path, suites, gates.NEGATIVE_GATE)
    assert result["findings"] and result["requirements"][0]["passed"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "suite_failed",
        "verification_absent",
        "manifest_changed",
        "artifact_changed",
        "artifact_missing",
        "provider_count",
        "boolean_provider_count",
    ],
)
def test_plausible_pass_or_unbound_mutated_receipt_never_clears_requirement(tmp_path, fault):
    suites = lifecycle(tmp_path)
    if fault == "suite_failed":
        suites[0]["status"] = "failed"
    elif fault == "verification_absent":
        suites[0].pop("verification")
    elif fault in {"provider_count", "boolean_provider_count"}:
        suites[0]["verification"]["provider_calls"] = 1 if fault == "provider_count" else False
    elif fault == "manifest_changed":
        (tmp_path / "suites/conversation/file_io_manifest.json").write_text("{}")
    else:
        path = tmp_path / "suites/conversation/conversation/capacity_bytes/trace.json"
        if fault == "artifact_missing":
            path.unlink()
        else:
            path.write_text('{"assertions_passed":true}')
    result = report(tmp_path, suites, gates.CONVERSATION_GATE)
    assert result["requirements"][0]["passed"] is False and result["findings"]


def test_registering_all_modes_is_not_lifecycle_coverage(tmp_path):
    result = report(tmp_path, [{"mode": "conversation", "status": "passed"}], gates.CONVERSATION_GATE)
    assert result["requirements"][0]["reason"] == "independently_passed_suite_missing"


def test_missing_accepted_memory_scope_prevents_original_only_completion(tmp_path):
    suites = lifecycle(tmp_path)
    suites.pop()
    assert report(tmp_path, suites, gates.CONVERSATION_GATE)["findings"]


def test_deterministic_gate_can_pass_without_claiming_live_website_connectivity(tmp_path):
    result = coverage.coverage_report(
        [], [], {"rows": [], "required_contexts": [], "unverified_requirements": []}, tmp_path
    )
    assert result["passed"] is True and result["full_phase_completion_claimed"] is False
    (external,) = result["external_gates"]
    assert external["required_for_full_phase"] is True and external["required_for_deterministic_aggregate"] is False
    assert external["verified"] is False and external["evidence_directory"] is None


def test_source_control_with_no_registry_row_is_reported_not_ignored(tmp_path):
    source = tmp_path / "src/itinerary_system/product_app/static/js"
    source.mkdir(parents=True)
    (source / "app.js").write_text('$("#new-control").addEventListener("click", execute);')
    (source / "copilot.js").write_text('$("#known").addEventListener("submit", submit);')
    inventory = gates.source_controls(tmp_path)
    assert {(row["selector"], row["event"]) for row in inventory} == {("#new-control", "click"), ("#known", "submit")}
    known = source_mapping(inventory[1])
    _, unmatched, stale = gates.binding_inventory(
        {"source_bindings": [known], "required_contexts": ["original"]}, inventory
    )
    assert unmatched == [inventory[0]] and stale == []


def test_missing_control_source_file_has_stable_failure(tmp_path):
    result = gates.gate_report(
        tmp_path, [], {"unverified_requirements": [gates.CONTROL_GATE]}, coverage.required_variants, root=tmp_path
    )
    assert result["requirements"][0]["reason"] == "control_source_inventory_unavailable"


def test_generated_or_variable_control_does_not_disappear_from_source_inventory(tmp_path):
    source = tmp_path / "src/itinerary_system/product_app/static/js"
    source.mkdir(parents=True)
    (source / "app.js").write_text('form.addEventListener("submit", dispatch);')
    (source / "copilot.js").write_text('control.addEventListener("click", action);')
    (source / "compare.js").write_text('container.querySelector("#compare-back").addEventListener("click", onBack);')
    inventory = gates.source_controls(tmp_path)
    assert len(inventory) == 3
    dynamic = [row for row in inventory if row["selector"] is None]
    assert len(dynamic) == 2 and all(row["binding_kind"] == "unresolved_dynamic_binding" for row in dynamic)
    assert any(row["selector"] == "#compare-back" for row in inventory)


def source_mapping(source):
    return {
        "binding_id": "help",
        "source_file": source["source_file"],
        "source_anchor": source["source_anchor"],
        "anchor_occurrence": source["anchor_occurrence"],
        "source_selector": source["selector"],
        "event": source["event"],
        "selectors": [source["selector"] or ".actual-generated-control"],
        "owner": "source-owner",
        "action_semantics": "Open help",
        "availability": "product",
        "kind": "control",
        "contexts": ["original"],
        "execution_credit": "real journey",
    }


def test_all_current_literal_dynamic_and_responsive_bindings_have_exact_explicit_mappings():
    registry = json.loads((gates.ROOT / "configs/e2e1_interaction_coverage.json").read_text())
    rows = gates.source_controls()
    mapped, unmatched, stale = gates.binding_inventory(registry, rows)
    assert len(rows) == len(mapped) == 121 and unmatched == stale == []
    added = {
        row["binding_id"]: row["required_execution_selectors"]
        for row in mapped
        if row["binding_id"]
        in {
            "hosted_sign_out",
            "hosted_sign_in",
            "interest_places_refresh",
            "interest_regions_retry",
            "interest_search_area",
            "interest_search_radius",
            "evidence_download",
        }
    }
    assert added == {
        "hosted_sign_out": ["#hosted-sign-out"],
        "hosted_sign_in": ["form.hosted-login"],
        "interest_places_refresh": ["#refresh-interest-place-data"],
        "interest_regions_retry": ["#retry-interest-regions"],
        "interest_search_area": ["#interest-search-area"],
        "interest_search_radius": ["#interest-radius"],
        "evidence_download": ["#evidence-download"],
    }
    recovery = {
        row["binding_id"]: row
        for row in mapped
        if row["binding_id"]
        in [
            "refresh_current_workspace",
            "refresh_protected_workspace",
            "check_saved_action",
            "retry_saved_action",
            "cancel_pending_action",
            "retry_draft_impact",
        ]
    }
    assert {key: row["source_selector"] for key, row in recovery.items()} == {
        "refresh_current_workspace": "[data-refresh-current-workspace]",
        "refresh_protected_workspace": "[data-repair-pending-mutation]",
        "check_saved_action": "[data-check-pending-mutation]",
        "retry_saved_action": "[data-retry-pending-mutation]",
        "cancel_pending_action": "[data-cancel-pending-mutation]",
        "retry_draft_impact": "[data-retry-draft-impact]",
    }
    assert all(row["required_execution_selectors"] == [row["source_selector"]] for row in recovery.values())
    dynamic = [row for row in mapped if row["source_selector"] is None]
    assert len(dynamic) == 17
    assert next(row for row in dynamic if row["binding_id"] == "compare_responsive")["kind"] == "responsive_lifecycle"
    assert next(row for row in mapped if row["binding_id"] == "navigate_global")["required_execution_selectors"] == [
        prefix + '[data-route="/app/' + route + '"]'
        for prefix in (".nav-item", ".mobile-nav button")
        for route in ("itinerary", "map", "repairs", "compare", "evidence")
    ]


@pytest.mark.parametrize("fault", ["anchor", "owner", "selector", "duplicate"])
def test_source_binding_registration_cannot_guess_a_new_alias_or_drop_owner(fault):
    source = {
        "source_file": "app.js",
        "source_anchor": "actual listener",
        "anchor_occurrence": 0,
        "selector": "#help-button",
        "event": "click",
    }
    mapping = source_mapping(source)
    if fault == "anchor":
        mapping["source_anchor"] = "different listener"
    elif fault == "selector":
        mapping["source_selector"] = "#different"
    elif fault == "owner":
        mapping["owner"] = ""
    registry = {"source_bindings": [mapping] * (2 if fault == "duplicate" else 1), "required_contexts": ["original"]}
    if fault in {"owner", "duplicate"}:
        with pytest.raises(gates.ReceiptError):
            gates.binding_inventory(registry, [source])
    else:
        assert gates.binding_inventory(registry, [source])[1]


def general_fixture():
    source = {
        "source_file": "app.js",
        "source_anchor": "actual listener",
        "anchor_occurrence": 0,
        "selector": "#help-button",
        "event": "click",
    }
    binding = source_mapping(source)
    parent = {"active_plan_id": "parent", "active_plan_content_hash": "p-hash"}
    event = {
        "trusted": True,
        "type": "click",
        "at": 1000,
        "matches": [{"binding_id": "help", "selector": "#help-button"}],
        "ancestors": [{"id": "help-button", "attributes": {}}],
    }
    observation = {
        "phase": "help_before",
        "context": "original",
        "binding_id": "help",
        "selector": "#help-button",
        "observed_count": 1,
        "controls": [{"visible": True, "disabled": False, "attributes": {}}],
    }
    journey = {
        "phase": "help",
        "binding_id": "help",
        "selector": "#help-button",
        "context": "original",
        "outcome": {"selector": "#info-dialog", "visible": True},
        "dom_result": {"visible": True},
        "trusted_events": [event],
        "accepted_plan_id": "parent",
        "accepted_plan_content_hash": "p-hash",
        "draft": [],
        "assertions_passed": True,
        "http_files": [],
    }
    return source, binding, parent, event, observation, journey


def selection_fixture(kind):
    from copy import deepcopy

    import verify_e2e1_vertical_slice as core

    parent = {
        "active_plan_id": "a",
        "active_plan_content_hash": "hash-a",
        "rendered_map_plan_id": "a",
        "rendered_geometry_hash": "g-a",
        "rendered_marker_ids": ["stop"],
    }
    plans = [
        {
            "plan_id": name,
            "content_hash": "hash-" + name,
            "stops": {"features": [{"properties": {"stop_id": "stop", "day": 6}}]},
            "validated_legs": {"features": [{"properties": {"route_leg_id": "leg", "day": 6}}]},
        }
        for name in ("a", "b", "c")
    ]
    before = {
        "session_id": "session",
        "revision": 4,
        "accepted_plan_id": "a",
        "draft": [],
        "selected_stop_id": None,
        "selected_segment_id": None,
        "selected_candidate_id": None,
        "selected_alternative_id": "b",
        "selected_day": 5,
    }
    attributes = {
        "select_day": {"data-day": "6", "data-stop": "stop"},
        "text_select_stop": {"data-geo-day": "6", "data-geo-stop": "stop"},
        "text_select_leg": {"data-geo-route-leg": "leg"},
        "candidate_select": {"id": "registered-candidate"},
        "compare_select": {"data-compare-option": "c"},
    }[kind]
    change = (
        {"selected_day": 6, "selected_stop_id": "stop", "selected_segment_id": None}
        if kind in {"select_day", "text_select_stop"}
        else {"selected_day": 6, "selected_segment_id": "leg", "selected_stop_id": None}
        if kind == "text_select_leg"
        else {"selected_candidate_id": "candidate"}
        if kind == "candidate_select"
        else {"selected_alternative_id": "c"}
    )
    after = {**before, **change, "revision": 5}
    request = {"expected_revision": 4, **change}
    response = {"session": after}
    row = {
        "binding_id": kind,
        "input_attributes": attributes,
        "input": {"select_value": "candidate"},
        "selection": {"request": request, "response": response},
        "session_before": before,
        "session_after": after,
        "workspace_before": {
            "geography": {"plans": plans},
            "draft_capabilities": {"candidate_choices": [{"candidate_id": "candidate"}]},
            "alternatives": [{"plan_id": name, "plan_content_hash": "hash-" + name} for name in ("b", "c")],
        },
        "selection_map": deepcopy(parent),
        "compare_maps": [
            {
                "renderedMapPlanId": plan["plan_id"],
                "renderedPlanContentHash": plan["content_hash"],
                "renderedGeometryHash": core._completed_race_geometry_hash(plan),
                "renderedMarkerIds": '["stop"]',
                "mapReady": "true",
                "mapTileCoverage": "1",
            }
            for plan in (plans[0], plans[2])
        ],
    }
    record = {
        "method": "POST",
        "url": "http://local/api/sessions/session/selection",
        "request_body_utf8": json.dumps(request),
        "response_body_utf8": json.dumps(response),
    }
    return row, [record], parent


@pytest.mark.parametrize(
    "kind", ["select_day", "text_select_stop", "text_select_leg", "candidate_select", "compare_select"]
)
@pytest.mark.parametrize(
    "fault",
    [None, "missing_http", "wrong_request", "wrong_response", "wrong_revision", "foreign_session", "draft_mutation"],
)
def test_selection_receipt_requires_exact_canonical_http(kind, fault):
    row, records, parent = selection_fixture(kind)
    if fault == "missing_http":
        records = []
    elif fault == "wrong_request":
        records[0]["request_body_utf8"] = "{}"
    elif fault == "wrong_response":
        records[0]["response_body_utf8"] = "{}"
    elif fault == "wrong_revision":
        row["session_before"]["revision"] = 3
    elif fault == "foreign_session":
        row["session_before"]["session_id"] = "foreign"
    elif fault == "draft_mutation":
        row["session_before"]["draft"] = ["unexpected"]
    if fault:
        with pytest.raises(gates.ReceiptError):
            gates.verify_selection_journey(row, records, parent)
    else:
        gates.verify_selection_journey(row, records, parent)


@pytest.mark.parametrize(
    "fault",
    [
        "foreign_stop",
        "foreign_leg",
        "foreign_candidate",
        "same_compare_option",
        "wrong_map_id",
        "wrong_map_hash",
        "wrong_map_markers",
        "gray_compare_map",
    ],
)
def test_selection_cannot_substitute_unrelated_canonical_objects(fault):
    kind = {
        "foreign_stop": "select_day",
        "foreign_leg": "text_select_leg",
        "foreign_candidate": "candidate_select",
        "same_compare_option": "compare_select",
        "gray_compare_map": "compare_select",
    }.get(fault, "select_day")
    row, records, parent = selection_fixture(kind)
    if fault == "foreign_stop":
        row["input_attributes"]["data-stop"] = "foreign"
    elif fault == "foreign_leg":
        row["input_attributes"]["data-geo-route-leg"] = "foreign"
    elif fault == "foreign_candidate":
        row["input"]["select_value"] = "foreign"
    elif fault == "same_compare_option":
        row["session_before"]["selected_alternative_id"] = "c"
    elif fault == "gray_compare_map":
        row["compare_maps"][0]["mapTileCoverage"] = "0.3"
    else:
        key = {
            "wrong_map_id": "rendered_map_plan_id",
            "wrong_map_hash": "rendered_geometry_hash",
            "wrong_map_markers": "rendered_marker_ids",
        }[fault]
        row["selection_map"][key] = [] if fault == "wrong_map_markers" else "foreign"
    with pytest.raises(gates.ReceiptError):
        gates.verify_selection_journey(row, records, parent)


def test_real_input_plus_specific_semantic_result_is_required():
    _, binding, parent, event, observation, journey = general_fixture()
    gates.verify_general_journey(journey, binding, [observation], [event], parent)


def test_native_dialog_close_selector_binds_real_ancestor_not_pseudo_id():
    _, binding, parent, event, observation, journey = general_fixture()
    selector = '#info-dialog button[value="close"]'
    binding.update(binding_id="about_close", selectors=[selector])
    event["matches"] = [{"binding_id": "about_close", "selector": selector}]
    event["ancestors"] = [{"id": "", "attributes": {"value": "close"}}, {"id": "info-dialog", "attributes": {}}]
    observation.update(binding_id="about_close", selector=selector)
    journey.update(
        binding_id="about_close",
        selector=selector,
        outcome={"selector": "#info-dialog", "visible": False},
        dom_result={"visible": False},
    )
    gates.verify_general_journey(journey, binding, [observation], [event], parent)


@pytest.mark.parametrize("variant,open_state", [("open", True), ("closed", False)])
@pytest.mark.parametrize("fault", [None, "wrong_open", "hidden_summary", "foreign_plan"])
def test_text_route_details_bind_native_open_state_while_summary_remains_visible(variant, open_state, fault):
    _, binding, parent, event, observation, journey = general_fixture()
    selector = ".textual-map-alternative > summary"
    binding.update(binding_id="text_route_details", selectors=[selector], event="click")
    event.update(type="click", matches=[{"binding_id": "text_route_details", "selector": selector}])
    observation.update(binding_id="text_route_details", selector=selector, phase="text_route_before")
    journey.update(
        binding_id="text_route_details",
        selector=selector,
        phase="text_route",
        variant=variant,
        outcome={"selector": ".text-route-summary", "open": open_state},
        dom_result={
            "visible": True,
            "open": open_state,
            "attributes": {"data-plan-id": "parent", "data-plan-content-hash": "p-hash"},
        },
    )
    if fault == "wrong_open":
        journey["dom_result"]["open"] = not open_state
    elif fault == "hidden_summary":
        journey["dom_result"]["visible"] = False
    elif fault == "foreign_plan":
        journey["dom_result"]["attributes"]["data-plan-id"] = "foreign"
    if fault in {"wrong_open", "hidden_summary", "foreign_plan"}:
        with pytest.raises(gates.ReceiptError):
            gates.verify_general_journey(journey, binding, [observation], [event], parent)
    else:
        gates.verify_general_journey(journey, binding, [observation], [event], parent)


@pytest.mark.parametrize("kind", ["evidence_back_exact", "evidence_back_unavailable"])
@pytest.mark.parametrize("fault", [None, "heading", "wrong_branch", "wrong_plan", "wrong_hash", "wrong_certificate"])
def test_evidence_back_receipt_requires_actual_branch_and_exact_artifact(kind, fault):
    _, binding, parent, event, observation, journey = general_fixture()
    binding.update(binding_id=kind, selectors=["#evidence-back"])
    event["matches"] = [{"binding_id": kind, "selector": "#evidence-back"}]
    event["ancestors"] = [{"id": "evidence-back", "attributes": {}}]
    observation.update(binding_id=kind, selector="#evidence-back")
    exact = {"evidencePlanId": "child", "planContentHash": "child-hash", "evaluationId": "certificate"}
    evidence = {
        "heading": "Evidence and lineage" if kind == "evidence_back_exact" else "Evidence unavailable",
        "evidence": [exact] if kind == "evidence_back_exact" else [],
        "code": "evidence_option_not_selected",
    }
    journey.update(
        binding_id=kind,
        selector="#evidence-back",
        outcome=gates.GENERAL_OUTCOMES[kind],
        path=gates.GENERAL_OUTCOMES[kind]["path"],
        evidence_before=evidence,
        workspace_before={
            "alternative_evidence": {
                "child": {"plan_id": "child", "plan_content_hash": "child-hash", "certificate_id": "certificate"}
            }
        },
    )
    if fault == "heading":
        evidence["heading"] = "Other page"
    elif fault == "wrong_branch":
        evidence["evidence"] = [] if kind == "evidence_back_exact" else [exact]
    elif fault and kind == "evidence_back_exact":
        key = {"wrong_plan": "evidencePlanId", "wrong_hash": "planContentHash", "wrong_certificate": "evaluationId"}[
            fault
        ]
        exact[key] = "wrong"
    elif fault:
        evidence["code"] = None
    if fault:
        with pytest.raises(gates.ReceiptError):
            gates.verify_general_journey(journey, binding, [observation], [event], parent)
    else:
        gates.verify_general_journey(journey, binding, [observation], [event], parent)


@pytest.mark.parametrize(
    "fault",
    [
        "untrusted",
        "wrong_event",
        "wrong_binding",
        "wrong_selector",
        "wrong_target",
        "raw_log_missing",
        "outcome_lie",
        "hidden_result",
        "disabled_input",
        "invisible_input",
        "changed_plan",
        "changed_hash",
        "draft_mutation",
        "unknown_action",
    ],
)
def test_plausible_general_control_receipt_cannot_claim_false_execution(fault):
    _, binding, parent, event, observation, journey = general_fixture()
    events = [event]
    if fault == "untrusted":
        event["trusted"] = False
    elif fault == "wrong_event":
        event["type"] = "change"
    elif fault == "wrong_binding":
        event["matches"][0]["binding_id"] = "layers"
    elif fault == "wrong_selector":
        journey["selector"] = "#wrong"
    elif fault == "wrong_target":
        event["ancestors"][0]["id"] = "wrong"
    elif fault == "raw_log_missing":
        events = []
    elif fault == "outcome_lie":
        journey["outcome"]["visible"] = False
    elif fault == "hidden_result":
        journey["dom_result"]["visible"] = False
    elif fault == "disabled_input":
        observation["controls"][0]["disabled"] = True
    elif fault == "invisible_input":
        observation["controls"][0]["visible"] = False
    elif fault == "changed_plan":
        journey["accepted_plan_id"] = "other"
    elif fault == "changed_hash":
        journey["accepted_plan_content_hash"] = "other"
    elif fault == "draft_mutation":
        journey["draft"] = ["unexpected"]
    elif fault == "unknown_action":
        journey["binding_id"] = "unknown"
    with pytest.raises(gates.ReceiptError):
        gates.verify_general_journey(journey, binding, [observation], events, parent)


@pytest.mark.parametrize("fault", [None, "inventory_only", "disabled_without_capability", "one_alias_only"])
def test_control_gate_requires_bound_executed_journeys_not_presence(tmp_path, fault):
    source, binding, parent, event, observation, journey = general_fixture()
    if fault == "one_alias_only":
        binding["required_execution_selectors"] = ["#help-button", "#other-help"]
    completed = [journey] if fault not in {"inventory_only", "disabled_without_capability"} else []
    if fault == "disabled_without_capability":
        observation["controls"][0]["disabled"] = True
    prefix = "capability_controls/original/"
    suites = [
        bundle(
            tmp_path,
            "capability-controls",
            {
                prefix + "general_control_inventory.json": {
                    "schema_version": "general-control-inventory-v1",
                    "context": "original",
                    "presence_is_not_execution": True,
                    "absent_is_not_unsupported": True,
                    "observations": [observation],
                },
                prefix + "general_control_journeys.json": {
                    "schema_version": "general-control-journeys-v1",
                    "context": "original",
                    "inventory_is_not_execution": True,
                    "journeys": completed,
                },
                prefix + "general_control_events.json": {
                    "schema_version": "general-control-events-v1",
                    "context": "original",
                    "trusted_event_is_not_semantic_completion": True,
                    "events": [event],
                },
                prefix + "capability_snapshot.json": {"capabilities": {"draft_capabilities": {"operations": {}}}},
                prefix + "browser_assertions.json": {"parent": parent},
            },
        )
    ]
    registry = {
        "controls": [{key: "legacy source metadata" for key in gates.CONTROL_FIELDS}],
        "required_contexts": ["original"],
        "source_bindings": [binding],
    }
    result = gates.control_gate(gates.Receipts(tmp_path, suites), registry, [source])
    assert result["passed"] is (fault is None)
    if fault:
        assert result["missing_control_receipts"] and result["disabled_controls"] == []


def current_retry_projection_fixture(directory, *, attempts=1):
    """Synthetic current-v3 projection fixture; no browser/process claim."""
    from test_e2e1_map_recovery_runner import _retry_fixture

    namespace, inputs, _unused_response = _retry_fixture(directory, attempts)
    plan, content = namespace["child_id"], namespace["child_hash"]
    records, index = namespace["records"], namespace["index"]
    return {
        "trace.json": {
            "schema_version": "map-config-recovery-browser-v3",
            "context": "accepted_child",
            "assertions_passed": True,
            "active_plan_id": plan,
            "active_plan_content_hash": content,
            "child_plan_id": plan,
            "child_plan_content_hash": content,
            "rendered_geometry_hash": "geometry",
            "maximum_attempts_per_cycle": 3,
            "normal_unmodified_reloads": 3,
            "injected_config_responses": 4,
            "new_sessions_after_initial": 0,
            "chat_messages_submitted": 0,
            "screenshots_require_stable_map_ready": True,
            "console_errors": [],
            "http_errors": [],
        },
        "persistent_failure_no_ready_claim_diagnostics.json": {
            **namespace["blocked"],
            "retry_visible": True,
            "map_stage": {},
            "geographic_map": {},
        },
        "recovered_after_explicit_retry_diagnostics.json": {
            "map_stage": {
                "renderedMapPlanId": plan,
                "activePlanId": plan,
                "activePlanContentHash": content,
                "renderedGeometryHash": "geometry",
            },
        },
        "accept_response.json": {"session": {"accepted_plan_id": plan}},
        "browser_requests.json": namespace["requests"],
        "browser_http_index.json": index,
        **{item["file"]: record for item, record in zip(index, records, strict=True)},
        "retry_attempts.json": [
            {"attempt": number, "http_file": item["file"]} for number, item in enumerate(index[1::2], 1)
        ],
        "retry_control_input.json": inputs,
        "retry_response.json": records[-1],
        "recovered_after_explicit_retry.readiness.json": {"screenshot_started_at": "2026-09-08T12:00:59Z"},
    }


def existing_proof_bundles(directory, fault=None):
    parent = {"active_plan_id": "parent"}
    child = {
        "active_plan_id": "child",
        "rendered_map_plan_id": "child",
        "rendered_marker_ids": ["pfeiffer_big_sur_state_park"],
    }
    url = "http://127.0.0.1:8127/api/sessions/s/map/poi-candidates?day=5"
    candidates = ["pfeiffer_big_sur_state_park", "point_lobos_state_natural_reserve"]
    poi = {
        "trace.json": {
            "assertions_passed": True,
            "parent_plan_id": "parent",
            "child_plan_id": "child",
            "child_plan_content_hash": "ch",
            "geometry_hash": "geometry",
        },
        "browser_assertions.json": {
            "assertions_passed": True,
            "candidate_request_url": url,
            "candidate_status": 200,
            "candidate_ids": candidates,
            "llm_call_made": False,
            "parent_map": parent,
            "staged_map": parent,
            "rendered_map": child,
        },
        "browser_preview_response.json": {
            "proposal": {"state": "eligible", "child_plan_id": "child", "child_plan_content_hash": "ch"}
        },
        "browser_poi_candidate_request.json": {"method": "GET", "url": url, "llm_call_made": False},
        "browser_poi_candidate_response.json": {"candidates": [{"candidate_id": name} for name in candidates]},
    }
    legacy_recovery = {
        "trace.json": {
            "schema_version": "map-config-recovery-browser-v2",
            "context": "accepted_child",
            "assertions_passed": True,
            "active_plan_id": "child",
            "active_plan_content_hash": "ch",
            "child_plan_id": "child",
            "child_plan_content_hash": "ch",
            "rendered_geometry_hash": "geometry",
        },
        "persistent_failure_no_ready_claim_diagnostics.json": {
            "retry_visible": True,
            "map_stage": {},
            "geographic_map": {},
        },
        "recovered_after_explicit_retry_diagnostics.json": {
            "map_stage": {
                "renderedMapPlanId": "child",
                "activePlanId": "child",
                "activePlanContentHash": "ch",
                "renderedGeometryHash": "geometry",
            }
        },
        "accept_response.json": {"session": {"accepted_plan_id": "child"}},
        "browser_requests.json": [{"method": "GET", "phase": "explicit_retry_after_fault_removed"}],
    }
    recovery = current_retry_projection_fixture(directory)
    if fault == "retry_legacy_v2":
        recovery = legacy_recovery
    build = {
        "browser_assertions.json": {
            "schema_version": "build-coherence-browser-v1",
            "assertions_passed": True,
            "explicit_reload_session_preserved": True,
            "blocked_mutation_state_unchanged": True,
            "first_build_id": "a",
            "second_build_id": "b",
            "accepted_plan_id": "child",
            "session": {"session_id": "s"},
        },
        "map_checkpoints.json": {"accepted_child": child, "accepted_child_after_update": child},
        "http_index.json": [
            {
                "phase": "generation_b_reloaded",
                "method": "GET",
                "url": "http://127.0.0.1:8127/api/sessions/s",
                "file": "restored.json",
            }
        ],
        "stale_write_state_hashes.json": {"before": {"a": "hash"}, "after": {"a": "hash"}},
        "reload_control_input.json": {
            "trusted": True,
            "selector": "#reload-current-build",
            "client_build": "a",
            "path": "/app/itinerary",
            "title": "Reload",
            "clicked_at": "2026-09-08T10:00:01Z",
        },
        "product_client_build_mismatch_visible_recovery.json": {
            "text": "Reload",
            "captured_at": "2026-09-08T10:00:00Z",
        },
        "generation_b/active_plan_after_update.readiness.json": {"screenshot_started_at": "2026-09-08T10:00:02Z"},
        "restored.json": {
            "response_status_code": 200,
            "response_body_utf8": json.dumps({"session": {"accepted_plan_id": "child"}}),
        },
    }
    if fault == "discovery_staged_parent_changed":
        poi["browser_assertions.json"]["staged_map"] = {"active_plan_id": "other"}
    elif fault == "discovery_candidate_unbound":
        poi["browser_poi_candidate_response.json"]["candidates"] = []
    elif fault == "retry_mutated":
        recovery["browser_requests.json"][0]["method"] = "POST"
    elif fault == "retry_old_map":
        recovery["recovered_after_explicit_retry_diagnostics.json"]["map_stage"]["renderedMapPlanId"] = "parent"
    elif fault == "retry_untrusted":
        recovery["retry_control_input.json"][0]["trusted"] = False
    elif fault == "retry_ordinal":
        recovery["retry_attempts.json"][0]["attempt"] = True
    elif fault == "retry_early_ready_frame":
        recovery["recovered_after_explicit_retry.readiness.json"]["screenshot_started_at"] = "2026-09-08T12:00:01Z"
    elif fault == "retry_body_hash":
        recovery["http_002.json"]["response_body_utf8"] = "{}"
    elif fault == "retry_no_final_ready":
        record = recovery["http_002.json"]
        record["response_body_utf8"] = '{"schema_version":"product-map-configuration-v2","status":"degraded"}'
        record["response_body_sha256"] = record["response_original_body_sha256"] = hashlib.sha256(
            record["response_body_utf8"].encode()
        ).hexdigest()
    elif fault == "reload_same_build":
        build["browser_assertions.json"]["second_build_id"] = "a"
    elif fault == "reload_unbound_http":
        build["restored.json"]["response_body_utf8"] = json.dumps({"session": {"accepted_plan_id": "parent"}})
    build["map_checkpoints.json"]["initial_parent"] = child
    build["map_checkpoints.json"]["active_plan_after_update"] = child
    build_contexts = {
        context + "/" + name: ({**value, "context": context} if name == "browser_assertions.json" else value)
        for context in ("original", "accepted_child")
        for name, value in build.items()
    }
    return [
        bundle(directory, mode, {prefix + name: value for name, value in values.items()})
        for mode, prefix, values in (
            ("vertical-slice", "poi_discovery/", poi),
            ("map-recovery", "map_initialization_recovery/accepted_child/", recovery),
            ("build-coherence", "build_coherence/", build_contexts),
        )
    ]


def test_existing_verified_journeys_project_only_exact_original_or_accepted_controls(tmp_path):
    proofs, missing = gates.existing_control_proofs(gates.Receipts(tmp_path, existing_proof_bundles(tmp_path)))
    assert len(proofs) == 7
    assert missing and all(
        row["bindings"] != ["reload_build"]
        and not (row["bindings"] == ["retry_map_runtime"] and row["context"] == "accepted_child")
        for row in missing
    )
    assert any(row["bindings"] == ["retry_map_runtime"] and row["context"] == "original" for row in missing)
    assert ("retry_map_runtime", "accepted_child") in proofs and ("retry_map_runtime", "original") not in proofs
    assert ("reload_build", "accepted_child") in proofs and ("reload_build", "original") in proofs
    assert ("use_replacement", "original") in proofs and ("use_replacement", "accepted_child") not in proofs
    assert all(row["evidence"] for row in proofs.values())


@pytest.mark.parametrize(
    "fault,mode",
    [
        ("discovery_staged_parent_changed", "vertical-slice"),
        ("discovery_candidate_unbound", "vertical-slice"),
        ("retry_mutated", "map-recovery"),
        ("retry_old_map", "map-recovery"),
        ("retry_legacy_v2", "map-recovery"),
        ("retry_untrusted", "map-recovery"),
        ("retry_ordinal", "map-recovery"),
        ("retry_early_ready_frame", "map-recovery"),
        ("retry_body_hash", "map-recovery"),
        ("retry_no_final_ready", "map-recovery"),
        ("reload_same_build", "build-coherence"),
        ("reload_unbound_http", "build-coherence"),
    ],
)
def test_existing_suite_registration_does_not_hide_broken_action_result(tmp_path, fault, mode):
    proofs, missing = gates.existing_control_proofs(gates.Receipts(tmp_path, existing_proof_bundles(tmp_path, fault)))
    assert mode in {row["mode"] for row in missing}
    assert not any(row["mode"] == mode for row in proofs.values())


def domain_http(path, response, *, request=None, method="GET", phase="action"):
    row = {
        "schema_version": "e2e1-product-http-io-v1",
        "phase": phase,
        "method": method,
        "url": "http://127.0.0.1:8127" + path,
        "response_status_code": 200,
        "request_body_utf8": json.dumps(request) if request is not None else "",
        "response_body_utf8": json.dumps(response),
        "body_capture": "exact_utf8",
        "credential_redactions": {"request": [], "response": []},
        **dict.fromkeys(
            (
                "request_headers_persisted",
                "response_headers_persisted",
                "authorization_persisted",
                "session_token_persisted",
            ),
            False,
        ),
    }
    for side in ("request", "response"):
        digest = hashlib.sha256(row[side + "_body_utf8"].encode()).hexdigest()
        row[side + "_body_sha256"] = row[side + "_original_body_sha256"] = digest
    return row


def domain_receipts(directory, artifacts, *, source_inputs=()):
    artifacts = dict(artifacts)
    artifacts["http_index.json"] = [
        {
            "file": name,
            "phase": value["phase"],
            "method": value["method"],
            "url": value["url"],
            "status": value["response_status_code"],
        }
        for name, value in artifacts.items()
        if isinstance(value, dict)
        and value.get("schema_version") == "e2e1-product-http-io-v1"
        and not gates.urlsplit(value["url"]).path.startswith("/static/js/")
    ]
    sources = [
        {"file": name, "path": gates.urlsplit(value["url"]).path, "page_role": value["page_role"]}
        for name, value in artifacts.items()
        if isinstance(value, dict) and value.get("schema_version") == "e2e1-served-source-http-v1"
    ]
    artifacts["source_http_index.json"] = {"records": sources, "latest": {row["path"]: row["file"] for row in sources}}
    prefix = "capability_controls/original/"
    suite = bundle(
        directory,
        "capability-controls",
        {key if key == "provider_isolation.json" else prefix + key: value for key, value in artifacts.items()},
        source_inputs=source_inputs,
    )
    return gates.Receipts(directory, [suite]), prefix


def domain_state():
    parent = {
        "active_plan_id": "parent",
        "active_plan_content_hash": "parent-hash",
        "rendered_map_plan_id": "parent",
        "rendered_geometry_hash": "geometry",
        "rendered_marker_ids": ["stop"],
    }
    session = {
        "session_id": "session",
        "trip_id": "trip",
        "run_id": "run",
        "accepted_plan_id": "parent",
        "revision": 4,
        "draft": [],
        "selected_day": 1,
        "selected_segment_id": "leg",
        "selected_stop_id": "stop",
        "selected_alternative_id": "child",
    }
    return parent, session


def domain_dom_surface(session, **extra):
    count = len(session["draft"])
    return {
        "session": json.loads(json.dumps(session)),
        "context_chip_values": [f"Revision {session['revision']}"],
        "selected_day": str(session["selected_day"]),
        "draft_count_text": f"{count} draft {'change' if count == 1 else 'changes'}",
        **extra,
    }


def map_source_data_fixture(data, artifacts):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    name = "mapdata_" + digest[:24] + ".json"
    if name in artifacts:
        assert artifacts[name] == raw
    else:
        artifacts[name] = raw
    return {"file": name, "sha256": digest, "bytes": len(raw)}


def domain_delivery_fault(record, names, *, boundary="before_body"):
    call = {
        "method": record["method"],
        "path": gates.urlsplit(record["url"]).path,
        "url": record["url"],
        "boundary": boundary,
        "armed_at": "1970-01-01T00:01:40Z",
        "requested_at": "1970-01-01T00:01:41Z",
        "request_body_utf8": record["request_body_utf8"],
        "dispatch_at": "1970-01-01T00:01:41Z",
        "response_status": 200,
        "response_body_utf8": record["response_body_utf8"],
        "body_completed_at": "1970-01-01T00:01:41.1Z",
        "application_json_read_at": "1970-01-01T00:01:41.2Z",
        "failed_at": "1970-01-01T00:01:41.3Z",
        "response_substituted": False,
    }
    if boundary == "before_send":
        call.update(
            dict.fromkeys(
                (
                    "dispatch_at",
                    "response_status",
                    "response_body_utf8",
                    "body_completed_at",
                    "application_json_read_at",
                )
            )
        )
    return {
        "schema_version": "native-delivery-fault-v1",
        "context": "original",
        "call": call,
        "recorded_at": "1970-01-01T00:01:42Z",
        "http_files": names,
    }


def interest_domain_fixture(directory, kind="interest_regions_open"):
    from copy import deepcopy

    parent, session = domain_state()
    point = {
        "place_id": "place",
        "name": "Real catalog place",
        "interest_probability_mean": 0.7,
        "display_coordinate": {"longitude": -120, "latitude": 36},
    }
    collection = {"type": "FeatureCollection", "features": []}
    payload = {
        "schema_version": "product-interest-regions-v1",
        "session_id": "session",
        "session_revision": 4,
        "accepted_plan_id": "parent",
        "accepted_plan_content_hash": "parent-hash",
        "exploration_plan_id": "parent",
        "exploration_plan_content_hash": "parent-hash",
        "plan_scope": "accepted",
        "context": {"day": 1, "route_leg_id": "leg", "replacement_target_id": None},
        "nature_preference": 1,
        "search_context": {"stop_id": "stop", "radius_km": 5, "area_mode": "visitor_area"},
        "candidate_universe": {"truncated": False, "count": 1},
        "model": {"calibration_status": "not_calibrated"},
        "poi_predictions": [point],
        "required_points": [],
        "surface": {"status": "unavailable", "density_geojson": collection, "regions_geojson": collection},
        "place_data": {"status": "bundled_fallback", "error_code": "nearby_refresh_cooldown", "cache_persisted": False},
    }
    after = {
        "map": parent,
        "enabled": True,
        "panel_visible": True,
        "status_text": "not calibrated. Continuous region unavailable. Saved place catalog. Online refresh is temporarily paused",
        "preference": 1,
        "mass_level": 0.8,
        "radius_km": 5,
        "search_area": "visitor_area",
        "place_scope": "all",
        "selected_place_id": None,
        "active_element_id": None,
        "region_filter": None,
        "exploratory_pin": None,
        "visible_place_ids": ["place"],
        "place_detail": None,
        "sources": {
            "interest-pois": {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [-120, 36]},
                        "properties": {"place_id": "place", "name": "Real catalog place", "probability": 0.7},
                    },
                ],
            },
            "interest-required": collection,
        },
    }
    before = deepcopy(after)
    fetching = kind in {
        "interest_regions_open",
        "interest_regions_explore",
        "interest_regions_refresh",
        "interest_places_refresh",
        "interest_regions_retry",
        "interest_preference_change",
        "interest_search_area",
        "interest_search_radius",
    }
    attrs, selected = {}, None
    if kind in {"interest_regions_open", "interest_regions_explore"}:
        before.update(enabled=False, panel_visible=False, sources={})
    if kind in {
        "interest_preference_change",
        "interest_mass_change",
        "interest_search_area",
        "interest_search_radius",
        "interest_place_scope",
    }:
        key, previous = {
            "interest_preference_change": ("preference", 0),
            "interest_mass_change": ("mass_level", 0.5),
            "interest_search_area": ("search_area", "itinerary_pin"),
            "interest_search_radius": ("radius_km", 2),
            "interest_place_scope": ("place_scope", "region"),
        }[kind]
        before[key], selected = previous, str(after[key])
    if kind in {"interest_place_select", "interest_place_selector"}:
        after.update(selected_place_id="place", place_detail={"name": point["name"]})
        attrs, selected = {"data-interest-place": "place"}, "place"
    if kind == "interest_region_whole":
        before["selected_place_id"] = "place"
    if kind == "interest_places_browse":
        after["active_element_id"] = "interest-place-search"
    if kind == "interest_place_explore":
        before["selected_place_id"] = after["selected_place_id"] = "place"
        attrs = {"id": "explore-interest-place", "type": "button"}
        density = deepcopy(after["sources"]["interest-pois"])
        regions = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"mass_level": 0.8},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-121, 35], [-119, 35], [-119, 37], [-121, 37], [-121, 35]]],
                    },
                }
            ],
        }
        payload["surface"].update(status="ready", density_geojson=density, regions_geojson=regions)
        for surface in (before, after):
            surface["sources"].update({"interest-density": density, "interest-regions": regions})
            surface["status_text"] = (
                "Prior estimate · not calibrated · 1 places · 0 route-checked candidates. "
                "Boundary contains 80% of the model distribution."
            )
        after["exploratory_pin"] = {
            **point["display_coordinate"],
            "intent": "explore_only",
            "validation_status": "raw_coordinate_only",
        }
    if kind == "interest_regions_close":
        after.update(enabled=False, panel_visible=False, sources={})
    if kind == "interest_regions_retry":
        before["status_text"] = "Recorded test-only failure before application JSON consumption"
        attrs = {"id": "retry-interest-regions", "type": "button"}
    query = (
        "?expected_revision=4&day=1&route_leg_id=leg&nature_preference=1&plan_id=parent"
        "&max_detour_minutes=60&radius_km=5&search_area=visitor_area&focus_stop_id=stop"
    )
    if kind == "interest_places_refresh":
        query += "&refresh_places=true"
    record = domain_http(
        "/api/sessions/session/map/interest-regions" + query, payload, phase="action" if fetching else "earlier"
    )
    state = str(gates.ROOT / "tmp" / "qa-unit" / "e2e1-run-synthetic" / "state")
    installed = json.dumps({"next_attempt_at": 1000, "error_code": "nearby_refresh_cooldown"})
    artifacts = {
        "interest.json": record,
        "provider_isolation.json": {
            "schema_version": "e2e1-provider-isolation-v1",
            "scope": "application_server",
            "process_id": 1,
            "finalized": True,
            "server_started": True,
            "server_stopped": True,
            "actual_adapter": "DeterministicCopilotAdapter",
            "api_key_disabled": True,
            "failure_code": None,
            "blocked_attempts": [],
            "sent_provider_calls": 0,
            "installed_at": "1970-01-01T00:01:39Z",
            "finalized_at": "1970-01-01T00:01:44Z",
        },
    }
    if kind == "interest_regions_retry":
        artifacts["failed.json"] = deepcopy(record)
        artifacts["failed.json"]["phase"] = "failed-read"

    def native_surface(value):
        result = {
            "map_ack": value["map"],
            "layer_pressed": str(value["enabled"]).lower(),
            "panel_visible": value["panel_visible"],
            "status": value["status_text"],
            "disclosure": ["Saved place catalog. Online refresh is temporarily paused"],
            "preference": str(value["preference"]),
            "mass": str(value["mass_level"]),
            "radius": str(value["radius_km"]),
            "area": value["search_area"],
            "scope": value["place_scope"],
            "selected_place": value["selected_place_id"] or "",
            "focused_element_id": value["active_element_id"],
            "selected_place_detail": (value["place_detail"] or {}).get("name"),
            "layers": [],
            "visible_place_ids": value["visible_place_ids"],
            "sources": {key: {"type": "geojson", "data": data} for key, data in value["sources"].items()},
        }
        result["sources"].setdefault(
            "v2-exploratory-pin", {"type": "geojson", "data": {"type": "FeatureCollection", "features": []}}
        )
        if not value["panel_visible"]:
            result["selected_place"] = None
        if value["exploratory_pin"]:
            pin = value["exploratory_pin"]
            result["sources"]["v2-exploratory-pin"] = {
                "type": "geojson",
                "data": {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "geometry": {"type": "Point", "coordinates": [pin["longitude"], pin["latitude"]]},
                            "properties": {
                                "interaction_state": "exploratory",
                                "validation_status": "raw_coordinate_only",
                            },
                        }
                    ],
                },
            }
        if kind == "interest_place_explore":
            result["layers"] = [
                {
                    "id": "interest-region-boundary",
                    "type": "line",
                    "source": "interest-regions",
                    "filter": ["==", ["get", "mass_level"], value["mass_level"]],
                }
            ]
        actual_sources = result["sources"]
        result["sources"] = {}
        result["map_source_capture_schema"] = "map-style-data-files-v1"
        result["source_data_files"] = {}
        for identifier, source in actual_sources.items():
            result["sources"][identifier] = {key: value for key, value in source.items() if key != "data"}
            result["source_data_files"][identifier] = map_source_data_fixture(source["data"], artifacts)
        return {**result, **domain_dom_surface(session)}

    fixture = {
        "schema_version": "task-private-nearby-cooldown-v1",
        "context": "original",
        "state_root": state,
        "server_state_root": state,
        "server_pid": 1,
        "path": str(Path(state) / "nearby_places/provider.json"),
        "disposable_server_flag": "1",
        "base_url": "http://127.0.0.1:8127",
        "original_utf8": None,
        "original_sha256": None,
        "restored_sha256": None,
        "fault_utf8": installed,
        "fault_sha256": hashlib.sha256(installed.encode()).hexdigest(),
        "before_restore_utf8": installed,
        "before_restore_sha256": hashlib.sha256(installed.encode()).hexdigest(),
        "restore_matches_original": True,
        "installed_at": "1970-01-01T00:01:40Z",
        "restored_at": "1970-01-01T00:01:43Z",
    }
    artifacts["provider.json"] = fixture
    if kind == "interest_regions_retry":
        artifacts["fault.json"] = domain_delivery_fault(artifacts["failed.json"], ["failed.json"])
    row = {
        "binding_id": kind,
        "context": "original",
        "input_attributes": attrs,
        "input": {"select_value": selected},
        "session_before": deepcopy(session),
        "session_after": deepcopy(session),
        "draft": [],
        "trusted_events": [{"at": 101000}],
        "semantic": {
            "schema_version": "control-interest-v1",
            "before": native_surface(before),
            "after": native_surface(after),
            "response_file": "interest.json" if fetching else None,
            "basis_response_file": "interest.json",
            "provider_fixture_file": "provider.json",
            "fault_file": "fault.json",
        },
    }
    if kind == "interest_place_explore":
        row["selector"] = "#explore-interest-place"
        row["dom_result"] = {"visible": True, "attributes": {"id": "check-road-access"}}
        row["semantic"]["after"].update(area=None, radius=None)
    if kind == "interest_regions_retry":
        row["selector"] = "#retry-interest-regions"
        row["http_files"] = ["interest.json"]
        row["trusted_events"] = [
            {"at": 103000, "trusted": True, "type": "click", "ancestors": [{"id": "retry-interest-regions"}]}
        ]
        row["semantic"]["before"].update(area=None, radius=None)
    return row, {"interest.json": record} if fetching else {}, parent, artifacts


@pytest.mark.parametrize(
    "kind",
    [
        "interest_regions_open",
        "interest_regions_explore",
        "interest_regions_refresh",
        "interest_places_browse",
        "interest_region_whole",
        "interest_place_scope",
        "interest_place_select",
        "interest_regions_close",
        "interest_preference_change",
        "interest_mass_change",
        "interest_place_selector",
        "interest_place_explore",
        "interest_places_refresh",
        "interest_regions_retry",
        "interest_search_area",
        "interest_search_radius",
    ],
)
def test_interest_domain_binds_actual_response_and_specific_action(tmp_path, kind):
    from copy import deepcopy

    row, records, parent, artifacts = interest_domain_fixture(tmp_path, kind)
    original_semantic = deepcopy(row["semantic"])
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    gates.interest_control(row, records, receipts, prefix, parent)
    assert row["semantic"] == original_semantic

    for label, state in (
        ("flat", gates.ROOT / "tmp" / "e2e1-run-synthetic" / "state"),
        ("namespaced", gates.ROOT / "tmp" / "rg14" / "e2e1-run-synthetic" / "state"),
    ):
        supplied = deepcopy(artifacts)
        fixture = supplied["provider.json"]
        fixture["state_root"] = fixture["server_state_root"] = str(state)
        fixture["path"] = str(state / "nearby_places" / "provider.json")
        scoped, scope_prefix = domain_receipts(tmp_path / label, supplied)
        gates.interest_control(row, records, scoped, scope_prefix, parent)

    for fault in ("foreign_root", "traversal", "shared_state", "foreign_pid", "outside_lifecycle"):
        supplied = deepcopy(artifacts)
        fixture = supplied["provider.json"]
        if fault == "foreign_pid":
            fixture["server_pid"] = 2
        elif fault == "outside_lifecycle":
            supplied["provider_isolation.json"]["finalized_at"] = "1970-01-01T00:01:42Z"
        else:
            state = {
                "foreign_root": gates.ROOT.parent / "tmp" / "e2e1-run-synthetic" / "state",
                "traversal": gates.ROOT / "tmp" / ".." / "owner" / "e2e1-run-synthetic" / "state",
                "shared_state": gates.ROOT / "tmp" / "owner-state" / "state",
            }[fault]
            fixture["state_root"] = fixture["server_state_root"] = str(state)
            fixture["path"] = str(state / "nearby_places" / "provider.json")
        scoped, scope_prefix = domain_receipts(tmp_path / fault, supplied)
        with pytest.raises(gates.ReceiptError, match="^interest_private_fallback_fixture_unbound$"):
            gates.interest_control(row, records, scoped, scope_prefix, parent)

    if kind == "interest_search_area":
        empty_row, empty_records, _, empty_artifacts = interest_domain_fixture(tmp_path, kind)
        payload = json.loads(empty_artifacts["interest.json"]["response_body_utf8"])
        payload["poi_predictions"] = []
        payload["candidate_universe"]["count"] = 0
        payload["surface"]["unavailable_reason"] = "no_optional_candidates"
        empty_artifacts["interest.json"] = domain_http(
            empty_artifacts["interest.json"]["url"].removeprefix("http://127.0.0.1:8127"), payload
        )
        empty_records["interest.json"] = empty_artifacts["interest.json"]
        after = empty_row["semantic"]["after"]
        after["status"] = (
            "Prior estimate · not calibrated · 0 places · 0 route-checked candidates. "
            "No nearby places are recorded for this route yet. Choose another day or route to explore."
        )
        after["visible_place_ids"] = []
        after["source_data_files"]["interest-pois"] = map_source_data_fixture(
            {"type": "FeatureCollection", "features": []}, empty_artifacts
        )
        scoped, scope_prefix = domain_receipts(tmp_path / "empty", empty_artifacts)
        gates.interest_control(empty_row, empty_records, scoped, scope_prefix, parent)

        for fault in (
            "missing_message",
            "wrong_count",
            "stale_list",
            "non_list",
            "unknown_status",
            "nonempty_geometry",
        ):
            forged_row, supplied = deepcopy(empty_row), deepcopy(empty_artifacts)
            forged_payload = json.loads(supplied["interest.json"]["response_body_utf8"])
            surface = forged_row["semantic"]["after"]
            if fault == "missing_message":
                surface["status"] = "not calibrated. Data unavailable."
            elif fault == "wrong_count":
                surface["status"] = surface["status"].replace("0 places", "1 places")
            elif fault == "stale_list":
                surface["visible_place_ids"] = ["place"]
            elif fault == "non_list":
                surface["visible_place_ids"] = None
            elif fault == "unknown_status":
                forged_payload["surface"]["status"] = "unknown"
            else:
                forged_payload["surface"]["density_geojson"]["features"] = [{}]
            supplied["interest.json"] = domain_http(
                supplied["interest.json"]["url"].removeprefix("http://127.0.0.1:8127"), forged_payload
            )
            scoped, scope_prefix = domain_receipts(tmp_path / ("empty-" + fault), supplied)
            with pytest.raises(gates.ReceiptError, match="^interest_unavailable_surface_misrepresented$"):
                gates.interest_control(
                    forged_row, {"interest.json": supplied["interest.json"]}, scoped, scope_prefix, parent
                )

    if kind == "interest_place_scope":
        noop = deepcopy(row)
        noop["semantic"]["before"]["scope"] = noop["semantic"]["after"]["scope"]
        with pytest.raises(gates.ReceiptError, match="^interest_selected_value_not_applied$"):
            gates.interest_control(noop, records, receipts, prefix, parent)

    if kind == "interest_place_explore":
        for fault in (
            "wrong_before_radius",
            "wrong_after_parent",
            "wrong_pin",
            "changed_interest_layer",
            "road_control_hidden",
            "visible_wrong_radius",
            "changed_selection",
            "changed_boundary_filter",
        ):
            forged, supplied = deepcopy(row), deepcopy(artifacts)
            after = forged["semantic"]["after"]
            if fault == "wrong_before_radius":
                forged["semantic"]["before"]["radius"] = "2"
            elif fault == "wrong_after_parent":
                after["map_ack"]["active_plan_id"] = "foreign"
            elif fault == "road_control_hidden":
                forged["dom_result"]["visible"] = False
            elif fault == "visible_wrong_radius":
                after["radius"] = "2"
            elif fault == "changed_selection":
                after["selected_place"] = "foreign"
            elif fault == "changed_boundary_filter":
                after["layers"][0]["filter"][-1] = 0.5
            else:
                data = {"type": "FeatureCollection", "features": []}
                name = "interest-pois"
                if fault == "wrong_pin":
                    name = "v2-exploratory-pin"
                    data["features"] = [
                        {
                            "type": "Feature",
                            "geometry": {"type": "Point", "coordinates": [-121, 36]},
                            "properties": {
                                "interaction_state": "exploratory",
                                "validation_status": "raw_coordinate_only",
                            },
                        }
                    ]
                after["source_data_files"][name] = map_source_data_fixture(data, supplied)
            scoped, scope_prefix = domain_receipts(tmp_path / ("explore-" + fault), supplied)
            with pytest.raises(gates.ReceiptError):
                gates.interest_control(forged, {}, scoped, scope_prefix, parent)

    if kind == "interest_regions_retry":
        for fault in (
            "wrong_selector",
            "wrong_attributes",
            "untrusted_click",
            "wrong_target",
            "click_before_fault",
            "overlapping_http",
            "wrong_fault_query",
        ):
            forged, supplied = deepcopy(row), deepcopy(artifacts)
            if fault == "wrong_selector":
                forged["selector"] = "#refresh-interest-regions"
            elif fault == "wrong_attributes":
                forged["input_attributes"]["id"] = "refresh-interest-regions"
            elif fault == "untrusted_click":
                forged["trusted_events"][0]["trusted"] = False
            elif fault == "wrong_target":
                forged["trusted_events"][0]["ancestors"][0]["id"] = "refresh-interest-regions"
            elif fault == "click_before_fault":
                forged["trusted_events"][0]["at"] = 101000
            elif fault == "overlapping_http":
                supplied["fault.json"]["http_files"] = ["interest.json"]
            else:
                supplied["fault.json"]["call"]["url"] += "&radius_km=6"
            scoped, scope_prefix = domain_receipts(tmp_path / ("retry-" + fault), supplied)
            with pytest.raises(gates.ReceiptError, match="^interest_retry_fault_unproved$"):
                gates.interest_control(
                    forged, {"interest.json": supplied["interest.json"]}, scoped, scope_prefix, parent
                )


@pytest.mark.parametrize(
    "fault",
    [
        "foreign_map",
        "draft_changed",
        "wrong_revision",
        "calibration_claim",
        "wrong_source",
        "provider_path",
        "provider_not_restored",
        "provider_expired",
        "online_claim",
        "missing_disclosure",
        "foreign_selection",
        "stale_scope_list",
        "uninstalled_primary_wire",
        "close_interest_retained",
        "close_pin_changed",
    ],
)
def test_interest_domain_rejects_plausible_false_success(tmp_path, fault):
    kind = (
        "interest_place_selector"
        if fault == "foreign_selection"
        else ("interest_place_scope" if fault == "stale_scope_list" else "interest_regions_open")
    )
    if fault.startswith("close_"):
        kind = "interest_regions_close"
    row, records, parent, artifacts = interest_domain_fixture(tmp_path, kind)
    semantic = row["semantic"]
    if fault == "foreign_map":
        semantic["after"]["map_ack"] = {**parent, "rendered_geometry_hash": "foreign"}
    elif fault == "draft_changed":
        row["session_after"]["draft"] = ["unobserved edit"]
    elif fault == "wrong_revision":
        row["session_after"]["revision"] = 5
    elif fault == "calibration_claim":
        semantic["after"]["status"] = "Calibrated success"
    elif fault == "wrong_source":
        reference = semantic["after"]["source_data_files"]["interest-pois"]
        data = json.loads(artifacts[reference["file"]])
        data["features"][0]["properties"]["place_id"] = "foreign"
        semantic["after"]["source_data_files"]["interest-pois"] = map_source_data_fixture(data, artifacts)
    elif fault == "provider_path":
        artifacts["provider.json"]["path"] = "C:/production/provider.json"
    elif fault == "provider_not_restored":
        artifacts["provider.json"]["restore_matches_original"] = False
    elif fault == "provider_expired":
        artifacts["provider.json"]["restored_at"] = "1970-01-01T00:40:00Z"
    elif fault == "online_claim":
        body = json.loads(artifacts["interest.json"]["response_body_utf8"])
        body["place_data"]["status"] = "live"
        artifacts["interest.json"] = domain_http(
            artifacts["interest.json"]["url"].removeprefix("http://127.0.0.1:8127"), body
        )
        records["interest.json"] = artifacts["interest.json"]
    elif fault == "missing_disclosure":
        semantic["after"]["disclosure"] = []
    elif fault == "foreign_selection":
        semantic["after"]["selected_place"] = "foreign"
    elif fault == "uninstalled_primary_wire":
        semantic["after"]["context_chip_values"] = ["Revision 5"]
    elif fault == "close_interest_retained":
        semantic["after"]["sources"]["interest-pois"] = semantic["before"]["sources"]["interest-pois"]
        semantic["after"]["source_data_files"]["interest-pois"] = semantic["before"]["source_data_files"][
            "interest-pois"
        ]
    elif fault == "close_pin_changed":
        data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"interaction_state": "exploratory", "validation_status": "raw_coordinate_only"},
                    "geometry": {"type": "Point", "coordinates": [-121, 37]},
                }
            ],
        }
        semantic["after"]["source_data_files"]["v2-exploratory-pin"] = map_source_data_fixture(data, artifacts)
    else:
        semantic["after"]["visible_place_ids"] = []
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    with pytest.raises(gates.ReceiptError):
        gates.interest_control(row, records, receipts, prefix, parent)


def download_domain_fixture(directory):
    from copy import deepcopy
    from datetime import datetime

    parent, session = domain_state()
    session["run_id"] = "california_coast_coherent_demo_v1"
    run_root = "runs/california-coast-coherent-demo-v1"
    contents = {
        "requests/repair.json": {"request_id": "repair"},
        "plans/parent.json": {"plan_id": "parent", "content_hash": "parent-hash"},
        "plans/child.json": {"plan_id": "child", "content_hash": "child-hash"},
        "diffs/diff.json": {"parent_plan_id": "parent", "child_plan_id": "child"},
        "evaluations/cert.json": {"certificate_id": "certificate"},
        "explanations/explanation.json": {"child_plan_id": "child"},
        "routing/matrix.json": {"matrix_id": "matrix"},
        "planner_runs.jsonl": {"result_plan_id": "child"},
        "metrics/recommended.json": {"route_total_minutes": 90},
    }
    binary = {name: json.dumps(value).encode() for name, value in contents.items()}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in binary.items()}
    selected = {
        "role": "recommended",
        "plan_id": "child",
        "plan_content_hash": "child-hash",
        "certificate_id": "certificate",
        "request_relative_path": "requests/repair.json",
        "plan_relative_path": "plans/child.json",
        "diff_relative_path": "diffs/diff.json",
        "certificate_relative_path": "evaluations/cert.json",
        "explanation_relative_path": "explanations/explanation.json",
        "metrics_relative_path": "metrics/recommended.json",
    }
    package = {
        "schema_version": "product-demo-package-v2",
        "run_id": session["run_id"],
        "parent": {"plan_id": "parent", "plan_relative_path": "plans/parent.json"},
        "alternatives": [selected, {**selected, "role": "low_driving", "plan_id": "low-driving"}],
        "route_evidence": {"relative_path": "routing/matrix.json"},
        "planner_runs_relative_path": "planner_runs.jsonl",
        "artifacts_sha256": hashes,
    }
    package_raw = json.dumps(package).encode()
    registry = {
        "schema_version": "product-run-registry-v1",
        "runs": [
            {
                "run_id": session["run_id"],
                "trip_id": session["trip_id"],
                "relative_path": run_root,
                "manifest_sha256": hashlib.sha256(package_raw).hexdigest(),
                "default": True,
            }
        ],
    }
    source_root = directory / "frozen-source"
    source_inputs = []
    sources = {
        "configs/product_app_registry.json": json.dumps(registry).encode(),
        run_root + "/manifest.json": package_raw,
        **{run_root + "/" + name: value for name, value in binary.items()},
    }
    for relative, value in sources.items():
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        source_inputs.append({"path": relative, "sha256": hashlib.sha256(value).hexdigest(), "size_bytes": len(value)})
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, value in binary.items():
            archive.writestr("planner_runs/planner_runs.jsonl" if name == "planner_runs.jsonl" else name, value)
    data = buffer.getvalue()
    workspace = {
        "alternative_evidence": {
            "child": {
                "plan_id": "child",
                "plan_content_hash": "child-hash",
                "certificate_id": "certificate",
                "source_hashes": hashes,
            }
        }
    }
    metadata = {
        "method": "GET",
        "url": f"http://127.0.0.1:8127/api/runs/{session['run_id']}/evidence-bundle?plan_id=child",
        "response_status_code": 200,
        "content_type": "application/zip",
        "response_body_sha256": hashlib.sha256(data).hexdigest(),
        "response_body_bytes": len(data),
        "schema_version": "e2e1-binary-download-http-v2",
        "body_observation_file": "binary_body_001.json",
        "phase": "action",
        "page_role": "primary",
        "authorization_persisted": False,
        "session_token_persisted": False,
    }
    row = {
        "phase": "action",
        "binding_id": "evidence_download",
        "selector": "#evidence-download",
        "trusted_events": [
            {
                "type": "click",
                "trusted": True,
                "at": datetime.fromisoformat("2026-11-04T12:00:00+00:00").timestamp() * 1000,
                "matches": [{"binding_id": "evidence_download", "selector": "#evidence-download"}],
            }
        ],
        "session_before": deepcopy(session),
        "session_after": deepcopy(session),
        "draft": [],
        "workspace_before": workspace,
        "semantic": {
            "schema_version": "control-evidence-download-v1",
            "workspace_after": deepcopy(workspace),
            "response_metadata_file": "binary.json",
            "download_file": "browser.zip",
            "download_sha256": metadata["response_body_sha256"],
            "download_bytes": len(data),
            "download_name": session["run_id"] + "-child-evidence.zip",
            "download_completed_at": "2026-11-04T12:00:00.040+00:00",
            "capture_finalized_at": "2026-11-04T12:00:00.060+00:00",
            "workspace_before_http_file": "workspace.json",
            "http_before_action_count": 1,
        },
    }
    basis = domain_http(
        "/api/sessions/session",
        {"session": {**session, "revision": 3}, "workspace": workspace, "registry": {"run_id": session["run_id"]}},
        phase="initial",
    )
    basis["page_role"] = "primary"
    body = {
        "schema_version": "browser-response-clone-v1",
        **{
            key: metadata[key]
            for key in (
                "phase",
                "page_role",
                "method",
                "url",
                "response_status_code",
                "content_type",
                "response_body_bytes",
                "response_body_sha256",
            )
        },
        "response_url": metadata["url"],
        "response_substituted": False,
        "requested_at": "2026-11-04T12:00:00.010+00:00",
        "headers_at": "2026-11-04T12:00:00.020+00:00",
        "completed_at": "2026-11-04T12:00:00.030+00:00",
    }
    artifacts = {
        "binary.json": metadata,
        "binary_body_001.json": body,
        "browser.zip": data,
        "binary_http_index.json": [{"file": "binary.json", **metadata}],
        "workspace.json": basis,
        "general_control_journeys.json": {
            "schema_version": "general-control-journeys-v1",
            "context": "original",
            "inventory_is_not_execution": True,
            "journeys": [row],
        },
    }
    return row, parent, artifacts, source_root, source_inputs


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wire_hash",
        "wire_size",
        "wrong_option",
        "wrong_certificate",
        "wrong_source_hash",
        "changed_download_bytes",
        "changed_draft",
        "foreign_path",
        "resigned_foreign_member",
        "resigned_extra_member",
        "run_workspace_direct_basis",
        "session_creation_envelope_basis",
        "basis_after_click",
        "basis_later_phase_inflated_boundary",
        "run_workspace_wrapped_wrong_shape",
        "basis_foreign_owner",
        "category_swap_resigned",
        "frozen_package_manifest_unbound",
        "clone_observation_unbound",
        "clone_digest_mismatch",
        "clone_redirect",
        "clone_substituted",
        "clone_before_click",
        "clone_after_capture_finalized",
        "clone_finishes_after_download",
    ],
)
def test_single_browser_download_requires_exact_wire_and_selected_evidence(tmp_path, monkeypatch, fault):
    row, parent, artifacts, source_root, source_inputs = download_domain_fixture(tmp_path)
    monkeypatch.setattr(gates, "ROOT", source_root)
    if fault == "wire_hash":
        artifacts["binary.json"]["response_body_sha256"] = "0" * 64
    elif fault == "wire_size":
        artifacts["binary.json"]["response_body_bytes"] += 1
    elif fault == "wrong_option":
        artifacts["binary.json"]["url"] = artifacts["binary.json"]["url"].replace("plan_id=child", "plan_id=parent")
    elif fault == "wrong_certificate":
        for value in (row["workspace_before"], row["semantic"]["workspace_after"]):
            value["alternative_evidence"]["child"]["certificate_id"] = "foreign"
    elif fault == "wrong_source_hash":
        for value in (row["workspace_before"], row["semantic"]["workspace_after"]):
            value["alternative_evidence"]["child"]["source_hashes"]["plans/child.json"] = "0" * 64
    elif fault == "changed_draft":
        row["session_after"]["draft"] = ["hidden mutation"]
    elif fault == "foreign_path":
        row["semantic"]["download_file"] = "../accepted_child/browser.zip"
    elif fault in {"resigned_foreign_member", "resigned_extra_member", "category_swap_resigned"}:
        with ZipFile(io.BytesIO(artifacts["browser.zip"])) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        if fault == "resigned_foreign_member":
            members["plans/child.json"] = b'{"plan_id":"foreign","content_hash":"foreign"}'
        elif fault == "resigned_extra_member":
            members["requests/unexpected.json"] = b"{}"
        else:
            members["requests/explanation.json"] = members.pop("explanations/explanation.json")
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        data = buffer.getvalue()
        artifacts["browser.zip"] = data
        artifacts["binary.json"].update(
            response_body_sha256=hashlib.sha256(data).hexdigest(), response_body_bytes=len(data)
        )
        artifacts["binary_http_index.json"] = [{"file": "binary.json", **artifacts["binary.json"]}]
        row["semantic"].update(download_sha256=hashlib.sha256(data).hexdigest(), download_bytes=len(data))
    elif fault in {
        "run_workspace_direct_basis",
        "run_workspace_wrapped_wrong_shape",
        "session_creation_envelope_basis",
    }:
        session = row["session_before"]
        payload = json.loads(artifacts["workspace.json"]["response_body_utf8"])
        if fault == "session_creation_envelope_basis":
            basis = domain_http("/api/sessions", payload, request={}, method="POST", phase="initial")
        else:
            value = row["workspace_before"]
            if fault == "run_workspace_wrapped_wrong_shape":
                value = {"workspace": value}
            basis = domain_http(f"/api/runs/{session['run_id']}/workspace", value, phase="initial")
        artifacts["workspace.json"] = {**basis, "page_role": "primary"}
    elif fault == "basis_after_click":
        row["semantic"]["http_before_action_count"] = 0
    elif fault == "basis_later_phase_inflated_boundary":
        artifacts["workspace.json"]["phase"] = "later"
        artifacts["general_control_journeys.json"]["journeys"].append({"phase": "later"})
    elif fault == "basis_foreign_owner":
        payload = json.loads(artifacts["workspace.json"]["response_body_utf8"])
        payload["session"]["session_id"] = "foreign"
        artifacts["workspace.json"] = {
            **domain_http("/api/sessions/session", payload, phase="initial"),
            "page_role": "primary",
        }
    elif fault == "frozen_package_manifest_unbound":
        (source_root / "runs/california-coast-coherent-demo-v1/manifest.json").write_bytes(b"{}")
    elif fault == "clone_digest_mismatch":
        artifacts["binary_body_001.json"]["response_body_sha256"] = "0" * 64
    elif fault == "clone_redirect":
        artifacts["binary_body_001.json"]["response_url"] += "&redirected=1"
    elif fault == "clone_substituted":
        artifacts["binary_body_001.json"]["response_substituted"] = True
    elif fault == "clone_before_click":
        artifacts["binary_body_001.json"]["requested_at"] = "2026-11-04T11:59:59.999+00:00"
    elif fault == "clone_after_capture_finalized":
        artifacts["binary_body_001.json"]["completed_at"] = "2026-11-04T12:00:00.070+00:00"
    elif fault == "clone_finishes_after_download":
        artifacts["binary_body_001.json"]["completed_at"] = "2026-11-04T12:00:00.050+00:00"
    if fault in {
        "wire_hash",
        "wire_size",
        "wrong_option",
        "resigned_foreign_member",
        "resigned_extra_member",
        "category_swap_resigned",
    }:
        wire = artifacts["binary.json"]
        artifacts["binary_http_index.json"] = [{"file": "binary.json", **wire}]
        artifacts["binary_body_001.json"].update(
            **{key: wire[key] for key in ("url", "response_body_sha256", "response_body_bytes")},
            response_url=wire["url"],
        )
    unbound = artifacts.pop("binary_body_001.json") if fault == "clone_observation_unbound" else None
    receipts, prefix = domain_receipts(tmp_path, artifacts, source_inputs=source_inputs)
    if unbound is not None:
        (tmp_path / "suites/capability-controls" / prefix / "binary_body_001.json").write_text(json.dumps(unbound))
    if fault == "changed_download_bytes":
        (tmp_path / "suites/capability-controls" / prefix / "browser.zip").write_bytes(b"changed after verification")
    if fault not in {
        None,
        "run_workspace_direct_basis",
        "session_creation_envelope_basis",
        "clone_finishes_after_download",
    }:
        expected_error = {
            "basis_after_click": "download_workspace_not_before_action",
            "basis_later_phase_inflated_boundary": "download_workspace_phase_not_before_action",
            "run_workspace_wrapped_wrong_shape": "download_workspace_evidence_not_actual_http",
            "basis_foreign_owner": "download_workspace_basis_owner_unbound",
            "category_swap_resigned": "download_archive_inventory_changed",
            "frozen_package_manifest_unbound": "download_frozen_source_bytes_changed",
            "clone_observation_unbound": "receipt_artifact_binding_invalid",
            "clone_digest_mismatch": "download_browser_clone_unbound",
            "clone_redirect": "download_browser_clone_unbound",
            "clone_substituted": "download_browser_clone_unbound",
            "clone_before_click": "download_browser_clone_chronology_invalid",
            "clone_after_capture_finalized": "download_browser_clone_chronology_invalid",
        }.get(fault)
        with pytest.raises(gates.ReceiptError, match=expected_error):
            gates.evidence_download_control(row, receipts, prefix, parent)
    else:
        gates.evidence_download_control(row, receipts, prefix, parent)


def journal_domain_fixture(kind):
    from copy import deepcopy

    parent, client = domain_state()
    after = {**client, "revision": 5}
    nonce = "mutation_" + "a" * 32
    request = {"expected_revision": 4, "mutation_id": nonce, "selected_day": 2}
    action = "selection"
    if kind == "refresh_protected_workspace":
        action, request = "undo", {"expected_revision": 4, "mutation_id": nonce}
    if kind in {"check_saved_action", "retry_saved_action", "refresh_current_workspace"}:
        after["selected_day"] = 2
    receipt = {
        "mutation_id": nonce,
        "action": action,
        "expected_revision": 4,
        "committed_revision": 5,
        "request_sha256": hashlib.sha256(
            json.dumps(
                {"action": action, "payload": request}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest(),
    }
    original = {"session": after, "mutation_receipt": receipt, "selected": True}
    workspace = {"accepted_plan_pointer": {"accepted_plan_id": "parent"}}
    artifacts = {"workspace.json": domain_http("/api/sessions/session", {"session": after, "workspace": workspace})}
    original_record = domain_http(
        "/api/sessions/session/selection", original, request=request, method="POST", phase="fault"
    )
    pending = {
        "schema_version": "product-pending-mutation-v1",
        **{key: client[key] for key in ("session_id", "trip_id", "run_id", "accepted_plan_id")},
        "action": action,
        "mutation_id": nonce,
        "expected_revision": 4,
        "body": original_record["request_body_utf8"],
    }
    if kind == "refresh_protected_workspace":
        pending.update(schema_version="product-pending-recovery-v1", action="recovery", unreadable_record="{broken")
    raw = "{broken" if kind == "refresh_protected_workspace" else json.dumps(pending)
    journal = {
        "tab_key": "itinerary-repair-copilot.pending-mutation.v1",
        "persistent_key": "itinerary-repair-copilot.pending-mutation.v1:session",
        "raw": raw,
        "parsed": None if kind == "refresh_protected_workspace" else pending,
        "tab_raw": raw,
        "persistent_raw": raw,
    }
    empty_journal = {**journal, "raw": None, "parsed": None, "tab_raw": None, "persistent_raw": None}
    if kind == "check_saved_action":
        artifacts["original.json"] = original_record
    status = {
        "schema_version": "product-mutation-status-v1",
        "state": "applied" if kind == "check_saved_action" else "unseen",
        "mutation_id": nonce,
        "mutation_receipt": receipt if kind == "check_saved_action" else None,
        "result": {"selected": True} if kind == "check_saved_action" else None,
    }
    artifacts["status.json"] = domain_http("/api/sessions/session/mutations/" + nonce, status)
    if kind == "retry_saved_action":
        artifacts["retry.json"] = {**original_record, "phase": "action"}
    if kind in {"cancel_pending_action", "refresh_protected_workspace"}:
        proof = {
            "schema_version": "product-mutation-resolution-v1",
            "state": "not_applied",
            "mutation_id": nonce,
            "action": action,
            "expected_revision": 4,
            "resolved_revision": 5,
            "mutation_receipt": None,
            "result": None,
        }
        artifacts["cancel.json"] = domain_http(
            "/api/sessions/session/mutations/" + nonce + "/cancel",
            proof,
            request={"action": action, "request": request},
            method="POST",
        )
    fault = domain_delivery_fault(
        original_record,
        ["original.json"] if kind == "check_saved_action" else [],
        boundary="before_body" if kind == "check_saved_action" else "before_send",
    )
    fault.update(client_session_before=client, journal=journal)
    if kind == "refresh_protected_workspace":
        fault = {
            "schema_version": "native-corrupt-journal-fault-v1",
            "context": "original",
            "journal": journal,
            "recorded_at": "1970-01-01T00:01:40Z",
            "recovery_observed_at": "1970-01-01T00:01:43Z",
            "journal_writes": [
                {
                    "key": journal["tab_key"],
                    "raw": json.dumps(pending),
                    "at": "1970-01-01T00:01:42Z",
                    "storage": "sessionStorage",
                }
            ],
        }
    if kind == "refresh_current_workspace":
        del artifacts["status.json"]
        artifacts["secondary.json"] = {**original_record, "page_role": "secondary"}
        artifacts["failed.json"] = domain_http(
            "/api/sessions/session", {"session": after, "workspace": workspace}, phase="fault"
        )
        fault = domain_delivery_fault(artifacts["failed.json"], ["secondary.json", "failed.json"])
        fault.update(client_session_before=client, secondary_selection=original)
        artifacts["general_control_events.json"] = {
            "events": [
                {"trusted": True, "type": "click", "at": 100500, "ancestors": [{"attributes": {"data-day": "2"}}]}
            ]
        }
        journal = empty_journal
    artifacts["fault.json"] = fault
    records = {
        name: value
        for name, value in artifacts.items()
        if value.get("schema_version") == "e2e1-product-http-io-v1" and value["phase"] == "action"
    }
    row = {
        "context": "original",
        "binding_id": kind,
        "session_before": deepcopy(client),
        "session_after": deepcopy(after),
        "draft": [],
        "semantic": {
            "schema_version": "control-journal-recovery-v1",
            "fault_file": "fault.json",
            "journal_before": journal,
            "journal_after": empty_journal,
            "workspace_after": workspace,
            "dom_before": domain_dom_surface(client, recovery={"visible": True}),
            "dom_after": domain_dom_surface(after, recovery={"visible": False}),
            "request_files": [name for name in ("original.json", "retry.json", "secondary.json") if name in artifacts],
            "resolution_files": [
                name for name in ("status.json", "cancel.json", "workspace.json", "failed.json") if name in artifacts
            ],
            "release_files": [],
        },
    }
    return row, records, parent, artifacts


@pytest.mark.parametrize(
    "kind",
    [
        "check_saved_action",
        "retry_saved_action",
        "cancel_pending_action",
        "refresh_protected_workspace",
        "refresh_current_workspace",
    ],
)
def test_native_journal_fault_resolves_only_actual_nonce_and_authoritative_state(tmp_path, kind):
    row, records, parent, artifacts = journal_domain_fixture(kind)
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    gates.journal_control(row, records, receipts, prefix, parent)


@pytest.mark.parametrize(
    "fault",
    [
        "request_digest",
        "nonce",
        "result",
        "invented_wire",
        "early_fault",
        "journal_not_cleared",
        "wrong_workspace",
        "retry_new_body",
        "fake_protected_write",
        "fence_missing",
        "secondary_untrusted",
    ],
)
def test_journal_plausible_recovery_cannot_lose_protocol_or_fault_binding(tmp_path, fault):
    kind = {
        "retry_new_body": "retry_saved_action",
        "fake_protected_write": "refresh_protected_workspace",
        "fence_missing": "cancel_pending_action",
        "secondary_untrusted": "refresh_current_workspace",
    }.get(fault, "check_saved_action")
    row, records, parent, artifacts = journal_domain_fixture(kind)
    if fault in {"request_digest", "nonce", "result"}:
        value = json.loads(artifacts["status.json"]["response_body_utf8"])
        if fault == "request_digest":
            value["mutation_receipt"]["request_sha256"] = "0" * 64
        elif fault == "nonce":
            value["mutation_id"] = "mutation_" + "b" * 32
        else:
            value["result"] = {"invented": True}
        artifacts["status.json"] = domain_http("/api/sessions/session/mutations/" + "mutation_" + "a" * 32, value)
    elif fault == "invented_wire":
        artifacts["fault.json"]["call"]["response_substituted"] = True
    elif fault == "early_fault":
        artifacts["fault.json"]["call"]["failed_at"] = "1970-01-01T00:01:00Z"
    elif fault == "journal_not_cleared":
        row["semantic"]["journal_after"] = row["semantic"]["journal_before"]
    elif fault == "wrong_workspace":
        row["semantic"]["workspace_after"] = {"accepted_plan_pointer": {"accepted_plan_id": "foreign"}}
    elif fault == "retry_new_body":
        value = json.loads(artifacts["retry.json"]["request_body_utf8"])
        value["mutation_id"] = "mutation_" + "b" * 32
        artifacts["retry.json"] = domain_http(
            "/api/sessions/session/selection",
            json.loads(artifacts["retry.json"]["response_body_utf8"]),
            request=value,
            method="POST",
        )
    elif fault == "fake_protected_write":
        artifacts["fault.json"]["journal_writes"] = []
    elif fault == "fence_missing":
        value = json.loads(artifacts["cancel.json"]["response_body_utf8"])
        value["resolved_revision"] = 4
        artifacts["cancel.json"] = domain_http(
            artifacts["cancel.json"]["url"].removeprefix("http://127.0.0.1:8127"),
            value,
            request=json.loads(artifacts["cancel.json"]["request_body_utf8"]),
            method="POST",
        )
    else:
        artifacts["general_control_events.json"]["events"][0]["trusted"] = False
    records = {name: artifacts[name] for name in records}
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    with pytest.raises(gates.ReceiptError):
        gates.journal_control(row, records, receipts, prefix, parent)


def availability_domain_fixture(kind):
    from copy import deepcopy

    parent, session = domain_state()
    source_text = {
        "app.js": "signOut.hidden = window.PRODUCT_DEPLOYMENT?.static_frontend !== true;\n"
        'if (!signOut.hidden) signOut.addEventListener("click", () => {});\n'
        'if(bundle?.parameters?.additional_yosemite_days!==3)return "";',
        "deployment.js": "// Local mode\nwindow.PRODUCT_DEPLOYMENT = null;\n",
        "deployment-client.js": "if (config == null) {return {ensureHostedLogin: async () => {}, signOutHosted: () => {}};}",
    }
    inputs, artifacts = [], {}
    for name, body in source_text.items():
        path = "src/itinerary_system/product_app/static/js/" + name
        capture = domain_http("/static/js/" + name, {})
        capture.update(
            schema_version="e2e1-served-source-http-v1",
            source_path=path,
            page_role="primary",
            response_body_utf8=body,
            response_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
            response_original_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
        )
        artifacts[name + ".json"] = capture
        inputs.append({"path": path, "sha256": capture["response_body_sha256"], "size_bytes": len(body.encode())})
    surface = {
        "map": parent,
        "session": session,
        "config_own_property": True,
        "config_value": None,
        "sign_out": [{"hidden": True, "visible": False, "disabled": False}],
        "sign_in_count": 0,
        "auth_requests": [],
        "guide_open_count": 0,
        "guide_day_count": 0,
    }
    gate = (
        "hosted_auth_controls_runtime_acceptance_pending"
        if kind.startswith("hosted_")
        else "official_live_yosemite_positive_guide_controls_required"
    )
    row = {
        "binding_id": kind,
        "status": "unavailable_by_verified_local_mode"
        if kind.startswith("hosted_")
        else "unavailable_in_current_planning_context",
        "source_files": [name + ".json" for name in source_text],
        "http_files": [],
        "before": deepcopy(surface),
        "after": deepcopy(surface),
        "required_external_gate": gate,
    }
    artifacts["control_availability.json"] = {
        "schema_version": "control-availability-v1",
        "context": "original",
        "observations": [row],
    }
    registry = {
        "external_gate_policy": {
            "conditional_control_requirements": {
                kind: {
                    "gate": gate,
                    "contexts": ["original", "accepted_child"],
                    "required_for_full_phase": True,
                    "required_for_deterministic_aggregate": False,
                }
            }
        }
    }
    return parent, row, artifacts, inputs, registry


@pytest.mark.parametrize("kind", ["hosted_sign_in", "hosted_sign_out", "yosemite_guide_open", "yosemite_guide_day"])
def test_configured_absence_remains_unexecuted_and_external_acceptance_required(tmp_path, kind):
    parent, row, artifacts, inputs, fixture_registry = availability_domain_fixture(kind)
    registry = json.loads((gates.ROOT / "configs/e2e1_interaction_coverage.json").read_text(encoding="utf-8"))
    row["after"]["session"].update(revision=7, selected_day=7, selected_stop_id="other-current-stop")
    receipts, _prefix = domain_receipts(tmp_path, artifacts, source_inputs=inputs)
    result = gates.control_availability(receipts, registry, "original", parent, [{"binding_id": kind}])
    assert result[kind]["status"] == row["status"] and result[kind]["executed"] is False
    assert result[kind]["external_acceptance_verified"] is False
    assert result[kind]["required_external_gate"] == row["required_external_gate"]
    policy = registry["external_gate_policy"]["conditional_control_requirements"][kind]
    assert policy == fixture_registry["external_gate_policy"]["conditional_control_requirements"][kind]
    for invalid_contexts in (None, ["original"]):
        rejected = deepcopy(registry)
        rejected_policy = rejected["external_gate_policy"]["conditional_control_requirements"][kind]
        if invalid_contexts is None:
            del rejected_policy["contexts"]
        else:
            rejected_policy["contexts"] = invalid_contexts
        assert {key: value for key, value in rejected_policy.items() if key != "contexts"} == {
            key: value for key, value in policy.items() if key != "contexts"
        }
        with pytest.raises(gates.ReceiptError, match="^control_availability_external_requirement_missing$"):
            gates.control_availability(receipts, rejected, "original", parent, [{"binding_id": kind}])


@pytest.mark.parametrize(
    "fault",
    [
        "missing_policy",
        "waived_external",
        "hosted_config",
        "missing_config",
        "visible_auth",
        "fake_disabled",
        "login_present",
        "auth_attempt",
        "served_body_changed",
        "source_304",
        "API_source_schema",
        "wrong_source_index",
        "foreign_context",
        "guide_available",
        "guide_present",
    ],
)
def test_conditional_absence_cannot_hide_enabled_controls_or_waive_live_acceptance(tmp_path, fault):
    kind = "yosemite_guide_open" if fault.startswith("guide_") else "hosted_sign_out"
    parent, row, artifacts, inputs, registry = availability_domain_fixture(kind)
    if fault == "missing_policy":
        registry["external_gate_policy"] = {}
    elif fault == "waived_external":
        registry["external_gate_policy"]["conditional_control_requirements"][kind]["required_for_full_phase"] = False
    elif fault == "hosted_config":
        row["after"]["config_value"] = {"static_frontend": True}
    elif fault == "missing_config":
        row["after"]["config_own_property"] = False
    elif fault == "visible_auth":
        row["after"]["sign_out"][0]["visible"] = True
    elif fault == "fake_disabled":
        row["after"]["sign_out"][0]["disabled"] = True
    elif fault == "login_present":
        row["after"]["sign_in_count"] = 1
    elif fault == "auth_attempt":
        row["after"]["auth_requests"] = [{"method": "POST", "path": "/auth/v1/token"}]
    elif fault == "served_body_changed":
        artifacts["deployment.js.json"]["response_body_utf8"] = "window.PRODUCT_DEPLOYMENT={};"
    elif fault == "source_304":
        artifacts["deployment.js.json"]["response_status_code"] = 304
    elif fault == "API_source_schema":
        artifacts["deployment.js.json"]["schema_version"] = "e2e1-product-http-io-v1"
    elif fault == "foreign_context":
        artifacts["control_availability.json"]["context"] = "accepted_child"
    elif fault == "guide_available":
        for side in ("before", "after"):
            row[side]["session"]["proposal"] = {
                "runtime_execution": {
                    "planning_bundle": {"parameters": {"additional_yosemite_days": 3}, "plan": {"plan_id": "parent"}}
                }
            }
    elif fault == "guide_present":
        row["after"]["guide_open_count"] = 1
    receipts, prefix = domain_receipts(tmp_path, artifacts, source_inputs=inputs)
    if fault == "wrong_source_index":
        path = tmp_path / "suites/capability-controls" / prefix / "source_http_index.json"
        value = json.loads(path.read_text())
        value["records"] = []
        # This is a post-verification tamper: keep the original signed manifest.
        path.write_text(json.dumps(value))
    with pytest.raises(gates.ReceiptError):
        gates.control_availability(receipts, registry, "original", parent, [{"binding_id": kind}])


def impact_domain_fixture():
    from copy import deepcopy

    parent, session = domain_state()
    session["draft"] = [{"type": "set_stop_role", "target": "stop", "parameters": {"role": "scenic_stop"}}]
    payload = {
        "schema_version": "product-draft-impact-preview-v1",
        "session_id": "session",
        "session_revision": 4,
        "parent_plan_id": "parent",
        "parent_plan_content_hash": "parent-hash",
        "summary": {"operation_count": 1, "blocking_codes": []},
    }
    failed = domain_http(
        "/api/sessions/session/draft/impact-preview",
        payload,
        request={"expected_revision": 4},
        method="POST",
        phase="fault",
    )
    recovery = {**failed, "phase": "action"}
    row = {
        "context": "original",
        "session_before": deepcopy(session),
        "session_after": deepcopy(session),
        "draft": deepcopy(session["draft"]),
        "semantic": {
            "schema_version": "control-draft-impact-recovery-v1",
            "fault_file": "fault.json",
            "failed_response_file": "failed.json",
            "recovery_response_file": "recovery.json",
            "workspace_after": {"accepted_plan_pointer": {"accepted_plan_id": "parent"}},
            "dom_before": domain_dom_surface(session, impact={"retry_visible": True, "text": "Impact unavailable"}),
            "dom_after": domain_dom_surface(
                session, impact={"retry_visible": False, "text": "1 draft operation · draft only"}
            ),
        },
    }
    return (
        row,
        {"recovery.json": recovery},
        parent,
        {
            "failed.json": failed,
            "recovery.json": recovery,
            "fault.json": domain_delivery_fault(failed, ["failed.json"]),
        },
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "stale_revision",
        "new_operation",
        "invented_fault",
        "wrong_parent",
        "unchanged_error",
        "missing_summary",
        "wrong_operation_count",
    ],
)
def test_impact_retry_is_an_exact_current_read_with_preserved_real_draft(tmp_path, fault):
    row, records, parent, artifacts = impact_domain_fixture()
    if fault == "stale_revision":
        record = artifacts["recovery.json"]
        artifacts["recovery.json"] = domain_http(
            gates.urlsplit(record["url"]).path,
            json.loads(record["response_body_utf8"]),
            request={"expected_revision": 3},
            method="POST",
        )
    elif fault == "new_operation":
        artifacts["unrelated.json"] = domain_http(
            "/api/sessions/session/draft/operations", {}, request={}, method="POST"
        )
        records["unrelated.json"] = artifacts["unrelated.json"]
    elif fault == "invented_fault":
        artifacts["fault.json"]["call"]["response_substituted"] = True
    elif fault == "wrong_parent":
        row["semantic"]["workspace_after"]["accepted_plan_pointer"]["accepted_plan_id"] = "foreign"
    elif fault == "unchanged_error":
        row["semantic"]["dom_after"]["impact"]["retry_visible"] = True
    elif fault == "missing_summary":
        row["semantic"]["dom_after"]["impact"]["text"] = ""
    elif fault == "wrong_operation_count":
        value = json.loads(artifacts["recovery.json"]["response_body_utf8"])
        value["summary"]["operation_count"] = 2
        artifacts["recovery.json"] = domain_http(
            "/api/sessions/session/draft/impact-preview", value, request={"expected_revision": 4}, method="POST"
        )
    records = {name: artifacts[name] for name in records}
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    if fault:
        with pytest.raises(gates.ReceiptError):
            gates.impact_control(row, records, receipts, prefix, parent)
    else:
        gates.impact_control(row, records, receipts, prefix, parent)


@pytest.mark.parametrize("omitted_mutation", [False, True])
def test_domain_dispatch_requires_complete_own_phase_http_not_a_selected_subset(tmp_path, omitted_mutation):
    source, _binding, _parent, event, observation, base = general_fixture()
    row, _records, parent, artifacts = interest_domain_fixture(tmp_path)
    kind, selector = "interest_regions_open", "#map-interest-button"
    source["selector"] = selector
    binding = source_mapping(source)
    binding.update(binding_id=kind)
    event.update(
        at=101000,
        matches=[{"binding_id": kind, "selector": selector}],
        ancestors=[{"id": "map-interest-button", "attributes": {}}],
    )
    observation.update(binding_id=kind, selector=selector, phase="action_before")
    base.update(
        row,
        phase="action",
        selector=selector,
        trusted_events=[event],
        accepted_plan_id=parent["active_plan_id"],
        accepted_plan_content_hash=parent["active_plan_content_hash"],
        outcome={"selector": selector, "attribute": "aria-pressed", "value": "true"},
        dom_result={"attributes": {"aria-pressed": "true"}},
        http_files=["interest.json"],
    )
    artifacts.update(
        {
            "general_control_inventory.json": {
                "schema_version": "general-control-inventory-v1",
                "context": "original",
                "presence_is_not_execution": True,
                "absent_is_not_unsupported": True,
                "observations": [observation],
            },
            "general_control_journeys.json": {
                "schema_version": "general-control-journeys-v1",
                "context": "original",
                "inventory_is_not_execution": True,
                "journeys": [base],
            },
            "general_control_events.json": {
                "schema_version": "general-control-events-v1",
                "context": "original",
                "trusted_event_is_not_semantic_completion": True,
                "events": [event],
            },
            "capability_snapshot.json": {"capabilities": {"draft_capabilities": {"operations": {}}}},
            "browser_assertions.json": {"parent": parent},
        }
    )
    if omitted_mutation:
        artifacts["unlisted.json"] = domain_http("/api/sessions/session/accept", {}, request={}, method="POST")
    sources, bindings = [source], [binding]
    if not omitted_mutation:
        from copy import deepcopy

        close, _records, _parent, _artifacts = interest_domain_fixture(tmp_path, "interest_regions_close")
        close_source = {
            **source,
            "selector": "#close-interest-regions",
            "source_anchor": "actual close listener",
        }
        close_binding = source_mapping(close_source)
        close_binding.update(binding_id="interest_regions_close")
        sources.append(close_source)
        bindings.append(close_binding)
        for ordinal, (label, template, action_kind, action_selector) in enumerate(
            [
                ("close-1", close, "interest_regions_close", "#close-interest-regions"),
                ("reopen", row, "interest_regions_open", "#map-interest-button"),
                ("close-2", close, "interest_regions_close", "#close-interest-regions"),
            ],
            1,
        ):
            current_event = deepcopy(event)
            current_event.update(
                at=101000 + ordinal * 100,
                matches=[{"binding_id": action_kind, "selector": action_selector}],
                ancestors=[{"id": action_selector[1:], "attributes": {}}],
            )
            current = {
                **deepcopy(base),
                **deepcopy(template),
                "phase": label,
                "selector": action_selector,
                "trusted_events": [current_event],
            }
            current_observation = deepcopy(observation)
            current_observation.update(binding_id=action_kind, selector=action_selector, phase=label + "_before")
            if action_kind == "interest_regions_close":
                current.update(
                    outcome={"selector": ".interest-region-panel", "visible": False},
                    dom_result={"visible": False},
                    http_files=[],
                )
                current["semantic"]["basis_response_file"] = "reopen.json" if label == "close-2" else "interest.json"
            else:
                artifacts["reopen.json"] = {**artifacts["interest.json"], "phase": label}
                current["http_files"] = ["reopen.json"]
                current["semantic"]["response_file"] = "reopen.json"
            artifacts["general_control_inventory.json"]["observations"].append(current_observation)
            artifacts["general_control_journeys.json"]["journeys"].append(current)
            artifacts["general_control_events.json"]["events"].append(current_event)
    receipts, _prefix = domain_receipts(tmp_path, artifacts)
    registry = {
        "controls": [{key: "legacy source metadata" for key in gates.CONTROL_FIELDS}],
        "required_contexts": ["original"],
        "source_bindings": bindings,
    }
    if omitted_mutation:
        with pytest.raises(gates.ReceiptError, match="control_action_http_inventory_incomplete"):
            gates.control_gate(receipts, registry, sources)
    else:
        result = gates.control_gate(receipts, registry, sources)
        assert result["passed"] is True and len(result["executed_controls"]) == 2
        closed = next(item for item in result["executed_controls"] if item["binding_id"] == "interest_regions_close")
        assert closed["journeys"] == ["close-1", "close-2"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_file",
        "wrong_bytes",
        "digest_suffix",
        "path_escape",
        "unbound_id",
        "inline_ambiguity",
        "invalid_fc",
        "unbound_manifest",
    ],
)
def test_map_source_data_reference_requires_exact_manifest_bound_canonical_payload(tmp_path, fault):
    row, _records, _parent, artifacts = interest_domain_fixture(tmp_path)
    surface = row["semantic"]["after"]
    reference = surface["source_data_files"]["interest-pois"]
    raw = artifacts[reference["file"]]
    if fault in {"missing_file", "unbound_manifest"}:
        artifacts.pop(reference["file"])
    elif fault == "wrong_bytes":
        artifacts[reference["file"]] = raw[::-1]
    elif fault == "digest_suffix":
        reference["sha256"] = reference["sha256"][:24] + (
            "0" * 40 if reference["sha256"][24:] != "0" * 40 else "1" * 40
        )
    elif fault == "path_escape":
        reference["file"] = "../" + reference["file"]
    elif fault == "unbound_id":
        surface["source_data_files"]["foreign-source-id"] = surface["source_data_files"].pop("interest-pois")
    elif fault == "inline_ambiguity":
        surface["sources"]["interest-pois"]["data"] = json.loads(raw)
    elif fault == "invalid_fc":
        surface["source_data_files"]["interest-pois"] = map_source_data_fixture(
            {"type": "FeatureCollection", "features": {}}, artifacts
        )
    receipts, prefix = domain_receipts(tmp_path, artifacts)
    if fault == "unbound_manifest":
        (tmp_path / "suites/capability-controls" / prefix / reference["file"]).write_bytes(raw)
    with pytest.raises(gates.ReceiptError):
        gates.resolve_map_sources(surface, receipts, prefix)
