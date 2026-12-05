"""Focused tamper checks for the unregistered deterministic chat-family gate."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_e2e1_chat_closure as verifier  # noqa: E402
import verify_e2e1_vertical_slice as core  # noqa: E402


def _turn_fixture():
    request = {"message": "Keep Pfeiffer Big Sur State Park.", "client_message_id": "message", "expected_revision": 7}
    context = {
        "accepted_plan_id": "child",
        "accepted_plan_content_hash": "hash",
        "allowed_stop_ids": ["pfeiffer"],
        "session_revision": 7,
        "conversation_memory": {"plan_id": "child", "plan_content_hash": "hash"},
        "selected_day": 5,
        "selected_stop_id": "pfeiffer",
        "selected_candidate_id": None,
        "selected_segment_id": None,
        "selected_alternative_id": None,
    }
    turn = {"provider": "deterministic", "user_message": request["message"], "context_revision": 7}
    output = {"turn": turn, "session": {"accepted_plan_id": "child", "draft": []}}
    binding = {
        "plan_id": "child",
        "plan_content_hash": "hash",
        **{
            name: context[name]
            for name in (
                "selected_day",
                "selected_stop_id",
                "selected_candidate_id",
                "selected_segment_id",
                "selected_alternative_id",
            )
        },
    }
    digest = verifier.context_digest(context, [])
    events = [{"payload": output}]
    row = {
        "input": request,
        "events": events,
        "output": output,
        "context": context,
        "bound_history": [],
        "context_sha256": digest,
        "dispatch_record": {
            "context_binding": binding,
            "context_sha256": digest,
            "client_message_id": "message",
            "attempt_budget": 1,
            "attempt_count": 1,
            "outcome": "completed",
            "turn": turn,
        },
    }
    identities = {("child", "hash"): {"rendered_marker_ids": ["pfeiffer"]}}
    return row, request, events, identities


def test_exact_context_and_durable_dispatch_bound_to_website_turn(monkeypatch):
    row, request, events, identities = _turn_fixture()
    monkeypatch.setattr(verifier, "_stream", lambda http: (request, events))
    verifier.chat_turn(row, {}, identities)


@pytest.mark.parametrize(
    "fault",
    [
        "stale_stop",
        "wrong_plan",
        "wrong_memory_plan",
        "wrong_history",
        "wrong_binding",
        "wrong_message_id",
        "second_attempt",
        "unknown_as_completed",
        "changed_turn",
        "send_staged_draft",
    ],
)
def test_conversation_counterexamples_reject_context_or_dispatch_disconnection(monkeypatch, fault):
    row, request, events, identities = _turn_fixture()
    monkeypatch.setattr(verifier, "_stream", lambda http: (request, events))
    if fault == "stale_stop":
        row["context"]["allowed_stop_ids"] = ["removed_bixby"]
    elif fault == "wrong_plan":
        row["context"]["accepted_plan_id"] = "old_parent"
    elif fault == "wrong_memory_plan":
        row["context"]["conversation_memory"]["plan_id"] = "old_parent"
    elif fault == "wrong_history":
        row["bound_history"] = [{"wrong": "older context"}]
    elif fault == "wrong_binding":
        row["dispatch_record"]["context_binding"]["selected_day"] = 6
    elif fault == "wrong_message_id":
        row["dispatch_record"]["client_message_id"] = "other"
    elif fault == "second_attempt":
        row["dispatch_record"]["attempt_count"] = row["dispatch_record"]["attempt_budget"] = 2
    elif fault == "unknown_as_completed":
        row["dispatch_record"]["outcome"] = "unknown"
    elif fault == "changed_turn":
        row["dispatch_record"]["turn"] = deepcopy(row["output"]["turn"])
        row["dispatch_record"]["turn"]["user_message"] = "changed"
    else:
        row["output"]["session"]["draft"] = [{"type": "keep_stop"}]
    with pytest.raises(core.E2E1VerificationError):
        verifier.chat_turn(row, {}, identities)


@pytest.mark.parametrize(
    "intent,expected",
    [
        ({"type": "keep_stop", "target_stop_id": "golden_gate"}, ("keep_stop", "golden_gate", {})),
        (
            {"type": "replace_nearby", "target_stop_id": "bixby", "candidate_id": "pfeiffer"},
            ("replace_nearby", "bixby", {"candidate_id": "pfeiffer"}),
        ),
        (
            {"type": "add_candidate", "candidate_id": "lobos", "destination_day": 5},
            ("add_candidate", "lobos", {"day": 5}),
        ),
        (
            {"type": "set_stop_role", "target_stop_id": "wharf", "parameters": {"role": "meal"}},
            ("set_stop_role", "wharf", {"role": "meal"}),
        ),
    ],
)
def test_chat_intent_maps_to_same_operation_without_semantic_substitution(intent, expected):
    assert verifier.interpretation_operation(intent) == expected


def test_missing_chat_closure_evidence_is_not_a_pass_or_raw_key_error(tmp_path):
    with pytest.raises(core.E2E1VerificationError, match="e2e1_chat_closure_evidence_malformed"):
        verifier.verify(tmp_path, "http://127.0.0.1:8127")


@pytest.mark.parametrize("label", verifier.NUMERIC_CLARIFICATIONS)
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "prompt",
        "proposal",
        "empty_question",
        "draft",
        "preview",
        "accepted_plan",
        "before_hash",
        "after_geometry",
        "after_markers",
    ],
)
def test_numeric_chat_negative_requires_clarification_and_unchanged_canonical_parent(label, fault):
    parent = {
        "active_plan_id": "accepted",
        "active_plan_content_hash": "parent_hash",
        "rendered_map_plan_id": "accepted",
        "rendered_geometry_hash": "geometry",
        "rendered_marker_ids": ["wharf"],
    }
    row = {
        "case": label,
        "input": verifier.NUMERIC_CLARIFICATIONS[label],
        "map_before": deepcopy(parent),
        "map": deepcopy(parent),
        "output": {
            "turn": {
                "interpretation": {
                    "state": "clarification_required",
                    "intents": [
                        {
                            "type": "request_clarification",
                            "clarification_question": "What is your maximum daily driving time in hours or minutes?"
                            if label == "driving_limit"
                            else "Which single exact duration?",
                        }
                    ],
                }
            },
            "session": {"draft": [], "proposal": None, "accepted_plan_id": "accepted"},
        },
    }
    if fault == "prompt":
        row["input"] = "Spend 90 minutes at Stearns Wharf."
    elif fault == "proposal":
        row["output"]["turn"]["interpretation"]["state"] = "proposal_ready"
    elif fault == "empty_question":
        row["output"]["turn"]["interpretation"]["intents"][0]["clarification_question"] = ""
    elif fault == "draft":
        row["output"]["session"]["draft"] = [{"type": "set_stop_duration"}]
    elif fault == "preview":
        row["output"]["session"]["proposal"] = {"state": "eligible"}
    elif fault == "accepted_plan":
        row["output"]["session"]["accepted_plan_id"] = "other"
    elif fault == "before_hash":
        row["map_before"]["active_plan_content_hash"] = "other"
    elif fault == "after_geometry":
        row["map"]["rendered_geometry_hash"] = "other"
    elif fault == "after_markers":
        row["map"]["rendered_marker_ids"] = ["other"]
    if fault is None:
        verifier.numeric_clarification(row, parent)
        if label == "driving_limit":
            wrong_question = deepcopy(row)
            wrong_question["output"]["turn"]["interpretation"]["intents"][0]["clarification_question"] = (
                "Which single exact duration?"
            )
            with pytest.raises(core.E2E1VerificationError, match="driving_limit_question_missing"):
                verifier.numeric_clarification(wrong_question, parent)
    else:
        with pytest.raises(core.E2E1VerificationError):
            verifier.numeric_clarification(row, parent)


def _lifecycle():
    operation = {"operation_id": "kept", "type": "keep_stop"}
    session = {
        "session_id": "session",
        "accepted_plan_id": "parent",
        "draft": [operation],
        "proposal": {"child": "candidate"},
    }
    row = {
        "case": "keep_only_original",
        "operations": [operation],
        "scope": "evaluated_preview_only",
        "assertions_passed": True,
    }
    records = [
        {
            "phase": row["case"],
            "method": "GET",
            "url": "/api/sessions/session",
            "response_body_utf8": json.dumps({"session": session}),
        },
        {
            "phase": row["case"],
            "method": "POST",
            "url": "/draft/undo",
            "response_body_utf8": json.dumps(
                {"undone": operation, "session": {**session, "draft": [], "proposal": None}}
            ),
        },
    ]
    return row, {"session": session, "proposal": session["proposal"]}, records


def test_reload_and_undo_bind_actual_http():
    verifier.journey_lifecycle_http(*_lifecycle())


@pytest.mark.parametrize(
    "fault",
    [
        "missing_reload",
        "missing_undo",
        "wrong_reloaded_plan",
        "wrong_undo",
        "unexpected_accept",
        "false_acceptance_scope",
    ],
)
def test_lifecycle_cannot_be_claimed_without_exact_reload_and_undo(fault):
    row, payload, records = _lifecycle()
    if fault == "missing_reload":
        records.pop(0)
    elif fault == "missing_undo":
        records.pop()
    elif fault == "wrong_reloaded_plan":
        body = json.loads(records[0]["response_body_utf8"])
        body["session"]["accepted_plan_id"] = "wrong"
        records[0]["response_body_utf8"] = json.dumps(body)
    elif fault == "wrong_undo":
        body = json.loads(records[-1]["response_body_utf8"])
        body["undone"]["operation_id"] = "other"
        records[-1]["response_body_utf8"] = json.dumps(body)
    elif fault == "unexpected_accept":
        records.append({"phase": row["case"], "method": "POST", "url": "/accept"})
    else:
        row["scope"] = "preview_then_explicit_acceptance_and_reload"
    with pytest.raises(core.E2E1VerificationError):
        verifier.journey_lifecycle_http(row, payload, records)


def _official_response_fixture(tmp_path):
    import verify_e2e1_official_live_replan as official

    raw = b"Synthetic unit protocol bytes; never native official evidence."
    (tmp_path / "official_001.body").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    source = {
        "source_id": "big_sur_park",
        "url": official.URLS["big_sur_park"],
        "status": "retrieved",
        "body_sha256": digest,
        "retrieved_at": "2026-11-03T08:11:21+00:00",
    }
    operation = {"operation_id": "operation_" + "a" * 32}
    parent = {"active_plan_id": "parent", "active_plan_content_hash": "parent_hash"}
    row = {
        "body_file": "official_001.body",
        "body_bytes": len(raw),
        "body_sha256": digest,
        "source_id": source["source_id"],
        "url": source["url"],
        "reader_url": source["url"],
        "response_url": source["url"],
        "status": 200,
        "method": "GET",
        "timeout_seconds": 8,
        "error_type": None,
        "operation": operation,
        "request_id": "trip_request_unit",
        "parent_plan_id": "parent",
        "parent_content_hash": "parent_hash",
        "started_at": "2026-11-03T08:11:19+00:00",
        "completed_at": "2026-11-03T08:11:20+00:00",
        "resolved_addresses": ["192.0.2.1"],
        "connections": [{"address": "192.0.2.1", "port": 443}],
        "tls": {"server_hostname": "www.parks.ca.gov", "check_hostname": True, "verify_mode": 2, "version": "TLSv1.3"},
    }
    return official, row, source, operation, parent


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "body",
        "URL",
        "status",
        "method",
        "operation",
        "parent",
        "expired",
        "future",
        "naive",
        "TLS",
        "DNS",
        "no_connect",
        "redirect",
        "timeout",
        "oversize",
        "raw_count_bool",
        "TLS_name",
        "TLS_verification",
        "missing_TLS",
        "request_id",
        "response_after_case",
    ],
)
def test_official_live_response_requires_real_byte_identity_and_scoped_transport(tmp_path, fault):
    official, row, source, operation, parent = _official_response_fixture(tmp_path)
    if fault == "body":
        (tmp_path / row["body_file"]).write_bytes(b"changed")
    elif fault == "URL":
        row["url"] = "https://example.invalid/"
    elif fault == "status":
        row["status"] = 503
    elif fault == "method":
        row["method"] = "POST"
    elif fault == "operation":
        row["operation"] = {"operation_id": "different"}
    elif fault == "parent":
        row["parent_content_hash"] = "different"
    elif fault == "expired":
        source["retrieved_at"] = "2026-11-03T07:00:00+00:00"
    elif fault == "future":
        source["retrieved_at"] = "2026-11-04T08:11:21+00:00"
    elif fault == "naive":
        source["retrieved_at"] = "2026-11-03T08:11:21"
    elif fault == "TLS":
        row["tls"]["check_hostname"] = False
    elif fault == "DNS":
        row["connections"][0]["address"] = "192.0.2.2"
    elif fault == "no_connect":
        row["connections"] = []
    elif fault == "redirect":
        row["response_url"] += "&redirected=1"
    elif fault == "timeout":
        row["timeout_seconds"] = 30
    elif fault == "oversize":
        raw = b"x" * 1_000_001
        (tmp_path / row["body_file"]).write_bytes(raw)
        row["body_bytes"] = len(raw)
        row["body_sha256"] = source["body_sha256"] = hashlib.sha256(raw).hexdigest()
    elif fault == "raw_count_bool":
        row["body_bytes"] = True
    elif fault == "TLS_name":
        row["tls"]["server_hostname"] = "other.invalid"
    elif fault == "TLS_verification":
        row["tls"]["verify_mode"] = 0
    elif fault == "missing_TLS":
        row["tls"] = None
    elif fault == "request_id":
        row["request_id"] = "trip_request_foreign"
    elif fault == "response_after_case":
        row["completed_at"] = "2026-11-03T08:11:23+00:00"
    args = (tmp_path, row, source, operation, parent, "trip_request_unit", "2026-11-03T08:11:22+00:00")
    if fault is None:
        official.official_response(*args)
    else:
        with pytest.raises(core.E2E1VerificationError):
            official.official_response(*args)


def test_missing_official_live_bundle_cannot_reclassify_historical_core_failure(tmp_path):
    import verify_e2e1_official_live_replan as official

    with pytest.raises(core.E2E1VerificationError, match="evidence_malformed"):
        official.verify(tmp_path)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wrong_code",
        "wrong_status",
        "open_evidence_refused",
        "persisted_proposal",
        "child_rendered",
        "claimed_guide_click",
        "false_positive_guide",
        "guide_present",
        "ordinal_bool",
    ],
)
def test_actual_Yosemite_refusal_never_becomes_positive_guide_coverage(fault):
    import verify_e2e1_official_live_replan as official

    parent = {
        "active_plan_id": "parent",
        "active_plan_content_hash": "hash",
        "rendered_map_plan_id": "parent",
        "rendered_geometry_hash": "geometry",
        "rendered_marker_ids": ["accepted_stop"],
    }
    row = {
        "case": "yosemite",
        "parent": parent,
        "rendered": deepcopy(parent),
        "guide_status": "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS",
        "guide_absence": {"open_count": 0, "guide_count": 0, "day_count": 0, "parent_map": deepcopy(parent)},
    }
    payload = {"detail": "trip_planning_official_access_unresolved"}
    status = 409
    sources = [{"source_id": "yosemite_conditions", "park_access": "closed_or_unknown"}]
    reloaded = {"proposal": None}
    controls = []
    if fault == "wrong_code":
        payload["detail"] = "routing_timeout"
    elif fault == "wrong_status":
        status = 503
    elif fault == "open_evidence_refused":
        sources[0]["park_access"] = "open_with_hazards"
    elif fault == "persisted_proposal":
        reloaded["proposal"] = {"child_plan_id": "fabricated"}
    elif fault == "child_rendered":
        row["rendered"]["active_plan_id"] = "fabricated"
    elif fault == "claimed_guide_click":
        controls.append({"binding_id": "yosemite_guide_open"})
    elif fault == "false_positive_guide":
        row["guide_status"] = "POSITIVE_GUIDE_VERIFIED"
    elif fault == "guide_present":
        row["guide_absence"]["day_count"] = 1
    elif fault == "ordinal_bool":
        row["guide_absence"]["open_count"] = False
    if fault is None:
        official.yosemite_refusal(row, payload, status, sources, reloaded, controls)
        assert row["guide_status"] == "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS" and controls == []
    else:
        with pytest.raises(core.E2E1VerificationError):
            official.yosemite_refusal(row, payload, status, sources, reloaded, controls)
