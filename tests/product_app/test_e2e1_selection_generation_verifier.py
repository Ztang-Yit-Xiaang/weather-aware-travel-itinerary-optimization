"""Zero-provider counterexamples for the independently checked delivery-order gate."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_e2e1_selection_generation as verifier  # noqa: E402
import verify_e2e1_vertical_slice as core  # noqa: E402


def _fixture(tmp_path, monkeypatch):
    # Synthetic unit evidence only; actual browser proof is a separate run.
    monkeypatch.setattr(core, "ROOT", tmp_path)
    (tmp_path / "fixture.js").write_text("synthetic unit source", encoding="utf-8")
    sources = {"fixture.js": hashlib.sha256(b"synthetic unit source").hexdigest()}
    session = dict(
        session_id="session_unit",
        trip_id="trip_unit",
        run_id="run_unit",
        revision=1,
        conversation_id="conversation_old",
        accepted_plan_id="plan_parent",
        draft=[],
        proposal=None,
        selected_day=2,
        selected_stop_id="stanford_university_main_quad",
        selected_segment_id=None,
        selected_candidate_id=None,
        selected_alternative_id=None,
    )
    current = {**session, "conversation_id": "conversation_new"}
    base = "http://127.0.0.1:8127/api/sessions/session_unit"
    turn = dict(
        turn_id="turn_unit",
        client_message_id="message_unit",
        user_message="What preferences do you remember?",
        assistant_message="none",
        interpretation={"state": "clarification_required"},
        context_revision=1,
        state="completed",
        provider="deterministic",
        model=None,
    )
    conversation = {key: current[key] for key in ("conversation_id", "session_id", "trip_id", "run_id")}
    before = {"status": 200, "body": {"session": current, "conversation": {**conversation, "turns": [turn]}}}
    renewed = {"status": 200, "body": {"session": current, "conversation": {**conversation, "turns": []}}}
    records = []

    def stamp(second):
        return f"2026-09-08T12:00:{second:02d}+00:00"

    def call(method, suffix, response, at, request=None):
        row = dict(
            method=method,
            url=base + suffix,
            request_body_utf8=json.dumps(request) if request else "",
            response_body_utf8=json.dumps(response),
            response_status=200,
            requested_at=stamp(at),
            dispatch_at=stamp(at),
            body_completed_at=stamp(at),
            application_json_read_at=stamp(at),
            held_at=None,
            released_at=None,
            release_count=0,
            delivery_settled_at=stamp(at),
        )
        records.append(
            {
                key: value
                for key, value in row.items()
                if key in ("method", "url", "request_body_utf8", "response_body_utf8")
            }
            | {"response_status_code": 200}
        )
        return row

    first = call("GET", "/conversation", {"session": session}, 4)
    first.update(requested_at=stamp(0), held_at=stamp(0), released_at=stamp(3), release_count=1, dispatch_at=stamp(3))
    request = {
        key: session[key]
        for key in (
            "selected_day",
            "selected_stop_id",
            "selected_segment_id",
            "selected_candidate_id",
            "selected_alternative_id",
        )
    }
    request["expected_revision"] = 0
    request["mutation_id"] = "mutation_" + "1" * 32
    receipt = dict(
        mutation_id=request["mutation_id"],
        action="selection",
        expected_revision=0,
        committed_revision=1,
        request_sha256=hashlib.sha256(
            json.dumps(
                {"action": "selection", "payload": request}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest(),
    )
    selection = call("POST", "/selection", {"session": session, "mutation_receipt": receipt}, 1, request)
    selection.update(
        body_completed_at=stamp(2),
        held_at=stamp(2),
        released_at=stamp(30),
        release_count=1,
        application_json_read_at=stamp(30),
        delivery_settled_at=stamp(30),
        abort_observed_at=stamp(21),
        native_json_completed_at=stamp(2),
    )
    held = {
        **selection,
        "released_at": None,
        "release_count": 0,
        "application_json_read_at": None,
        "delivery_settled_at": None,
        "abort_observed_at": None,
    }
    timed_out_selection = {**held, "abort_observed_at": stamp(21)}
    status = call(
        "GET",
        "/mutations/" + request["mutation_id"],
        dict(
            schema_version="product-mutation-status-v1",
            state="applied",
            mutation_id=request["mutation_id"],
            mutation_receipt=receipt,
            result={},
        ),
        24,
    )
    workspace = call(
        "GET",
        "",
        {
            "session": session,
            "workspace": {"accepted_plan_pointer": {"accepted_plan_id": session["accepted_plan_id"]}},
            "registry": {},
        },
        25,
    )
    deleted = call(
        "DELETE",
        "/conversation",
        {"deleted": True, "session": {**session, "conversation_id": None}},
        27,
        {"expected_revision": 1},
    )
    calls = [
        first,
        selection,
        status,
        workspace,
        deleted,
        call("GET", "/conversation", renewed["body"], 28),
        call("GET", "/conversation", before["body"], 29),
        call("GET", "/conversation", before["body"], 31),
    ]
    clicks = [
        dict(trusted=True, day="2" if identity == "day" else None, id=identity, at=stamp(at))
        for identity, at in (
            ("day", 1),
            ("open-copilot", 26),
            ("transcript-settings-button", 26),
            ("delete-current-conversation", 27),
            ("copilot-submit", 29),
        )
    ]
    clicks.append(dict(trusted=True, day=None, id="", action="check_saved_action", at=stamp(23)))
    final = dict(
        timing={"calls": calls, "clicks": clicks},
        user_messages=[turn["user_message"]],
        selected_day="2",
        lifecycle="Conversation restored",
        observed_at=stamp(32),
    )
    ack = dict(
        active_plan_id="plan_parent",
        active_plan_content_hash="plan_hash",
        rendered_map_plan_id="plan_parent",
        rendered_geometry_hash="geometry_hash",
        rendered_marker_ids=["marker"],
        preview_state="PARENT_RENDERED",
    )
    for revision in (0, 1):
        call(
            "POST",
            "/draft/impact-preview",
            dict(
                schema_version="product-draft-impact-preview-v1",
                session_id=session["session_id"],
                session_revision=revision,
                parent_plan_id="plan_parent",
                parent_plan_content_hash="plan_hash",
                certification_status="not_certified",
                is_certified=False,
                operations=[],
            ),
            0 if revision == 0 else 26,
            {"expected_revision": revision},
        )
    contract = "selection_timeout_receipt_recovery_then_conversation_generation_v2"
    trace = dict(initial=ack, final=ack, interleaving=contract)
    files = {
        "checkpoints.json": dict(
            selection_held={"timing": {"calls": [held]}},
            selection_timed_out=dict(
                timing={"calls": [deepcopy(first), deepcopy(timed_out_selection)]},
                observed_at=stamp(22),
                recovery_visible=True,
                recovery_check_enabled=True,
                lifecycle_state="awaiting_confirmation",
                recovery_text="The request did not finish in time.",
            ),
            selection_journal_settled_before_delete=dict(
                timing={
                    "calls": [deepcopy(first), deepcopy(timed_out_selection), deepcopy(status), deepcopy(workspace)]
                },
                observed_at=stamp(26),
                recovery_visible=False,
                recovery_check_enabled=False,
            ),
            new_conversation_restored={"observed_at": stamp(28)},
            new_conversation_message_visible={**final, "observed_at": stamp(29)},
            late_selection_consumed=final,
            final_observation=final,
        ),
        "runtime_trace.json": dict(
            interleaving=contract,
            before_release=before,
            after_release=before,
            visible_after_release=final,
            original_conversation_id=session["conversation_id"],
            new_conversation_id=current["conversation_id"],
            session_revision=1,
            message=turn["user_message"],
            map_initial=ack,
            map_final=ack,
            accepted_plan_id="plan_parent",
        ),
        "persisted_before_release.json": before,
        "persisted_after_release.json": before,
        "persisted_after_delete.json": renewed,
        "map_initial.json": ack,
        "map_final.json": ack,
        "source_identity_before.json": sources,
        "source_identity_after.json": sources,
    }
    turns = [
        {
            "input": {"message": turn["user_message"], "expected_revision": 1, "client_message_id": "message_unit"},
            "output": {"type": "turn.completed", "payload": {"session": current, "turn": turn}},
        }
    ]
    return files, trace, records, turns


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "visible_lost",
        "wrong_day",
        "same_conversation",
        "wrong_revision",
        "wrong_recovery_workspace",
        "missing_recovery_workspace",
        "unbound_timing",
        "late_response_not_held",
        "delete_before_recovery",
        "duplicate_release",
        "untrusted_click",
        "wrong_turn_owner",
        "wrong_map",
        "changed_source",
        "missing_source",
        "unexpected_accept",
        "missing_impact",
        "impact_wrong_revision",
        "impact_certified",
        "impact_has_draft",
        "impact_wrong_parent",
        "missing_timeout",
        "missing_abort",
        "abort_before_deadline",
        "native_json_not_read",
        "native_json_after_timeout",
        "missing_recovery_checkpoint",
        "timeout_not_visible",
        "timeout_wrong_message",
        "premature_check",
        "untrusted_check",
        "missing_check",
        "premature_delete",
        "missing_status",
        "missing_receipt",
        "missing_status_receipt",
        "wrong_mutation_id",
        "wrong_receipt_id",
        "wrong_receipt_hash",
        "wrong_receipt_action",
        "wrong_receipt_revision",
        "status_unseen",
        "wrong_status_result",
        "not_released",
        "json_not_consumed",
        "release_before_new_chat",
        "missing_post_release_read",
        "old_post_release_conversation",
        "old_contract",
        "missing_contract",
    ],
)
def test_independent_generation_gate_rejects_false_green(tmp_path, monkeypatch, fault):
    files, trace, records, turns = _fixture(tmp_path, monkeypatch)
    points = files["checkpoints.json"]
    final = points["late_selection_consumed"]
    calls = final["timing"]["calls"]
    selection = next(row for row in calls if row["method"] == "POST")
    status = next(row for row in calls if "/mutations/" in row["url"])
    workspace = next(row for row in calls if row["url"].endswith("session_unit"))
    deleted = next(row for row in calls if row["method"] == "DELETE")
    post_read = calls[-1]

    def replace_body(row, value):
        # Keep forged HTTP and passive observations consistent so semantics,
        # rather than just an unbound byte, must reject these counterexamples.
        old = row["response_body_utf8"]
        body = json.dumps(value)
        for container in [records, *[p["timing"]["calls"] for p in points.values() if "timing" in p]]:
            for item in container:
                if item["method"] == row["method"] and item["url"] == row["url"] and item["response_body_utf8"] == old:
                    item["response_body_utf8"] = body

    def remove_call(row):
        calls.remove(row)
        index = next(
            i
            for i, item in enumerate(records)
            if item["method"] == row["method"]
            and item["url"] == row["url"]
            and item["response_body_utf8"] == row["response_body_utf8"]
        )
        records.pop(index)

    if fault == "visible_lost":
        final["user_messages"] = []
    elif fault == "wrong_day":
        final["selected_day"] = "1"
    elif fault == "same_conversation":
        files["persisted_after_release.json"]["body"]["session"]["conversation_id"] = "conversation_old"
    elif fault == "wrong_revision":
        files["runtime_trace.json"]["session_revision"] = 2
    elif fault == "wrong_recovery_workspace":
        value = json.loads(workspace["response_body_utf8"])
        value["session"]["conversation_id"] = "foreign"
        replace_body(workspace, value)
    elif fault == "missing_recovery_workspace":
        remove_call(workspace)
    elif fault == "unbound_timing":
        records.pop(0)
    elif fault == "late_response_not_held":
        points["selection_held"]["timing"]["calls"][0]["application_json_read_at"] = selection["body_completed_at"]
    elif fault in {"delete_before_recovery", "premature_delete"}:
        for key in ("requested_at", "dispatch_at", "body_completed_at", "application_json_read_at"):
            deleted[key] = "2026-09-08T12:00:23+00:00"
    elif fault == "duplicate_release":
        selection["release_count"] = 2
    elif fault == "untrusted_click":
        final["timing"]["clicks"][0]["trusted"] = False
    elif fault == "wrong_turn_owner":
        turns[0] = deepcopy(turns[0])
        turns[0]["output"]["payload"]["session"]["conversation_id"] = "conversation_old"
    elif fault == "wrong_map":
        trace["final"] = {**trace["final"], "active_plan_id": "wrong_plan"}
    elif fault == "changed_source":
        files["source_identity_after.json"] = {"fixture.js": "0" * 64}
    elif fault == "missing_source":
        (tmp_path / "fixture.js").unlink()
    elif fault == "unexpected_accept":
        records.append({"method": "POST", "url": "http://127.0.0.1:8127/api/sessions/session_unit/accept"})
    elif fault == "missing_impact":
        records.pop()
    elif fault and fault.startswith("impact_"):
        row = records[-1]
        value = json.loads(row["response_body_utf8"])
        field, replacement = {
            "impact_wrong_revision": ("session_revision", 0),
            "impact_certified": ("is_certified", True),
            "impact_has_draft": ("operations", [{"type": "replace_nearby"}]),
            "impact_wrong_parent": ("parent_plan_id", "child_other"),
        }[fault]
        value[field] = replacement
        row["response_body_utf8"] = json.dumps(value)
    elif fault == "missing_timeout":
        points.pop("selection_timed_out")
    elif fault == "abort_before_deadline":
        selection["abort_observed_at"] = "2026-09-08T12:00:10+00:00"
        for name in ("selection_timed_out", "selection_journal_settled_before_delete"):
            points[name]["timing"]["calls"][1]["abort_observed_at"] = selection["abort_observed_at"]
    elif fault == "missing_abort":
        selection["abort_observed_at"] = None
        for name in ("selection_timed_out", "selection_journal_settled_before_delete"):
            points[name]["timing"]["calls"][1]["abort_observed_at"] = None
    elif fault in {"native_json_not_read", "native_json_after_timeout"}:
        value = None if fault == "native_json_not_read" else "2026-09-08T12:00:23+00:00"
        selection["native_json_completed_at"] = value
        for name in ("selection_held", "selection_timed_out", "selection_journal_settled_before_delete"):
            for row in points[name]["timing"]["calls"]:
                if row["method"] == "POST":
                    row["native_json_completed_at"] = value
    elif fault == "missing_recovery_checkpoint":
        points.pop("selection_journal_settled_before_delete")
    elif fault == "timeout_not_visible":
        points["selection_timed_out"]["recovery_visible"] = False
    elif fault == "timeout_wrong_message":
        points["selection_timed_out"]["recovery_text"] = "Checking"
    elif fault in {"premature_check", "untrusted_check", "missing_check"}:
        click = next(row for row in final["timing"]["clicks"] if row.get("action") == "check_saved_action")
        if fault == "premature_check":
            click["at"] = "2026-09-08T12:00:20+00:00"
        elif fault == "untrusted_check":
            click["trusted"] = False
        else:
            final["timing"]["clicks"].remove(click)
    elif fault == "missing_status":
        remove_call(status)
    elif fault == "missing_receipt":
        value = json.loads(selection["response_body_utf8"])
        value.pop("mutation_receipt")
        replace_body(selection, value)
    elif fault in {"missing_status_receipt", "wrong_mutation_id", "status_unseen", "wrong_status_result"}:
        value = json.loads(status["response_body_utf8"])
        if fault == "missing_status_receipt":
            value.pop("mutation_receipt")
        elif fault == "wrong_mutation_id":
            value["mutation_id"] = "mutation_" + "2" * 32
        elif fault == "status_unseen":
            value["state"] = "unseen"
        else:
            value["result"] = {"unbound": "result"}
        replace_body(status, value)
    elif fault in {"wrong_receipt_id", "wrong_receipt_hash", "wrong_receipt_action", "wrong_receipt_revision"}:
        for row in (selection, status):
            value = json.loads(row["response_body_utf8"])
            key, replacement = {
                "wrong_receipt_id": ("mutation_id", "mutation_" + "2" * 32),
                "wrong_receipt_hash": ("request_sha256", "0" * 64),
                "wrong_receipt_action": ("action", "undo"),
                "wrong_receipt_revision": ("committed_revision", 2),
            }[fault]
            value["mutation_receipt"][key] = replacement
            replace_body(row, value)
    elif fault == "not_released":
        selection["release_count"] = 0
    elif fault == "json_not_consumed":
        selection["application_json_read_at"] = None
    elif fault == "release_before_new_chat":
        selection["released_at"] = "2026-09-08T12:00:28+00:00"
    elif fault == "missing_post_release_read":
        remove_call(post_read)
    elif fault == "old_post_release_conversation":
        value = json.loads(post_read["response_body_utf8"])
        value["session"]["conversation_id"] = "conversation_old"
        replace_body(post_read, value)
    elif fault == "old_contract":
        trace["interleaving"] = files["runtime_trace.json"]["interleaving"] = "original_concurrent_delete"
    elif fault == "missing_contract":
        trace.pop("interleaving")
        files["runtime_trace.json"].pop("interleaving")
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    if fault:
        with pytest.raises(core.E2E1VerificationError):
            verifier.verify_selection_generation(tmp_path, trace, records, turns)
    else:
        assert verifier.verify_selection_generation(tmp_path, trace, records, turns) == (
            "before",
            "before_late_selection",
            "after_late_selection",
        )
