"""Counterexamples for the independent real-control evidence verifier."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "fault", [None, "old_session", "future_workspace", "foreign_owner", "newer_workspace", "missing_action"]
)
def test_prior_selection_session_and_workspace_are_separate_real_responses(fault):
    import json

    import verify_e2e1_capability_controls as verifier

    old = {"session_id": "s", "accepted_plan_id": "a", "revision": 1}
    current = {**old, "revision": 2}
    workspace = {
        "geography": {
            "plans": [
                {"plan_id": "a", "content_hash": "hash", "stops": {"features": []}, "validated_legs": {"features": []}}
            ]
        },
        "alternatives": [],
        "draft_capabilities": {"candidate_choices": []},
    }
    row = {
        "session_before": current,
        "workspace_before": verifier.selection_workspace_projection(workspace),
        "phase": "new_selection",
    }
    records = [
        {"phase": "create", "response_body_utf8": json.dumps({"session": old, "workspace": workspace})},
        {"phase": "prior_selection", "response_body_utf8": json.dumps({"session": current})},
        {"phase": "new_selection", "response_body_utf8": "{}"},
    ]
    if fault == "old_session":
        row["session_before"] = old
    elif fault == "future_workspace":
        records.append(records.pop(0))
    elif fault == "foreign_owner":
        records[0]["response_body_utf8"] = json.dumps(
            {"session": {**old, "session_id": "foreign"}, "workspace": workspace}
        )
    elif fault == "newer_workspace":
        records.insert(
            2, {"phase": "later_workspace", "response_body_utf8": json.dumps({"session": current, "workspace": {}})}
        )
    elif fault == "missing_action":
        records.pop()
    if fault:
        with pytest.raises(verifier.core.E2E1VerificationError):
            verifier.selection_prior_sources(row, records)
    else:
        verifier.selection_prior_sources(row, records)


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_e2e1_capability_controls as controls  # noqa: E402
import verify_e2e1_vertical_slice as core  # noqa: E402
from e2e1_source_universe import deterministic_source_inputs  # noqa: E402


def test_control_mode_binds_implementation_inventory_and_independent_verifier():
    inputs = deterministic_source_inputs("tests/product_app/browser/test_capability_controls_live.py")
    assert {
        "scripts/verify_e2e1_capability_controls.py",
        "scripts/verify_e2e1_self_managed.py",
        "scripts/e2e1_interaction_coverage.py",
        "configs/e2e1_interaction_coverage.json",
    } <= set(inputs)
    assert len(inputs) == len(set(inputs))
    assert all((core.ROOT / path).is_file() for path in inputs)


@pytest.mark.parametrize(
    "operation,parameters,expected",
    [
        ("set_stop_duration", {"duration": {"mode": "range"}}, "range"),
        ("set_stop_role", {"role": "lodging"}, "lodging"),
        ("set_stop_commitment", {"strength": "prefer_keep"}, "prefer_keep"),
        ("set_attribute_constraint", {"attribute": "day"}, "attribute:day"),
        ("report_route_issue", {"issue_type": "wrong_geometry"}, "wrong_geometry"),
    ],
)
def test_variant_is_derived_from_actual_submitted_parameters(operation, parameters, expected):
    assert controls.variant({"type": operation, "parameters": parameters}) == expected


def _disabled_fixture():
    caps = {
        "typed_edit_capabilities": {
            "operations": {
                "set_stop_day": {"enabled": False},
                "set_stop_commitment": {"enabled": True, "protected_strengths": []},
                "set_attribute_constraint": {"enabled": True, "protected_strengths": []},
            }
        }
    }
    rows = [
        {
            "operation": "set_stop_day",
            "variant": "disabled",
            "context": "original",
            "visible": True,
            "disabled": True,
            "forced_interaction": False,
            "draft_request_delta": 0,
            "label": "Unavailable",
        }
    ]
    inventory = [
        {"operation": "set_stop_day", "controls": [{"disabled": True, "visible": True, "label": "Unavailable"}]}
    ]
    return rows, caps, inventory


def test_disabled_action_requires_actual_disabled_visible_dom():
    rows, caps, inventory = _disabled_fixture()
    controls._disabled(rows, caps, inventory, "original")
    inventory[0]["controls"][0]["disabled"] = False
    with pytest.raises(core.E2E1VerificationError, match="disabled_dom_unbound"):
        controls._disabled(rows, caps, inventory, "original")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "hidden", "forced", "mutated"])
def test_disabled_claims_cannot_hide_missing_or_active_controls(fault):
    rows, caps, inventory = _disabled_fixture()
    if fault == "missing":
        rows.clear()
    elif fault == "duplicate":
        rows += deepcopy(rows)
    elif fault == "hidden":
        inventory[0]["controls"][0]["visible"] = False
    elif fault == "forced":
        rows[0]["forced_interaction"] = True
    else:
        rows[0]["draft_request_delta"] = 1
    with pytest.raises(core.E2E1VerificationError):
        controls._disabled(rows, caps, inventory, "original")


def test_missing_control_bundle_rejects_stably(tmp_path):
    with pytest.raises(core.E2E1VerificationError, match="e2e1_controls_evidence_malformed"):
        controls.verify(tmp_path, "http://127.0.0.1:8127")


@pytest.mark.parametrize("first", ["duration", "replacement"])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "exact",
        "advertised_evaluated",
        "unadvertised",
        "reversed",
        "hidden",
        "enabled",
        "input_mismatch",
        "missing_second",
        "second_post",
    ],
)
def test_cross_family_negative_requires_actual_unsupported_mode_and_disabled_input(first, fault):
    duration = {
        "type": "set_stop_duration",
        "target": "griffith_observatory",
        "parameters": {
            "duration": {"mode": "range", "preferred_minutes": None, "minimum_minutes": 45, "maximum_minutes": 90}
        },
    }
    replacement = {
        "type": "replace_nearby",
        "target": "bixby_creek_bridge_viewpoint",
        "parameters": {"candidate_id": "pfeiffer_big_sur_state_park"},
    }
    operations = [duration, replacement] if first == "duration" else [replacement, duration]
    control = {
        "id": "draft-replace" if first == "duration" else None,
        "operation": None if first == "duration" else "set_stop_duration",
        "path": "/app/itinerary",
        "visible": True,
        "disabled": True,
        "fields": None
        if first == "duration"
        else {"duration_mode": "range", "duration-minimum": "45", "duration-maximum": "90"},
    }
    row = {
        "first": first,
        "first_operation": operations[0],
        "second_operation": operations[1],
        "second_control": {"control": control},
        "selected_candidate_id": "pfeiffer_big_sur_state_park",
        "assertions_passed": True,
        "second_operation_disabled": True,
        "second_stage_request_delta": 0,
    }
    typed = {
        "operations": {"set_stop_duration": {"draft_only_modes": ["range"], "supported_evaluated_modes": ["exact"]}}
    }
    if fault == "exact":
        duration["parameters"]["duration"]["mode"] = "exact"
    elif fault == "advertised_evaluated":
        typed["operations"]["set_stop_duration"]["supported_evaluated_modes"].append("range")
    elif fault == "unadvertised":
        typed["operations"]["set_stop_duration"]["draft_only_modes"].clear()
    elif fault == "reversed":
        row["first_operation"], row["second_operation"] = row["second_operation"], row["first_operation"]
    elif fault in {"hidden", "enabled"}:
        control["visible" if fault == "hidden" else "disabled"] = False
    elif fault == "input_mismatch":
        if first == "duration":
            row["selected_candidate_id"] = "point_lobos_state_natural_reserve"
        else:
            control["fields"]["duration-minimum"] = "60"
    elif fault == "missing_second":
        row["second_operation"] = {}
    elif fault == "second_post":
        row["second_stage_request_delta"] = 1
    if fault:
        with pytest.raises((core.E2E1VerificationError, KeyError)):
            controls.cross_family_negative(row, typed)
    else:
        assert controls.cross_family_negative(row, typed) == "range"


@pytest.mark.parametrize("context", ["original", "accepted_child"])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wrong_kind",
        "foreign_target",
        "duplicate_stage",
        "missing_undo",
        "unmatched_undo",
        "unrestored_draft",
        "foreign_owner",
        "retry_revision_mismatch",
        "bad_nonce",
        "changed_map",
        "reused_mutation_id",
    ],
)
def test_draft_impact_recovery_addition_requires_exact_restored_operation(context, fault):
    import hashlib
    import json

    parent_id = "original-parent" if context == "original" else "accepted-child"
    parent = {
        "active_plan_id": parent_id,
        "active_plan_content_hash": "parent-hash",
        "rendered_map_plan_id": parent_id,
        "rendered_geometry_hash": "geometry",
        "rendered_marker_ids": ["stop"],
    }
    owner = {"session_id": "session", "run_id": "run", "trip_id": "trip", "accepted_plan_id": parent_id}
    expected = {"type": "set_stop_role", "target": "griffith_observatory", "parameters": {"role": "scenic_stop"}}
    operation = {**deepcopy(expected), "source": "map", "operation_id": "operation", "evidence_refs": []}
    stage = {"operation": operation, "session": {**owner, "revision": 18, "draft": [operation]}}
    undone = {"undone": deepcopy(operation), "session": {**owner, "revision": 19, "draft": []}}
    phase = "general_retry_draft_impact_94"
    value = {
        "context": context,
        "phase": "fault_draft_impact",
        "expected": deepcopy(expected),
        "stage": stage,
        "retry_phase": phase,
        "undo_phase": "cleanup_draft_impact",
        "undo": undone,
        "parent": parent,
        "map_after_undo": deepcopy(parent),
        "assertions_passed": True,
    }
    stage_request = {
        **deepcopy(expected),
        "source": "map",
        "expected_revision": 17,
        "mutation_id": "mutation_" + "a" * 32,
    }
    undo_request = {"expected_revision": 18, "mutation_id": "mutation_" + "b" * 32}
    if fault == "wrong_kind":
        value["expected"].update(type="keep_stop", parameters={})
        operation.update(type="keep_stop", parameters={})
        stage_request.update(type="keep_stop", parameters={})
    elif fault == "foreign_target":
        value["expected"]["target"] = operation["target"] = stage_request["target"] = "stearns_wharf"
    elif fault == "unrestored_draft":
        undone["session"]["draft"] = [deepcopy(operation)]
    elif fault == "foreign_owner":
        for payload in (stage, undone):
            payload["session"]["run_id"] = "foreign-run"
    elif fault == "bad_nonce":
        stage_request["mutation_id"] = "invalid-nonce"
    elif fault == "reused_mutation_id":
        undo_request["mutation_id"] = stage_request["mutation_id"]
    elif fault == "changed_map":
        value["map_after_undo"]["rendered_geometry_hash"] = "changed"

    def wire(action, request, result, wire_phase):
        result["mutation_receipt"] = {
            "action": action,
            "mutation_id": request["mutation_id"],
            "expected_revision": request["expected_revision"],
            "committed_revision": result["session"]["revision"],
            "request_sha256": hashlib.sha256(
                json.dumps(
                    {"action": action, "payload": request},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        }
        request_body, response_body = json.dumps(request), json.dumps(result)
        return {
            "method": "POST",
            "phase": wire_phase,
            "url": "http://127.0.0.1:8127/api/sessions/session/draft/" + action,
            "response_status_code": 200,
            "request_body_utf8": request_body,
            "response_body_utf8": response_body,
            "request_body_sha256": hashlib.sha256(request_body.encode()).hexdigest(),
            "response_body_sha256": hashlib.sha256(response_body.encode()).hexdigest(),
        }

    records = [
        wire("operations", stage_request, stage, value["phase"]),
        wire("undo", undo_request, undone, value["undo_phase"]),
    ]
    retry_session = deepcopy(stage["session"])
    if fault == "retry_revision_mismatch":
        retry_session["revision"] += 1
    journeys = [
        {
            "binding_id": "retry_draft_impact",
            "context": context,
            "phase": phase,
            "semantic": {"schema_version": "control-draft-impact-recovery-v1"},
            "session_before": retry_session,
            "session_after": deepcopy(retry_session),
        }
    ]
    if fault == "duplicate_stage":
        records.insert(1, deepcopy(records[0]))
    elif fault == "missing_undo":
        records.pop()
    elif fault == "unmatched_undo":
        foreign = deepcopy(undone)
        foreign["undone"]["operation_id"] = "another-operation"
        records[-1] = wire("undo", undo_request, foreign, value["undo_phase"])
    if fault:
        reason = {
            "wrong_kind": "recovery_operation_scope_invalid",
            "foreign_target": "recovery_operation_scope_invalid",
            "duplicate_stage": "recovery_stage_or_undo_unbound",
            "missing_undo": "recovery_stage_or_undo_unbound",
            "unmatched_undo": "recovery_mutation_envelope_unbound",
            "unrestored_draft": "recovery_operation_or_owner_changed",
            "foreign_owner": "recovery_operation_or_owner_changed",
            "retry_revision_mismatch": "recovery_retry_session_unbound",
            "bad_nonce": "recovery_mutation_envelope_unbound",
            "changed_map": "accepted_map_changed",
            "reused_mutation_id": "recovery_mutation_id_reused",
        }[fault]
        with pytest.raises(core.E2E1VerificationError, match=reason):
            controls.draft_impact_recovery(value, records, parent, context, owner, journeys)
    else:
        assert controls.draft_impact_recovery(value, records, parent, context, owner, journeys) == 1
        for phase_fault in (
            "missing_retry_phase",
            "wrong_retry_phase",
            "retry_aliases_cleanup",
            "wrong_cleanup",
            "phases_aliased",
        ):
            forged, supplied = deepcopy(value), deepcopy(records)
            if phase_fault == "missing_retry_phase":
                del forged["retry_phase"]
            elif phase_fault == "wrong_retry_phase":
                forged["retry_phase"] = "general_retry_draft_impact_999"
            elif phase_fault == "retry_aliases_cleanup":
                forged["retry_phase"] = forged["undo_phase"]
            else:
                forged["undo_phase"] = phase if phase_fault == "phases_aliased" else "cleanup_other"
                supplied[-1]["phase"] = forged["undo_phase"]
            with pytest.raises(core.E2E1VerificationError, match="^e2e1_controls_recovery_retry_session_unbound$"):
                controls.draft_impact_recovery(forged, supplied, parent, context, owner, journeys)


def test_stale_workspace_fault_waits_for_complete_wire_before_snapshot(tmp_path):
    import ast
    import hashlib
    import json
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import e2e1_runtime_gate_coverage as gates
    from test_e2e1_runtime_gate_coverage import domain_delivery_fault, domain_http, domain_receipts

    source = core.ROOT / "tests/product_app/browser/test_capability_controls_live.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    helper = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "save_fault")
    stale_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "save_fault"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "stale_workspace"
    )
    helper_code = compile(ast.Module(body=[helper], type_ignores=[]), str(source), "exec")
    call_code = compile(ast.Expression(body=stale_call), str(source), "eval")
    phase = "fault_stale_workspace_read"
    primary = domain_http("/api/sessions/session", {"session": {"revision": 5}}, phase=phase)
    primary["page_role"] = "primary"
    secondary = domain_http(
        "/api/sessions/session/selection", {"session": {"revision": 5}}, request={"day": 2}, method="POST", phase=phase
    )
    secondary["page_role"] = "secondary"
    call = domain_delivery_fault(primary, [])["call"]

    for mode in (
        "evaluate",
        "wait",
        "missing",
        "request_body",
        "response_body",
        "url",
        "method",
        "status",
        "phase",
        "owner",
    ):
        directory = tmp_path / mode
        directory.mkdir()
        (directory / "secondary.json").write_text(json.dumps(secondary), encoding="utf-8")
        http = [
            {
                "file": "secondary.json",
                "phase": phase,
                "method": secondary["method"],
                "url": secondary["url"],
                "status": secondary["response_status_code"],
            }
        ]
        milliseconds, pumped = [0], [False]
        candidate = deepcopy(primary)
        if mode in {"request_body", "response_body"}:
            side = mode.removesuffix("_body")
            candidate[side + "_body_utf8"] = json.dumps({"different": True})
            digest = hashlib.sha256(candidate[side + "_body_utf8"].encode()).hexdigest()
            candidate[side + "_body_sha256"] = candidate[side + "_original_body_sha256"] = digest
        elif mode == "url":
            candidate["url"] += "?different=1"
        elif mode == "method":
            candidate["method"] = "POST"
        elif mode == "status":
            candidate["response_status_code"] = 503
        elif mode == "phase":
            candidate["phase"] = "later_recovery"
        elif mode == "owner":
            candidate["page_role"] = "secondary"

        def pump(*, pumped=pumped, mode=mode, directory=directory, candidate=candidate, http=http):
            if not pumped[0] and mode != "missing":
                pumped[0] = True
                (directory / "primary.json").write_text(json.dumps(candidate), encoding="utf-8")
                http.append(
                    {
                        "file": "primary.json",
                        "phase": candidate["phase"],
                        "method": candidate["method"],
                        "url": candidate["url"],
                        "status": candidate["response_status_code"],
                    }
                )

        def evaluate(expression, *, mode=mode, pump=pump):
            assert expression == "window.__conditionalDelivery.calls"
            if mode != "wait":
                pump()
            return [deepcopy(call)]

        def wait_for_timeout(amount, *, milliseconds=milliseconds, pump=pump):
            assert amount == 25
            milliseconds[0] += amount
            if milliseconds[0] > 5025:
                raise RuntimeError("save_fault exceeded its bounded completion wait")
            pump()

        namespace = {
            "page": SimpleNamespace(evaluate=evaluate, wait_for_timeout=wait_for_timeout),
            "time": SimpleNamespace(monotonic=lambda milliseconds=milliseconds: milliseconds[0] / 1000),
            "json": json,
            "datetime": datetime,
            "UTC": UTC,
            "evidence": directory,
            "plan_context": "original",
            "phase": phase,
            "http": http,
            "start": 0,
            "client_session": {"session_id": "session", "revision": 4},
            "selected": SimpleNamespace(
                value=SimpleNamespace(json=lambda: json.loads(secondary["response_body_utf8"]))
            ),
            "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
        }
        exec(helper_code, namespace)
        if mode not in {"evaluate", "wait"}:
            with pytest.raises(AssertionError):
                eval(call_code, namespace)
            assert 5000 <= milliseconds[0] <= 5025
            assert not (directory / "fault_stale_workspace.json").exists()
            continue

        name = eval(call_code, namespace)
        fault = json.loads((directory / name).read_text(encoding="utf-8"))
        assert fault["http_files"] == ["secondary.json", "primary.json"], (
            "fault inventory omitted the completed primary GET"
        )
        assert milliseconds[0] == (25 if mode == "wait" else 0)
        receipts, prefix = domain_receipts(
            directory / "consumer", {"secondary.json": secondary, "primary.json": primary, name: fault}
        )
        assert (
            gates.delivery_fault(
                fault,
                {"context": "original"},
                receipts,
                prefix,
                method="GET",
                path=call["path"],
                boundary="before_body",
            )
            == call
        )
