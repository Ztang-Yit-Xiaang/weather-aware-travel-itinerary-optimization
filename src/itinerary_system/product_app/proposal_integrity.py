"""Integrity hashes and persisted-timestamp certificate replay for registered proposals."""

from __future__ import annotations

import hashlib
import hmac
import json
from copy import deepcopy
from typing import Any

from ..research_artifacts import stable_content_hash
from .proposal_evidence import (  # noqa: F401  (re-exported: callers import these from here)
    ALL_ROLE_VALUES,
    EVALUATED_STOP_ROLES,
    _accounting_evidence_without_identity,
    _attach_role_proposal_evidence,
    _attach_time_window_proposal_evidence,
    _canonical_duration_record,
    _canonical_time_window_record,
    _clock_minutes,
    _copilot_name_aliases,
    _copilot_plan_place,
    _expected_role_constraint_warning_codes,
    _expected_role_owner_strength,
    _first_plan_field,
    _plan_clock_minute,
    _plan_opening_window,
    _role_changes_match_states,
    _role_only_selected_stop_change,
    _role_states_match_plan,
    _time_window_changes_match_traces,
    _time_window_traces_match_plan,
    _valid_clock,
    _valid_clock_minute_number,
    _valid_duration_change,
    _valid_duration_cost_policy,
    _valid_duration_minutes,
    _valid_finite_number,
    _valid_nonnegative_finite,
    _valid_role_change,
    _valid_role_cost_policy,
    _valid_time_window_change,
    _valid_time_window_cost_policy,
    _valid_time_window_route_evidence,
    _valid_time_window_schedule_accounting,
    _valid_time_window_trace,
)
from .workspace import WorkspaceError


def _draft_content_hash(operations: list[Any]) -> str:
    records = []
    for operation in operations:
        raw = operation.as_dict() if hasattr(operation, "as_dict") else dict(operation)
        records.append(
            {
                "operation_id": str(raw.get("operation_id") or ""),
                "type": str(raw.get("type") or ""),
                "target": str(raw.get("target") or ""),
                "parameters": dict(raw.get("parameters") or {}),
                "source": str(raw.get("source") or ""),
                "evidence_refs": list(raw.get("evidence_refs") or ()),
            }
        )
    return stable_content_hash({"operations": records})


def _attach_role_proposal_integrity(
    proposal: dict[str, Any],
    mutation_token: str | None,
) -> None:
    if not isinstance(mutation_token, str) or not mutation_token:
        raise WorkspaceError("invalid_session_token", 403)
    payload = deepcopy(proposal)
    payload.pop("role_proposal_integrity", None)
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    proposal["role_proposal_integrity"] = {
        "schema_version": "evaluated-role-proposal-integrity-v1",
        "algorithm": "hmac-sha256-session-token-v1",
        "digest": hmac.new(
            mutation_token.encode("utf-8"),
            encoded,
            hashlib.sha256,
        ).hexdigest(),
    }


def _verify_role_proposal_integrity(
    proposal: dict[str, Any],
    mutation_token: str | None,
) -> None:
    integrity = proposal.get("role_proposal_integrity")
    if (
        not isinstance(mutation_token, str)
        or not mutation_token
        or not isinstance(integrity, dict)
        or set(integrity) != {"schema_version", "algorithm", "digest"}
        or integrity.get("schema_version") != "evaluated-role-proposal-integrity-v1"
        or integrity.get("algorithm") != "hmac-sha256-session-token-v1"
        or not isinstance(integrity.get("digest"), str)
    ):
        raise WorkspaceError("draft_role_proposal_invalid", 409)
    payload = deepcopy(proposal)
    payload.pop("role_proposal_integrity", None)
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    expected = hmac.new(
        mutation_token.encode("utf-8"),
        encoded,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(integrity["digest"], expected):
        raise WorkspaceError("draft_role_proposal_invalid", 409)


def _replay_direct_certificate_with_persisted_timestamp(
    certificate: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Accept the inspected certificate only after exact independent replay."""
    evidence = proposal.get("certificate_schedule_evidence")
    stored = (
        evidence.get("certificate_record") if isinstance(evidence, dict) else proposal.get("evaluation_certificate")
    )
    if not isinstance(stored, dict) or not isinstance(stored.get("evaluated_at"), str) or not stored["evaluated_at"]:
        raise WorkspaceError("acceptance_proposal_invalid", 409)
    stored_hash = stored.get("content_hash")
    expected_hashes = [
        stored_hash,
        proposal.get("certificate_content_hash"),
        (proposal.get("certificate_identity") or {}).get("content_hash"),
    ]
    if isinstance(evidence, dict):
        expected_hashes.extend(
            (
                evidence.get("certificate_content_hash"),
                (proposal.get("schedule_impact_identity") or {}).get("certificate_content_hash"),
            )
        )
        payload = {key: value for key, value in evidence.items() if key != "content_hash"}
        if stable_content_hash(payload) != evidence.get("content_hash"):
            raise WorkspaceError("acceptance_proposal_invalid", 409)
    stored_payload = {key: value for key, value in stored.items() if key != "content_hash"}
    if (
        any(not isinstance(value, str) or not value for value in expected_hashes)
        or len(set(expected_hashes)) != 1
        or stable_content_hash(stored_payload) != stored_hash
    ):
        raise WorkspaceError("acceptance_proposal_invalid", 409)
    replayed = json.loads(json.dumps(certificate, allow_nan=False))
    replayed["evaluated_at"] = stored["evaluated_at"]
    replayed["content_hash"] = stable_content_hash(
        {key: value for key, value in replayed.items() if key != "content_hash"}
    )
    if replayed != stored:
        raise WorkspaceError("acceptance_proposal_invalid", 409)
    return replayed


def _replay_role_certificate_with_persisted_timestamp(
    certificate: dict[str, Any],
    existing_proposal: dict[str, Any],
) -> dict[str, Any]:
    """Recreate the exact certificate using its persisted evaluation timestamp."""

    evidence = existing_proposal.get("certificate_role_evidence") or {}
    stored = evidence.get("certificate_record")
    if not isinstance(stored, dict):
        raise WorkspaceError("draft_role_proposal_invalid", 409)
    stored_payload = dict(stored)
    stored_hash = stored_payload.pop("content_hash", None)
    outer_payload = dict(evidence)
    outer_hash = outer_payload.pop("content_hash", None)
    certificate_hashes = {
        existing_proposal.get("certificate_content_hash"),
        (existing_proposal.get("certificate_identity") or {}).get("content_hash"),
        evidence.get("certificate_content_hash"),
        (existing_proposal.get("role_impact_identity") or {}).get("certificate_content_hash"),
        stored_hash,
    }
    if (
        stable_content_hash(stored_payload) != stored_hash
        or stable_content_hash(outer_payload) != outer_hash
        or len(certificate_hashes) != 1
        or not isinstance(stored.get("evaluated_at"), str)
        or not stored["evaluated_at"]
    ):
        raise WorkspaceError("draft_role_proposal_invalid", 409)
    replayed = json.loads(json.dumps(certificate, allow_nan=False))
    replayed["evaluated_at"] = stored["evaluated_at"]
    replay_payload = dict(replayed)
    replay_payload.pop("content_hash", None)
    replayed["content_hash"] = stable_content_hash(replay_payload)
    if replayed != stored:
        raise WorkspaceError("draft_role_proposal_invalid", 409)
    return replayed
