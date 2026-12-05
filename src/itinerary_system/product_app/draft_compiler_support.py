"""Record, artifact and verification helpers shared by the draft compiler and its mixins."""

from __future__ import annotations

import math
import re
from ast import literal_eval
from typing import Any

from ..evaluation import PlanEvaluator
from ..plans.diff import PlanDiffBuilder
from ..research_artifacts import PlanArtifactV2, stable_content_hash
from ..routing import RouteMatrix, RouteMatrixCell
from .workspace import WorkspaceError


def _endpoint_roles(plan: dict[str, Any]) -> dict[str, str]:
    result = {}
    for stop in plan.get("selected_stops", ()):
        role = stop.get("itinerary_role")
        if role in {"origin", "destination"}:
            if role in result:
                raise WorkspaceError("trip_endpoint_conflict", 409)
            result[role] = _stop_id(stop)
    return result


def _operation_record(operation: Any) -> dict[str, Any]:
    if hasattr(operation, "as_dict"):
        raw = operation.as_dict()
    elif isinstance(operation, dict):
        raw = operation
    else:
        raise WorkspaceError("draft_operation_invalid", 409)
    parameters = raw.get("parameters")
    if not isinstance(parameters, dict):
        raise WorkspaceError("draft_operation_invalid", 409)
    return {
        "operation_id": str(raw.get("operation_id") or ""),
        "type": str(raw.get("type") or ""),
        "target": str(raw.get("target") or ""),
        "parameters": dict(parameters),
        "source": str(raw.get("source") or ""),
        "evidence_refs": list(raw.get("evidence_refs") or ()),
    }


def _candidate_parameter(parameters: dict[str, Any]) -> str:
    candidate_id = str(parameters.get("candidate_id") or "").strip()
    if not candidate_id:
        raise WorkspaceError("draft_candidate_required", 409)
    return candidate_id


def _stop_id(record: dict[str, Any]) -> str:
    return str(record.get("stop_id") or record.get("poi_id") or "").strip()


def _plan_stop_ids(plan: dict[str, Any]) -> set[str]:
    return {_stop_id(row) for row in plan.get("selected_stops") or [] if _stop_id(row)}


def _valid_day(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 21


def _finite_unit_interval(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def _plan_artifact(record: dict[str, Any]) -> PlanArtifactV2:
    plan = PlanArtifactV2(
        plan_id=str(record.get("plan_id") or ""),
        parent_plan_id=record.get("parent_plan_id"),
        source_run_id=str(record.get("source_run_id") or ""),
        planning_request_id=str(record.get("planning_request_id") or ""),
        catalog_snapshot_id=str(record.get("catalog_snapshot_id") or ""),
        context_snapshot_id=str(record.get("context_snapshot_id") or ""),
        selected_stops=tuple(dict(row) for row in record.get("selected_stops") or ()),
        day_assignments={str(key): int(value) for key, value in (record.get("day_assignments") or {}).items()},
        sequence=tuple(str(value) for value in record.get("sequence") or ()),
        lodging_assignments={str(key): str(value) for key, value in (record.get("lodging_assignments") or {}).items()},
        ordered_days=tuple(dict(row) for row in record.get("ordered_days") or ()),
        route_ids_by_day={int(key): str(value) for key, value in (record.get("route_ids_by_day") or {}).items()},
        owned_constraints=tuple(dict(row) for row in record.get("owned_constraints") or ()),
        modeled_metrics=dict(record.get("modeled_metrics") or {}),
        context_exposure_components=dict(record.get("context_exposure_components") or {}),
        change_components=dict(record.get("change_components") or {}),
        certificate_id=record.get("certificate_id"),
        created_at=str(record.get("created_at") or ""),
    )
    if plan.content_hash != record.get("content_hash"):
        raise WorkspaceError("draft_parent_hash_mismatch", 409)
    return plan


def _route_matrix(record: dict[str, Any]) -> RouteMatrix:
    cells: dict[tuple[str, str], RouteMatrixCell] = {}
    for raw_cell in record.get("cells") or ():
        cell_record = dict(raw_cell)
        cell_record["geometry"] = tuple(tuple(point) for point in cell_record.get("geometry") or ())
        cell = RouteMatrixCell(**cell_record)
        cells[(cell.origin_id, cell.destination_id)] = cell
    return RouteMatrix(
        matrix_id=str(record.get("matrix_id") or ""),
        context_snapshot_id=str(record.get("context_snapshot_id") or ""),
        entity_ids=tuple(str(value) for value in record.get("entity_ids") or ()),
        cells=cells,
        source_bundle_id=str(record.get("source_bundle_id") or ""),
        source_content_sha256=str(record.get("source_content_sha256") or ""),
    )


def _unevaluated_outcome(
    trace: dict[str, Any],
    matrix: dict[str, Any],
) -> tuple[str, str, tuple[dict[str, Any], ...]]:
    """Project the existing planner failure trace without inventing evaluation."""
    failures = tuple(str(value) for value in trace.get("failure_reasons") or ())
    missing = []
    for failure in failures:
        match = re.fullmatch(r"RouteMatrixCellMissing:missing route matrix cell: (.+) -> (.+)", failure)
        if match:
            try:
                origin, destination = (literal_eval(value) for value in match.groups())
            except (ValueError, SyntaxError):
                continue
            if not isinstance(origin, str) or not isinstance(destination, str):
                continue
            missing.append(
                {
                    "code": "missing_route_matrix_cell",
                    "origin_id": origin,
                    "destination_id": destination,
                    "matrix_id": matrix.get("matrix_id"),
                    "context_snapshot_id": matrix.get("context_snapshot_id"),
                    "corrective_action": "Provide road-validated evidence for this directed leg, then preview again.",
                }
            )
    if missing:
        return "blocked", "blocked_missing_route_evidence", tuple(missing)
    if any(value.startswith(("RouteMatrixMissing:", "RouteMatrixNotPublicationEligible:")) for value in failures):
        state, reason, action = (
            "blocked",
            "blocked_invalid_route_evidence",
            "Provide a complete road-validated route matrix, then preview again.",
        )
    elif any(value.startswith("TimeoutError:") for value in failures):
        state, reason, action = (
            "failed",
            "repair_execution_timed_out",
            "Retry the preview after resolving the local execution time limit.",
        )
    elif any(re.match(r"[A-Za-z_][A-Za-z_0-9]*(?:Error|Exception):", value) for value in failures):
        state, reason, action = (
            "failed",
            "repair_execution_failed",
            "Inspect the execution trace and resolve the local failure before retrying.",
        )
    else:
        state = "not_evaluated"
        reason = (
            "no_feasible_local_candidate"
            if any(value.startswith("no_feasible_local_candidate:") for value in failures)
            else "repair_not_evaluated"
        )
        action = "Adjust the draft or search constraints; no child reached independent evaluation."
        too_long = sorted(
            {int(value.rsplit(":", 1)[1]) for value in failures if re.fullmatch(r"day_time_exceeded:\d+", value)}
        )
        limits = [
            int(value.rsplit(":", 1)[1]) for value in failures if re.fullmatch(r"daily_time_limit_minutes:\d+", value)
        ]
        if too_long:
            return (
                state,
                reason,
                (
                    {
                        "code": reason,
                        "days_over_time_limit": too_long,
                        **({"daily_limit_minutes": limits[0]} if limits else {}),
                        "corrective_action": "Choose another day for the moved stop; every order of this day exceeds the daily time limit.",
                    },
                ),
            )
    return state, reason, ({"code": reason, "corrective_action": action},)


def _record(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_record"):
        record = value.to_record()
    elif isinstance(value, dict):
        record = dict(value)
    else:
        raise WorkspaceError("draft_pipeline_artifact_invalid", 409)
    if not isinstance(record, dict):
        raise WorkspaceError("draft_pipeline_artifact_invalid", 409)
    return record


def _verify_diff(
    diff: dict[str, Any],
    *,
    parent: PlanArtifactV2 | None = None,
    child: PlanArtifactV2 | None = None,
    certificate: dict[str, Any] | None = None,
    default_visit_minutes: float | None = None,
) -> None:
    if diff.get("schema_version") in {"plan-diff-v5", "plan-diff-v7"}:
        # Cost evidence is not approval. Only the real pipeline supplies this
        # parent/child context; acceptance still reruns independent evaluation.
        if (
            not isinstance(parent, PlanArtifactV2)
            or not isinstance(child, PlanArtifactV2)
            or not isinstance(certificate, dict)
        ):
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        certificate_payload = dict(certificate)
        certificate_hash = certificate_payload.pop("content_hash", None)
        if (
            child.parent_plan_id != parent.plan_id
            or certificate.get("plan_id") != child.plan_id
            or certificate.get("plan_content_hash") != child.content_hash
            or certificate.get("source_run_id") != child.source_run_id
            or certificate.get("evaluator_version") != PlanEvaluator.evaluator_version
            or stable_content_hash(certificate_payload) != certificate_hash
        ):
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        _verify_certificate_id(certificate)
        try:
            expected = PlanDiffBuilder(default_visit_minutes=default_visit_minutes).diff(parent, child).to_record()
        except (ValueError, TypeError) as error:
            raise WorkspaceError("draft_pipeline_diff_invalid", 409) from error
        if diff != expected:
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        return
    groups = [
        ("added_stops", "added"),
        ("deleted_stops", "deleted"),
        ("day_moves", "day_moves"),
        ("time_shifts", "time_shifts"),
        ("reorder_changes", "reorder"),
        ("lodging_changes", "lodging"),
        ("road_changes", "road"),
    ]
    schema_version = diff.get("schema_version")
    if schema_version == "plan-diff-v6":
        names = ("duration_changes", "time_window_changes", "role_changes")
        present = [name for name in names if name in diff]
        if (
            len(present) < 2
            or any(not isinstance(diff[name], list) or not diff[name] for name in present)
            or "attribute_ownership_evidence" in diff
        ):
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        groups.extend((name, name) for name in present)
    elif schema_version == "plan-diff-v2":
        if not isinstance(diff.get("duration_changes"), list) or not diff["duration_changes"]:
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        groups.append(("duration_changes", "duration_changes"))
    elif schema_version == "plan-diff-v3":
        if (
            not isinstance(diff.get("time_window_changes"), list)
            or not diff["time_window_changes"]
            or "duration_changes" in diff
        ):
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        groups.append(("time_window_changes", "time_window_changes"))
    elif schema_version == "plan-diff-v4":
        if (
            not isinstance(diff.get("role_changes"), list)
            or not diff["role_changes"]
            or "duration_changes" in diff
            or "time_window_changes" in diff
        ):
            raise WorkspaceError("draft_pipeline_diff_invalid", 409)
        groups.append(("role_changes", "role_changes"))
    elif (
        schema_version != "plan-diff-v1"
        or "duration_changes" in diff
        or "time_window_changes" in diff
        or "role_changes" in diff
    ):
        raise WorkspaceError("draft_pipeline_diff_invalid", 409)
    weighted = diff.get("weighted_edit_cost")
    if not isinstance(weighted, (int, float)) or isinstance(weighted, bool) or not math.isfinite(weighted):
        raise WorkspaceError("draft_pipeline_diff_invalid", 409)
    seed = {
        "parent_plan_id": diff.get("parent_plan_id"),
        "child_plan_id": diff.get("child_plan_id"),
        **{seed_key: diff.get(record_key) or [] for record_key, seed_key in groups},
        "unchanged_days": diff.get("unchanged_days") or [],
        "weighted_edit_cost": float(weighted),
    }
    if diff.get("diff_id") != f"diff_{stable_content_hash(seed)}":
        raise WorkspaceError("draft_pipeline_diff_invalid", 409)


def _verify_certificate_id(certificate: dict[str, Any]) -> None:
    seed = {
        "plan_id": certificate.get("plan_id"),
        "plan_content_hash": certificate.get("plan_content_hash"),
        "source_run_id": certificate.get("source_run_id"),
        "failures": [row.get("code") for row in certificate.get("failures") or []],
        "warnings": [row.get("code") for row in certificate.get("warnings") or []],
    }
    if certificate.get("certificate_id") != f"cert_{stable_content_hash(seed)}":
        raise WorkspaceError("draft_pipeline_certificate_invalid", 409)
