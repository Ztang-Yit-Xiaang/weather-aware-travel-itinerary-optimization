"""Checks for the evidence attached to evaluated role, time-window and duration proposals."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from typing import Any

from ..plans.models import canonical_duration_constraint, duration_satisfies
from ..research_artifacts import stable_content_hash
from .evaluated_stop_edits import build_role_constraint_evidence
from .workspace import WorkspaceError


def _attach_role_proposal_evidence(
    proposal: dict[str, Any],
    *,
    role_impact: dict[str, Any],
    diff: dict[str, Any],
    certificate: dict[str, Any],
    parent_plan: dict[str, Any],
    child_plan: dict[str, Any],
    route_matrix: Any,
    expected_route_legs: tuple[dict[str, Any], ...],
) -> None:
    role_impact = deepcopy(role_impact)
    impact_payload = dict(role_impact)
    impact_hash = str(impact_payload.pop("content_hash", ""))
    default_visit_minutes = role_impact.get("configured_default_visit_minutes")
    day_start_minute = role_impact.get("configured_day_start_minute")
    route_leg_evidence = role_impact.get("route_leg_evidence")
    role_constraint_evidence = role_impact.get("role_constraint_evidence")
    cost_policy = role_impact.get("role_cost_policy")
    changes = diff.get("role_changes")
    parent_schedule = role_impact.get("parent_schedule")
    child_schedule = role_impact.get("child_schedule")
    expected_top_fields = {
        "schema_version",
        "evaluator_version",
        "route_matrix_id",
        "configured_default_visit_minutes",
        "configured_day_start_minute",
        "supported_evaluated_roles",
        "semantic_scope",
        "role_constraint_evidence",
        "route_leg_evidence",
        "role_cost_policy",
        "target_stop_ids",
        "affected_days",
        "parent_role_states",
        "child_role_states",
        "parent_schedule",
        "child_schedule",
        "invariance",
        "content_hash",
    }
    if (
        set(role_impact) != expected_top_fields
        or stable_content_hash(impact_payload) != impact_hash
        or role_impact.get("supported_evaluated_roles")
        != ["attraction", "activity", "meal", "rest_stop", "scenic_stop"]
        or role_impact.get("semantic_scope")
        != {
            "itinerary_role_semantics": "trip_specific_user_declared_use",
            "place_identity_unchanged": True,
            "place_categories_unchanged": True,
            "route_schedule_effect": "none_for_supported_visit_roles",
            "semantic_fit_claim": "unavailable",
            "recommendation_claim": "unavailable",
        }
        or role_constraint_evidence != build_role_constraint_evidence(parent_plan)
        or not _valid_duration_minutes(default_visit_minutes)
        or not _valid_clock_minute_number(day_start_minute)
        or not _valid_time_window_route_evidence(
            route_leg_evidence,
            route_matrix=route_matrix,
            expected_route_legs=expected_route_legs,
        )
        or not _valid_role_cost_policy(cost_policy)
        or diff.get("schema_version") != "plan-diff-v4"
        or not isinstance(changes, list)
        or not changes
        or len({change.get("stop_id") for change in changes}) != len(changes)
        or "duration_changes" in diff
        or "time_window_changes" in diff
        or diff.get("time_shifts")
        or diff.get("road_changes")
        or any(
            not _valid_role_change(
                change,
                cost_policy=cost_policy,
                role_constraint_evidence=role_constraint_evidence,
            )
            for change in changes
        )
        or not _role_states_match_plan(
            role_impact.get("parent_role_states"),
            parent_plan,
        )
        or not _role_states_match_plan(
            role_impact.get("child_role_states"),
            child_plan,
        )
        or not _role_changes_match_states(
            changes,
            role_impact["parent_role_states"],
            role_impact["child_role_states"],
        )
        or role_impact.get("target_stop_ids") != sorted(change["stop_id"] for change in changes)
        or role_impact.get("affected_days") != sorted({change["day"] for change in changes})
        or not _role_only_selected_stop_change(parent_plan, child_plan, changes)
        or not _valid_time_window_schedule_accounting(
            parent_schedule,
            default_visit_minutes=float(default_visit_minutes),
            day_start_minute=float(day_start_minute),
            route_leg_evidence=route_leg_evidence,
            plan=parent_plan,
        )
        or not _valid_time_window_schedule_accounting(
            child_schedule,
            default_visit_minutes=float(default_visit_minutes),
            day_start_minute=float(day_start_minute),
            route_leg_evidence=route_leg_evidence,
            plan=child_plan,
        )
        or _accounting_evidence_without_identity(parent_schedule)
        != _accounting_evidence_without_identity(child_schedule)
        or role_impact.get("route_matrix_id") != (certificate.get("route_validation") or {}).get("matrix_id")
        or len(route_leg_evidence) != (certificate.get("route_validation") or {}).get("required_leg_count")
        or role_impact.get("invariance")
        != {
            "sequence_unchanged": True,
            "ordered_days_unchanged": True,
            "route_ids_by_day_unchanged": True,
            "route_legs_unchanged": True,
            "schedule_accounting_unchanged": True,
        }
        or child_plan.get("modeled_metrics") != {}
        or child_plan.get("context_exposure_components") != {}
        or child_plan.get("change_components") != {}
    ):
        raise WorkspaceError("draft_role_evidence_mismatch", 409)

    missing_window_ids = child_schedule["missing_opening_window_stop_ids"]
    expected_warning_codes = _expected_role_constraint_warning_codes(
        child_plan,
        role_constraint_evidence,
    ) + (["opening_window_evidence_missing"] if missing_window_ids else [])
    schedule_blocking_codes = list(child_schedule["blocking_codes"])
    certificate_warning_codes = [row.get("code") for row in certificate.get("warnings") or ()]
    certificate_failure_codes = [row.get("code") for row in certificate.get("failures") or ()]
    failure_codes = certificate_failure_codes
    expected_outcome = (
        ("FAILED", "ineligible")
        if failure_codes
        else ("PASSED_WITH_WARNINGS", "eligible")
        if expected_warning_codes
        else ("PASSED", "eligible")
    )
    certificate_metrics = certificate.get("metrics") or {}
    schedule_metrics = {
        key: value
        for key, value in certificate_metrics.items()
        if key.startswith("day_") or key.startswith("route_") or key == "schedule_missing_opening_window_count"
    }
    accounting_metrics = {
        key: value for key, value in schedule_metrics.items() if key != "schedule_missing_opening_window_count"
    }
    if (
        accounting_metrics != child_schedule["metrics"]
        or schedule_metrics.get("schedule_missing_opening_window_count") != float(len(missing_window_ids))
        or certificate_warning_codes != expected_warning_codes
        or any(code not in failure_codes for code in schedule_blocking_codes)
        or (
            certificate.get("evaluation_status"),
            certificate.get("comparison_eligibility"),
        )
        != expected_outcome
    ):
        raise WorkspaceError("draft_role_evidence_mismatch", 409)

    proposal["role_impact"] = role_impact
    proposal["plan_diff"] = deepcopy(diff)
    certificate_payload = {
        "schema_version": "evaluated-role-certificate-evidence-v1",
        "certificate_id": certificate.get("certificate_id"),
        "certificate_content_hash": certificate.get("content_hash"),
        "plan_id": certificate.get("plan_id"),
        "plan_content_hash": certificate.get("plan_content_hash"),
        "evaluator_version": certificate.get("evaluator_version"),
        "evaluation_status": certificate.get("evaluation_status"),
        "comparison_eligibility": certificate.get("comparison_eligibility"),
        "warning_codes": expected_warning_codes,
        "failure_codes": failure_codes,
        "schedule_metrics": schedule_metrics,
        "semantic_scope": deepcopy(role_impact["semantic_scope"]),
        "role_constraint_evidence_content_hash": role_constraint_evidence["content_hash"],
        "certificate_record": deepcopy(certificate),
    }
    proposal["certificate_role_evidence"] = {
        **certificate_payload,
        "content_hash": stable_content_hash(certificate_payload),
    }
    decision_eligible = certificate.get("comparison_eligibility") == "eligible"
    proposal["decision_eligible"] = decision_eligible
    proposal["ranking_eligible"] = False
    proposal["acceptance_eligible"] = decision_eligible
    proposal["acceptance_blocking_code"] = None if decision_eligible else "proposal_not_eligible"
    proposal["role_impact_identity"] = {
        "content_hash": impact_hash,
        "evaluator_version": role_impact.get("evaluator_version"),
        "route_matrix_id": role_impact.get("route_matrix_id"),
        "parent_plan_id": parent_schedule.get("plan_id"),
        "parent_plan_content_hash": parent_schedule.get("plan_content_hash"),
        "child_plan_id": child_schedule.get("plan_id"),
        "child_plan_content_hash": child_schedule.get("plan_content_hash"),
        "certificate_id": certificate.get("certificate_id"),
        "certificate_content_hash": certificate.get("content_hash"),
        "role_constraint_evidence_content_hash": role_constraint_evidence["content_hash"],
    }


def _valid_role_cost_policy(value: Any) -> bool:
    return value == {
        "base_change_cost": 0.25,
        "formula": "base_times_role_scoped_strength_weight",
        "constraint_strength_weights": {
            "": 1.0,
            "locked": 1000.0,
            "booked": 500.0,
            "hard": 100.0,
            "strong": 50.0,
            "soft": 10.0,
            "weak": 5.0,
            "preference": 1.0,
            "test_only": 0.0,
        },
    }


def _valid_role_change(
    value: Any,
    *,
    cost_policy: dict[str, Any],
    role_constraint_evidence: dict[str, Any],
) -> bool:
    fields = {
        "stop_id",
        "day",
        "from_role",
        "to_role",
        "from_source",
        "to_source",
        "owner_strength",
        "cost",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    before = value.get("from_role")
    after = value.get("to_role")
    expected_strength = _expected_role_owner_strength(
        role_constraint_evidence,
        str(value.get("stop_id") or ""),
    )
    weights = cost_policy["constraint_strength_weights"]
    return bool(
        isinstance(value.get("stop_id"), str)
        and value["stop_id"]
        and isinstance(value.get("day"), int)
        and not isinstance(value.get("day"), bool)
        and (before is None or before in ALL_ROLE_VALUES)
        and after in EVALUATED_STOP_ROLES
        and value.get("from_source") == ("unavailable" if before is None else "user_declared_itinerary_role")
        and value.get("to_source") == "user_declared_itinerary_role"
        and expected_strength is not None
        and value.get("owner_strength") == expected_strength
        and value.get("cost") == 0.25 * weights[expected_strength]
    )


def _copilot_name_aliases(name: str) -> tuple[str, ...]:
    suffixes = (
        " Creek Bridge Viewpoint",
        " National and State Parks",
        " National Park",
        " State Natural Reserve",
        " State Park",
        " Viewpoint",
    )
    aliases = tuple(
        name[: -len(suffix)] for suffix in suffixes if name.endswith(suffix) and len(name) > len(suffix) + 2
    )
    return tuple(dict.fromkeys(aliases))


def _copilot_plan_place(stop: Any, *, route_status: str) -> dict[str, Any] | None:
    if not isinstance(stop, dict):
        return None
    place_id = stop.get("stop_id") or stop.get("poi_id")
    name = stop.get("attraction_name") or stop.get("name")
    if not isinstance(place_id, str) or not place_id or not isinstance(name, str) or not name:
        return None
    categories = ["itinerary_stop"]
    role = stop.get("itinerary_role")
    if isinstance(role, str) and role:
        categories.append(role)
    city = stop.get("city")
    region_id = None
    if isinstance(city, str) and city:
        region_id = "_".join("".join(character.lower() if character.isalnum() else " " for character in city).split())
    return {
        "place_id": place_id,
        "name": name,
        "aliases": tuple(
            dict.fromkeys(
                _copilot_name_aliases(name)
                + (
                    ("Kings Canyon", "King Canyon", "King Canyons", "Kings Canyons", "國王峽谷", "国王峡谷")
                    if place_id == "kings_canyon_national_park"
                    else ()
                )
            )
        ),
        "categories": tuple(categories),
        "region_id": region_id,
        "route_status": route_status,
    }


EVALUATED_STOP_ROLES = {
    "attraction",
    "activity",
    "meal",
    "rest_stop",
    "scenic_stop",
}


ALL_ROLE_VALUES = EVALUATED_STOP_ROLES | {
    "lodging",
    "transport_hub",
    "route_waypoint",
    "origin",
    "destination",
}


def _expected_role_owner_strength(
    role_constraint_evidence: dict[str, Any],
    stop_id: str,
) -> str | None:
    weights = {
        "": 1.0,
        "locked": 1000.0,
        "booked": 500.0,
        "hard": 100.0,
        "strong": 50.0,
        "soft": 10.0,
        "weak": 5.0,
        "preference": 1.0,
        "test_only": 0.0,
    }
    result = ""
    for row in role_constraint_evidence.get("constraints") or ():
        if not isinstance(row, dict):
            return None
        if row.get("target_stop_id") != stop_id:
            continue
        strength = row.get("strength")
        if strength not in weights or row.get("required_role") not in ALL_ROLE_VALUES:
            return None
        if weights[strength] >= weights[result]:
            result = strength
    return result


def _role_states_match_plan(value: Any, plan: dict[str, Any]) -> bool:
    if not isinstance(value, list):
        return False
    expected: list[dict[str, Any]] = []
    for stop in plan.get("selected_stops") or ():
        if not isinstance(stop, dict):
            return False
        stop_id = str(stop.get("stop_id") or stop.get("poi_id") or "")
        role = stop.get("itinerary_role")
        source = stop.get("itinerary_role_source")
        if not stop_id or (role is not None and role not in ALL_ROLE_VALUES):
            return False
        if role is None:
            if source not in {None, "unavailable"}:
                return False
            source = "unavailable"
        elif source != "user_declared_itinerary_role":
            return False
        expected.append(
            {
                "stop_id": stop_id,
                "day": stop.get("day"),
                "itinerary_role": role,
                "itinerary_role_source": source,
            }
        )
    return value == expected


def _role_changes_match_states(
    changes: list[dict[str, Any]],
    parent_states: list[dict[str, Any]],
    child_states: list[dict[str, Any]],
) -> bool:
    parent_by_stop = {row["stop_id"]: row for row in parent_states}
    child_by_stop = {row["stop_id"]: row for row in child_states}
    return all(
        change["stop_id"] in parent_by_stop
        and change["stop_id"] in child_by_stop
        and parent_by_stop[change["stop_id"]]["itinerary_role"] == change["from_role"]
        and parent_by_stop[change["stop_id"]]["itinerary_role_source"] == change["from_source"]
        and child_by_stop[change["stop_id"]]["itinerary_role"] == change["to_role"]
        and child_by_stop[change["stop_id"]]["itinerary_role_source"] == change["to_source"]
        and parent_by_stop[change["stop_id"]]["day"] == change["day"]
        and child_by_stop[change["stop_id"]]["day"] == change["day"]
        for change in changes
    )


def _role_only_selected_stop_change(
    parent_plan: dict[str, Any],
    child_plan: dict[str, Any],
    changes: list[dict[str, Any]],
) -> bool:
    targets = {change["stop_id"] for change in changes}
    parent_stops = parent_plan.get("selected_stops") or ()
    child_stops = child_plan.get("selected_stops") or ()
    if len(parent_stops) != len(child_stops):
        return False
    for parent_stop, child_stop in zip(parent_stops, child_stops, strict=True):
        if not isinstance(parent_stop, dict) or not isinstance(child_stop, dict):
            return False
        stop_id = str(parent_stop.get("stop_id") or parent_stop.get("poi_id") or "")
        if stop_id != str(child_stop.get("stop_id") or child_stop.get("poi_id") or ""):
            return False
        if stop_id not in targets:
            if parent_stop != child_stop:
                return False
            continue
        parent_remainder = dict(parent_stop)
        child_remainder = dict(child_stop)
        for field in ("itinerary_role", "itinerary_role_source"):
            parent_remainder.pop(field, None)
            child_remainder.pop(field, None)
        if parent_remainder != child_remainder:
            return False
    return bool(
        parent_plan.get("sequence") == child_plan.get("sequence")
        and parent_plan.get("ordered_days") == child_plan.get("ordered_days")
        and parent_plan.get("route_ids_by_day") == child_plan.get("route_ids_by_day")
        and parent_plan.get("day_assignments") == child_plan.get("day_assignments")
        and parent_plan.get("lodging_assignments") == child_plan.get("lodging_assignments")
    )


def _accounting_evidence_without_identity(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in {"plan_id", "plan_content_hash", "content_hash"}}


def _expected_role_constraint_warning_codes(
    plan: dict[str, Any],
    role_constraint_evidence: dict[str, Any],
) -> list[str]:
    roles = {
        str(stop.get("stop_id") or stop.get("poi_id") or ""): stop.get("itinerary_role")
        for stop in plan.get("selected_stops") or ()
        if isinstance(stop, dict)
    }
    warnings: list[str] = []
    for row in role_constraint_evidence.get("constraints") or ():
        if not isinstance(row, dict):
            continue
        target = str(row.get("target_stop_id") or "")
        if row.get("permission_semantics") == "weighted_mismatch_allowed" and roles.get(target) != row.get(
            "required_role"
        ):
            warnings.append("owned_role_constraint_unsatisfied")
    return warnings


def _attach_time_window_proposal_evidence(
    proposal: dict[str, Any],
    *,
    schedule_impact: dict[str, Any],
    diff: dict[str, Any],
    certificate: dict[str, Any],
    parent_plan: dict[str, Any],
    child_plan: dict[str, Any],
    route_matrix: Any,
    expected_route_legs: tuple[dict[str, Any], ...],
) -> None:
    schedule_impact = deepcopy(schedule_impact)
    schedule_payload = dict(schedule_impact)
    schedule_hash = str(schedule_payload.pop("content_hash", ""))
    parent_schedule = schedule_impact.get("parent")
    child_schedule = schedule_impact.get("child")
    default_visit_minutes = schedule_impact.get("configured_default_visit_minutes")
    day_start_minute = schedule_impact.get("configured_day_start_minute")
    route_leg_evidence = schedule_impact.get("route_leg_evidence")
    cost_policy = schedule_impact.get("time_window_cost_policy")
    changes = diff.get("time_window_changes")
    expected_top_fields = {
        "schema_version",
        "evaluator_version",
        "route_matrix_id",
        "configured_default_visit_minutes",
        "configured_day_start_minute",
        "route_leg_evidence",
        "time_window_cost_policy",
        "affected_days",
        "target_stop_ids",
        "parent",
        "child",
        "content_hash",
    }
    if (
        set(schedule_impact) != expected_top_fields
        or stable_content_hash(schedule_payload) != schedule_hash
        or not _valid_duration_minutes(default_visit_minutes)
        or not _valid_clock_minute_number(day_start_minute)
        or not _valid_time_window_route_evidence(
            route_leg_evidence,
            route_matrix=route_matrix,
            expected_route_legs=expected_route_legs,
        )
        or not _valid_time_window_cost_policy(cost_policy)
        or diff.get("schema_version") != "plan-diff-v3"
        or not isinstance(changes, list)
        or not changes
        or len({change.get("stop_id") for change in changes}) != len(changes)
        or "duration_changes" in diff
        or diff.get("time_shifts")
        or diff.get("road_changes")
        or any(not _valid_time_window_change(change, cost_policy) for change in changes)
        or not _valid_time_window_schedule_accounting(
            parent_schedule,
            default_visit_minutes=float(default_visit_minutes),
            day_start_minute=float(day_start_minute),
            route_leg_evidence=route_leg_evidence,
            plan=parent_plan,
        )
        or not _valid_time_window_schedule_accounting(
            child_schedule,
            default_visit_minutes=float(default_visit_minutes),
            day_start_minute=float(day_start_minute),
            route_leg_evidence=route_leg_evidence,
            plan=child_plan,
        )
        or schedule_impact.get("route_matrix_id") != (certificate.get("route_validation") or {}).get("matrix_id")
        or len(route_leg_evidence) != (certificate.get("route_validation") or {}).get("required_leg_count")
        or parent_schedule.get("plan_id") != parent_plan.get("plan_id")
        or parent_schedule.get("plan_content_hash") != parent_plan.get("content_hash")
        or child_schedule.get("plan_id") != child_plan.get("plan_id")
        or child_schedule.get("plan_content_hash") != child_plan.get("content_hash")
        or schedule_impact.get("target_stop_ids") != sorted(change["stop_id"] for change in changes)
        or schedule_impact.get("affected_days") != sorted({change["day"] for change in changes})
        or not _time_window_changes_match_traces(
            changes,
            parent_schedule["stop_traces"],
            child_schedule["stop_traces"],
        )
    ):
        raise WorkspaceError("draft_schedule_evidence_mismatch", 409)

    certificate_metrics = certificate.get("metrics") or {}
    schedule_metrics = {
        key: value
        for key, value in certificate_metrics.items()
        if key.startswith("day_") or key.startswith("route_") or key == "schedule_missing_opening_window_count"
    }
    accounting_metrics = {
        key: value for key, value in schedule_metrics.items() if key != "schedule_missing_opening_window_count"
    }
    missing_window_ids = child_schedule["missing_opening_window_stop_ids"]
    warning_codes = ["opening_window_evidence_missing"] if missing_window_ids else []
    schedule_blocking_codes = list(child_schedule["blocking_codes"])
    certificate_warning_codes = [row.get("code") for row in certificate.get("warnings") or ()]
    certificate_failure_codes = [row.get("code") for row in certificate.get("failures") or ()]
    failure_codes = certificate_failure_codes
    expected_schedule_outcome = (
        ("FAILED", "ineligible")
        if failure_codes
        else ("PASSED_WITH_WARNINGS", "eligible")
        if warning_codes
        else ("PASSED", "eligible")
    )
    if (
        accounting_metrics != child_schedule["metrics"]
        or schedule_metrics.get("schedule_missing_opening_window_count") != float(len(missing_window_ids))
        or warning_codes != certificate_warning_codes
        or any(code not in failure_codes for code in schedule_blocking_codes)
        or (
            certificate.get("evaluation_status"),
            certificate.get("comparison_eligibility"),
        )
        != expected_schedule_outcome
    ):
        raise WorkspaceError("draft_schedule_evidence_mismatch", 409)

    proposal["schedule_impact"] = schedule_impact
    proposal["plan_diff"] = deepcopy(diff)
    certificate_schedule_payload = {
        "schema_version": "evaluated-time-window-certificate-schedule-evidence-v1",
        "certificate_record": json.loads(json.dumps(certificate, allow_nan=False)),
        "certificate_id": certificate.get("certificate_id"),
        "certificate_content_hash": certificate.get("content_hash"),
        "plan_id": certificate.get("plan_id"),
        "plan_content_hash": certificate.get("plan_content_hash"),
        "evaluator_version": certificate.get("evaluator_version"),
        "evaluation_status": certificate.get("evaluation_status"),
        "comparison_eligibility": certificate.get("comparison_eligibility"),
        "warning_codes": warning_codes,
        "failure_codes": failure_codes,
        "schedule_metrics": schedule_metrics,
    }
    proposal["certificate_schedule_evidence"] = {
        **certificate_schedule_payload,
        "content_hash": stable_content_hash(certificate_schedule_payload),
    }
    decision_eligible = certificate.get("comparison_eligibility") == "eligible"
    proposal["decision_eligible"] = decision_eligible
    proposal["ranking_eligible"] = False
    proposal["acceptance_eligible"] = decision_eligible
    proposal["acceptance_blocking_code"] = None if decision_eligible else "proposal_not_eligible"
    proposal["schedule_impact_identity"] = {
        "content_hash": schedule_hash,
        "evaluator_version": schedule_impact.get("evaluator_version"),
        "route_matrix_id": schedule_impact.get("route_matrix_id"),
        "parent_plan_id": parent_schedule.get("plan_id"),
        "parent_plan_content_hash": parent_schedule.get("plan_content_hash"),
        "child_plan_id": child_schedule.get("plan_id"),
        "child_plan_content_hash": child_schedule.get("plan_content_hash"),
        "certificate_id": certificate.get("certificate_id"),
        "certificate_content_hash": certificate.get("content_hash"),
    }


def _valid_time_window_cost_policy(value: Any) -> bool:
    return value == {
        "base_change_cost": 0.25,
        "formula": "base_times_strength_weight",
        "constraint_strength_weights": {
            "": 1.0,
            "locked": 1000.0,
            "booked": 500.0,
            "hard": 100.0,
            "strong": 50.0,
            "soft": 10.0,
            "weak": 5.0,
            "preference": 1.0,
            "test_only": 0.0,
        },
    }


def _valid_time_window_route_evidence(
    value: Any,
    *,
    route_matrix: Any,
    expected_route_legs: tuple[dict[str, Any], ...],
) -> bool:
    fields = {
        "day",
        "origin_id",
        "destination_id",
        "duration_minutes",
        "query_hash",
        "road_validated",
        "fallback_used",
    }
    if not isinstance(value, list) or not value or len(value) != len(expected_route_legs):
        return False
    pairs: set[tuple[int, str, str]] = set()
    for row, expected in zip(value, expected_route_legs, strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != fields
            or not isinstance(row.get("day"), int)
            or isinstance(row.get("day"), bool)
            or not isinstance(row.get("origin_id"), str)
            or not row["origin_id"]
            or not isinstance(row.get("destination_id"), str)
            or not row["destination_id"]
            or not _valid_nonnegative_finite(row.get("duration_minutes"))
            or row["duration_minutes"] <= 0
            or not isinstance(row.get("query_hash"), str)
            or not row["query_hash"]
            or row.get("road_validated") is not True
            or row.get("fallback_used") is not False
            or (row["day"], row["origin_id"], row["destination_id"])
            != (
                expected.get("day"),
                expected.get("origin_id"),
                expected.get("destination_id"),
            )
        ):
            return False
        cell = route_matrix.cells.get((row["origin_id"], row["destination_id"]))
        if (
            cell is None
            or row["duration_minutes"] != float(cell.duration_s) / 60.0
            or row["query_hash"] != cell.query_hash
            or row["road_validated"] != cell.road_validated
            or row["fallback_used"] != cell.fallback_used
        ):
            return False
        pair = (row["day"], row["origin_id"], row["destination_id"])
        if pair in pairs:
            return False
        pairs.add(pair)
    return True


def _valid_time_window_change(value: Any, cost_policy: dict[str, Any]) -> bool:
    fields = {
        "stop_id",
        "day",
        "from_constraint",
        "to_constraint",
        "from_earliest_arrival",
        "to_earliest_arrival",
        "from_latest_departure",
        "to_latest_departure",
        "owner_strength",
        "cost",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    before = value.get("from_constraint")
    after = value.get("to_constraint")
    if (
        (before is not None and not _canonical_time_window_record(before))
        or not _canonical_time_window_record(after)
        or value.get("from_earliest_arrival") != (before or {}).get("earliest_arrival")
        or value.get("to_earliest_arrival") != after.get("earliest_arrival")
        or value.get("from_latest_departure") != (before or {}).get("latest_departure")
        or value.get("to_latest_departure") != after.get("latest_departure")
    ):
        return False
    weights = cost_policy["constraint_strength_weights"]
    strength = value.get("owner_strength")
    return bool(
        isinstance(value.get("stop_id"), str)
        and value["stop_id"]
        and isinstance(value.get("day"), int)
        and not isinstance(value.get("day"), bool)
        and strength in weights
        and value.get("cost") == cost_policy["base_change_cost"] * weights[strength]
    )


def _canonical_time_window_record(value: Any) -> bool:
    fields = {
        "schema_version",
        "earliest_arrival",
        "latest_departure",
        "early_arrival_policy",
        "latest_departure_semantics",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    earliest = value.get("earliest_arrival")
    latest = value.get("latest_departure")
    return bool(
        value.get("schema_version") == "stop-time-window-constraint-v1"
        and value.get("early_arrival_policy") == "wait_until_earliest_arrival"
        and value.get("latest_departure_semantics") == "departure_after_visit"
        and (earliest is not None or latest is not None)
        and _valid_clock(earliest)
        and _valid_clock(latest)
        and (earliest is None or latest is None or _clock_minutes(earliest) <= _clock_minutes(latest))
    )


def _valid_time_window_schedule_accounting(
    value: Any,
    *,
    default_visit_minutes: float,
    day_start_minute: float,
    route_leg_evidence: list[dict[str, Any]],
    plan: dict[str, Any],
) -> bool:
    fields = {
        "schema_version",
        "evaluator_version",
        "plan_id",
        "plan_content_hash",
        "route_matrix_id",
        "status",
        "modeled_components",
        "unavailable_components",
        "blocking_codes",
        "missing_opening_window_stop_ids",
        "metrics",
        "stop_traces",
        "content_hash",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    payload = dict(value)
    content_hash = payload.pop("content_hash")
    traces = value.get("stop_traces")
    valid_shape = bool(
        value.get("schema_version") == "evaluated-time-window-schedule-accounting-v1"
        and isinstance(value.get("evaluator_version"), str)
        and value["evaluator_version"]
        and isinstance(value.get("plan_id"), str)
        and value["plan_id"]
        and isinstance(value.get("plan_content_hash"), str)
        and value["plan_content_hash"]
        and isinstance(value.get("route_matrix_id"), str)
        and value["route_matrix_id"]
        and value.get("status") in {"failed", "incomplete_evidence", "passed"}
        and value.get("modeled_components")
        == [
            "road_travel",
            "visit_duration",
            "opening_wait_when_window_available",
            "required_time_window_wait",
            "required_latest_departure",
            "day_limit",
        ]
        and value.get("unavailable_components")
        == [
            "parking_dropoff",
            "walking_transfer",
            "queue_wait",
            "service_buffer",
        ]
        and isinstance(value.get("blocking_codes"), list)
        and all(isinstance(code, str) and code for code in value["blocking_codes"])
        and isinstance(value.get("missing_opening_window_stop_ids"), list)
        and all(isinstance(stop_id, str) and stop_id for stop_id in value["missing_opening_window_stop_ids"])
        and isinstance(value.get("metrics"), dict)
        and all(_valid_finite_number(metric) for metric in value["metrics"].values())
        and isinstance(traces, list)
        and traces
        and all(
            _valid_time_window_trace(
                trace,
                default_visit_minutes=default_visit_minutes,
                day_start_minute=day_start_minute,
                route_leg_evidence=route_leg_evidence,
            )
            for trace in traces
        )
        and isinstance(content_hash, str)
        and content_hash == stable_content_hash(payload)
    )
    if not valid_shape:
        return False
    missing_window_ids = [
        trace["stop_id"]
        for trace in traces
        if trace["opening_start_minute"] is None and trace["opening_end_minute"] is None
    ]
    expected_blocking_codes: list[str] = []
    traces_by_day: dict[int, list[dict[str, Any]]] = {}
    for trace in traces:
        traces_by_day.setdefault(trace["day"], []).append(trace)
    for day, day_traces in sorted(traces_by_day.items()):
        for trace in day_traces:
            expected_blocking_codes.extend(trace["failure_codes"])
        if value["metrics"].get(f"day_{day}_overrun_minutes", 0.0) > 0:
            expected_blocking_codes.append("day_time_exceeded")
    expected_blocking_codes = list(dict.fromkeys(expected_blocking_codes))
    expected_status = "failed" if expected_blocking_codes else "incomplete_evidence" if missing_window_ids else "passed"
    metrics = value["metrics"]
    route_required = metrics.get("route_required_leg_count")
    return bool(
        value["missing_opening_window_stop_ids"] == sorted(missing_window_ids)
        and value["blocking_codes"] == expected_blocking_codes
        and value["status"] == expected_status
        and _valid_nonnegative_finite(route_required)
        and route_required > 0
        and metrics.get("route_present_leg_count") == route_required
        and metrics.get("route_road_validated_leg_count") == route_required
        and metrics.get("route_missing_leg_count") == 0.0
        and metrics.get("route_fallback_leg_count") == 0.0
        and _time_window_traces_match_plan(
            traces,
            plan,
            default_visit_minutes=default_visit_minutes,
            day_start_minute=day_start_minute,
            route_leg_evidence=route_leg_evidence,
        )
    )


def _valid_time_window_trace(
    value: Any,
    *,
    default_visit_minutes: float,
    day_start_minute: float,
    route_leg_evidence: list[dict[str, Any]],
) -> bool:
    fields = {
        "stop_id",
        "day",
        "sequence_index",
        "incoming_origin_id",
        "incoming_travel_minutes",
        "incoming_route_query_hash",
        "road_arrival_minute",
        "opening_start_minute",
        "opening_end_minute",
        "opening_wait_minutes",
        "opening_window_source",
        "time_window_constraint",
        "time_window_source",
        "required_window_wait_minutes",
        "service_start_minute",
        "visit_minutes",
        "visit_duration_source",
        "departure_minute",
        "latest_departure_status",
        "latest_departure_overrun_minutes",
        "failure_codes",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    numeric_fields = (
        "incoming_travel_minutes",
        "road_arrival_minute",
        "service_start_minute",
        "visit_minutes",
        "departure_minute",
    )
    optional_numeric_fields = (
        "opening_start_minute",
        "opening_end_minute",
        "opening_wait_minutes",
        "required_window_wait_minutes",
        "latest_departure_overrun_minutes",
    )
    if (
        not isinstance(value.get("stop_id"), str)
        or not value["stop_id"]
        or not isinstance(value.get("day"), int)
        or isinstance(value.get("day"), bool)
        or not isinstance(value.get("sequence_index"), int)
        or isinstance(value.get("sequence_index"), bool)
        or value["sequence_index"] < 0
        or not isinstance(value.get("opening_window_source"), str)
        or not value["opening_window_source"]
        or any(not _valid_nonnegative_finite(value.get(key)) for key in numeric_fields)
        or any(
            field_value is not None and not _valid_nonnegative_finite(field_value)
            for field_value in (value.get(key) for key in optional_numeric_fields)
        )
        or not isinstance(value.get("failure_codes"), list)
        or any(not isinstance(code, str) or not code for code in value["failure_codes"])
    ):
        return False
    origin = value["incoming_origin_id"]
    query_hash = value["incoming_route_query_hash"]
    travel = value["incoming_travel_minutes"]
    if origin is None:
        if value["sequence_index"] != 0 or query_hash is not None or travel != 0:
            return False
    elif not isinstance(origin, str) or not origin or not isinstance(query_hash, str) or not query_hash:
        return False
    constraint = value.get("time_window_constraint")
    if constraint is None:
        if (
            value.get("time_window_source") is not None
            or value.get("required_window_wait_minutes") is not None
            or value.get("latest_departure_status") != "not_set"
            or value.get("latest_departure_overrun_minutes") is not None
        ):
            return False
    elif (
        not _canonical_time_window_record(constraint)
        or value.get("time_window_source") != "trip_specific_user_constraint"
    ):
        return False
    arrival = float(value["road_arrival_minute"])
    opening_start = value.get("opening_start_minute")
    opening_end = value.get("opening_end_minute")
    opening_wait = value.get("opening_wait_minutes")
    expected_opening_wait = (
        None
        if opening_start is None and opening_end is None
        else max(0.0, float(opening_start) - arrival)
        if opening_start is not None
        else 0.0
    )
    if opening_wait != expected_opening_wait:
        return False
    opening_ready = arrival + (float(opening_wait) if opening_wait is not None else 0.0)
    earliest = (constraint or {}).get("earliest_arrival")
    expected_required_wait = None if earliest is None else max(0.0, float(_clock_minutes(earliest)) - opening_ready)
    if value.get("required_window_wait_minutes") != expected_required_wait:
        return False
    expected_service_start = opening_ready + (
        float(expected_required_wait) if expected_required_wait is not None else 0.0
    )
    if value.get("service_start_minute") != expected_service_start:
        return False
    duration = float(value["visit_minutes"])
    duration_source = value.get("visit_duration_source")
    if duration_source == "configured_evaluator_default":
        if duration != default_visit_minutes:
            return False
    elif duration_source not in {
        "visit_duration_minutes",
        "duration_minutes",
        "service_minutes",
        "dwell_minutes",
    }:
        return False
    departure = expected_service_start + duration
    if value.get("departure_minute") != departure:
        return False
    latest = (constraint or {}).get("latest_departure")
    expected_overrun = None if latest is None else max(0.0, departure - float(_clock_minutes(latest)))
    expected_latest_status = (
        "not_set" if latest is None else "violated" if expected_overrun and expected_overrun > 0 else "satisfied"
    )
    expected_failures: list[str] = []
    if opening_end is not None and expected_service_start > float(opening_end):
        expected_failures.append("opening_window_missed")
    if expected_latest_status == "violated":
        expected_failures.append("stop_time_window_latest_departure_exceeded")
    return bool(
        value.get("latest_departure_status") == expected_latest_status
        and value.get("latest_departure_overrun_minutes") == expected_overrun
        and value.get("failure_codes") == expected_failures
    )


def _time_window_changes_match_traces(
    changes: list[dict[str, Any]],
    parent_traces: list[dict[str, Any]],
    child_traces: list[dict[str, Any]],
) -> bool:
    parent_by_stop = {trace["stop_id"]: trace for trace in parent_traces}
    child_by_stop = {trace["stop_id"]: trace for trace in child_traces}
    return all(
        change["stop_id"] in parent_by_stop
        and change["stop_id"] in child_by_stop
        and parent_by_stop[change["stop_id"]]["time_window_constraint"] == change["from_constraint"]
        and parent_by_stop[change["stop_id"]]["day"] == change["day"]
        and child_by_stop[change["stop_id"]]["time_window_constraint"] == change["to_constraint"]
        and child_by_stop[change["stop_id"]]["day"] == change["day"]
        for change in changes
    )


def _time_window_traces_match_plan(
    traces: list[dict[str, Any]],
    plan: dict[str, Any],
    *,
    default_visit_minutes: float,
    day_start_minute: float,
    route_leg_evidence: list[dict[str, Any]],
) -> bool:
    selected: dict[str, dict[str, Any]] = {}
    for row in plan.get("selected_stops") or ():
        if not isinstance(row, dict):
            return False
        stop_id = str(row.get("stop_id") or row.get("poi_id") or "")
        if not stop_id or stop_id in selected:
            return False
        selected[stop_id] = row
    ordered_day: dict[str, int] = {}
    for row in plan.get("ordered_days") or ():
        if not isinstance(row, dict):
            return False
        day = row.get("day")
        stop_ids = row.get("stop_ids")
        if not isinstance(day, int) or isinstance(day, bool) or not isinstance(stop_ids, list):
            return False
        for stop_id in stop_ids:
            ordered_day[str(stop_id)] = day
    grouped: dict[int, list[str]] = {}
    assignments = plan.get("day_assignments") or {}
    for stop_id in plan.get("sequence") or ():
        stop_id = str(stop_id)
        day = assignments.get(stop_id)
        if not isinstance(day, int) or isinstance(day, bool):
            day = ordered_day.get(stop_id)
        if not isinstance(day, int) or isinstance(day, bool):
            return False
        grouped.setdefault(day, []).append(stop_id)
    expected_order = [
        (stop_id, day, index) for day, stop_ids in sorted(grouped.items()) for index, stop_id in enumerate(stop_ids)
    ]
    actual_order = [(trace["stop_id"], trace["day"], trace["sequence_index"]) for trace in traces]
    if actual_order != expected_order or set(selected) != {row[0] for row in expected_order}:
        return False
    incoming_by_stop: dict[tuple[int, str], dict[str, Any]] = {}
    first_origin_by_day: dict[int, str] = {}
    for leg in route_leg_evidence:
        first_origin_by_day.setdefault(leg["day"], leg["origin_id"])
        key = (leg["day"], leg["destination_id"])
        if key in incoming_by_stop:
            return False
        incoming_by_stop[key] = leg
    prior_departure_by_day: dict[int, float] = {}
    for trace in traces:
        stop = selected[trace["stop_id"]]
        day, stop_id = trace["day"], trace["stop_id"]
        if trace["sequence_index"] == 0 and first_origin_by_day.get(day) == stop_id:
            origin, travel, query_hash = None, 0.0, None
        else:
            incoming = incoming_by_stop.get((day, stop_id))
            if incoming is None:
                return False
            origin, travel, query_hash = incoming["origin_id"], incoming["duration_minutes"], incoming["query_hash"]
        expected_arrival = prior_departure_by_day.get(day, day_start_minute) + float(travel)
        if (
            trace["incoming_origin_id"] != origin
            or trace["incoming_travel_minutes"] != travel
            or trace["incoming_route_query_hash"] != query_hash
            or trace["road_arrival_minute"] != expected_arrival
        ):
            return False
        prior_departure_by_day[trace["day"]] = float(trace["departure_minute"])
        if trace["time_window_constraint"] != stop.get("time_window_constraint"):
            return False
        expected_opening_start, expected_opening_end, expected_opening_source = _plan_opening_window(stop)
        if (
            trace["opening_start_minute"] != expected_opening_start
            or trace["opening_end_minute"] != expected_opening_end
            or trace["opening_window_source"] != expected_opening_source
        ):
            return False
        duration_values = [
            (key, stop.get(key))
            for key in (
                "visit_duration_minutes",
                "duration_minutes",
                "service_minutes",
                "dwell_minutes",
            )
            if stop.get(key) is not None
        ]
        if duration_values:
            duration_source, duration_value = duration_values[0]
            if (
                not _valid_duration_minutes(duration_value)
                or trace["visit_duration_source"] != duration_source
                or trace["visit_minutes"] != float(duration_value)
            ):
                return False
        elif (
            trace["visit_duration_source"] != "configured_evaluator_default"
            or trace["visit_minutes"] != default_visit_minutes
        ):
            return False
    return True


def _plan_opening_window(
    stop: dict[str, Any],
) -> tuple[float | None, float | None, str]:
    start_key, start_value = _first_plan_field(
        stop,
        "opening_start",
        "window_start",
        "start_time",
        "earliest_start",
        "open_time",
    )
    end_key, end_value = _first_plan_field(
        stop,
        "opening_end",
        "window_end",
        "latest_start",
        "close_time",
    )
    start = _plan_clock_minute(start_value)
    end = _plan_clock_minute(end_value)
    if start_key is None and end_key is None:
        return None, None, "unavailable"
    return (
        start,
        end,
        f"plan_stop_fields:{start_key or 'none'}:{end_key or 'none'}",
    )


def _first_plan_field(
    stop: dict[str, Any],
    *keys: str,
) -> tuple[str | None, Any]:
    for key in keys:
        value = stop.get(key)
        if value is not None and str(value).strip():
            return key, value
    return None, None


def _plan_clock_minute(value: Any) -> float | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip()
    try:
        if ":" in text:
            hours, minutes = text.split(":", 1)
            result = int(hours) * 60 + int(minutes[:2])
        else:
            result = int(float(text))
    except (TypeError, ValueError):
        return None
    return float(result)


def _valid_clock(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value) is not None
    )


def _clock_minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def _valid_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_nonnegative_finite(value: Any) -> bool:
    return _valid_finite_number(value) and float(value) >= 0


def _valid_clock_minute_number(value: Any) -> bool:
    return _valid_nonnegative_finite(value) and float(value) < 1440


def _valid_duration_change(
    value: Any,
    default_visit_minutes: float,
    cost_policy: dict[str, Any],
) -> bool:
    fields = {
        "stop_id",
        "day",
        "from_constraint",
        "to_constraint",
        "from_minutes",
        "to_minutes",
        "from_source",
        "to_source",
        "accounting_from_minutes",
        "accounting_to_minutes",
        "accounting_from_source",
        "accounting_to_source",
        "delta_minutes",
        "owner_strength",
        "cost",
    }
    if not isinstance(value, dict) or set(value) != fields:
        return False
    to_constraint = value.get("to_constraint")
    if not _canonical_duration_record(to_constraint):
        return False
    to_minutes = value.get("to_minutes")
    if not duration_satisfies(to_minutes, to_constraint):
        return False
    if (
        value.get("to_minutes") != to_minutes
        or value.get("to_source") != "visit_duration_minutes"
        or value.get("accounting_to_minutes") != to_minutes
        or value.get("accounting_to_source") != "visit_duration_minutes"
    ):
        return False
    from_constraint = value.get("from_constraint")
    from_minutes = value.get("from_minutes")
    from_source = value.get("from_source")
    accounting_from = value.get("accounting_from_minutes")
    accounting_source = value.get("accounting_from_source")
    if from_constraint is None and from_minutes is None:
        if (
            from_source != "unavailable"
            or accounting_from != default_visit_minutes
            or accounting_source != "configured_evaluator_default"
        ):
            return False
    else:
        if from_constraint is not None and not _canonical_duration_record(from_constraint):
            return False
        if (
            not _valid_duration_minutes(from_minutes)
            or from_source
            not in {
                "visit_duration_minutes",
                "duration_minutes",
                "service_minutes",
                "dwell_minutes",
            }
            or accounting_from != from_minutes
            or accounting_source != from_source
        ):
            return False
        if from_constraint is not None and not duration_satisfies(from_minutes, from_constraint):
            return False
    expected_delta = to_minutes - float(accounting_from)
    strength_weights = cost_policy["constraint_strength_weights"]
    owner_strength = value.get("owner_strength")
    if owner_strength not in strength_weights:
        return False
    expected_cost = (
        cost_policy["base_change_cost"] * strength_weights[owner_strength] * max(1.0, abs(expected_delta) / 60.0)
    )
    return (
        value.get("delta_minutes") == expected_delta
        and isinstance(value.get("stop_id"), str)
        and bool(value["stop_id"])
        and isinstance(value.get("day"), int)
        and not isinstance(value.get("day"), bool)
        and value.get("cost") == expected_cost
    )


def _valid_duration_cost_policy(value: Any) -> bool:
    return value == {
        "base_change_cost": 0.25,
        "formula": "base_times_strength_weight_times_max_1_abs_delta_minutes_over_60",
        "constraint_strength_weights": {
            "": 1.0,
            "locked": 1000.0,
            "booked": 500.0,
            "hard": 100.0,
            "strong": 50.0,
            "soft": 10.0,
            "weak": 5.0,
            "preference": 1.0,
            "test_only": 0.0,
        },
    }


def _canonical_duration_record(value: Any) -> bool:
    try:
        canonical_duration_constraint(value)
        return True
    except ValueError:
        return False


def _valid_duration_minutes(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 15 <= float(value) <= 480
    )
