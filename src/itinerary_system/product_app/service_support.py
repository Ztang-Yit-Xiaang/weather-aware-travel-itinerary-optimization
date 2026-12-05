"""Errors and small helpers shared by the product service and its mixins."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .map_interactions import SnapPreviewV1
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
from .proposal_integrity import (  # noqa: F401  (re-exported: callers import these from here)
    _attach_role_proposal_integrity,
    _draft_content_hash,
    _replay_direct_certificate_with_persisted_timestamp,
    _replay_role_certificate_with_persisted_timestamp,
    _verify_role_proposal_integrity,
)
from .workspace import WorkspaceError

if TYPE_CHECKING:
    from .config import ProductRuntimeConfig


def _over_time_limit_message(findings: Any) -> str | None:
    """Explain a move the solver rejected because a day becomes too long."""
    days = sorted(
        {
            int(day)
            for finding in findings or ()
            if isinstance(finding, dict)
            for day in finding.get("days_over_time_limit") or ()
        }
    )
    if not days:
        return None
    label = ", ".join(f"Day {day}" for day in days)
    minutes = next(
        (
            int(finding["daily_limit_minutes"])
            for finding in findings or ()
            if isinstance(finding, dict) and isinstance(finding.get("daily_limit_minutes"), int)
        ),
        None,
    )
    limit = (
        "the daily time limit"
        if minutes is None
        else (
            f"the daily limit of {minutes // 60} hours"
            if minutes % 60 == 0
            else f"the daily limit of {minutes} minutes"
        )
    )
    return (
        f"Not possible: with this change, {label} would take longer than {limit} "
        "(driving plus visits) in every stop order. Choose another day for the stop. "
        "The accepted itinerary remains active."
    )


def _parent_stops_by_id(parent_plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Plan stop records carry their id as stop_id or poi_id."""

    return {
        str(stop.get("stop_id") or stop.get("poi_id")): stop
        for stop in parent_plan.get("selected_stops") or ()
        if isinstance(stop, dict) and (stop.get("stop_id") or stop.get("poi_id"))
    }


def _unsafe_stop_fixes(
    certificate: dict[str, Any],
    parent_plan: dict[str, Any],
    candidates: dict[str, Any],
    operations: Any,
) -> list[dict[str, Any]]:
    """Offer one registered replacement for each stop that failed the weather check.

    The offer names the same first registered candidate that "you choose" picks
    in chat. Stops the draft already edits, and candidates it already uses, are
    left out, so applying every offer never conflicts with the draft.
    """

    stops = _parent_stops_by_id(parent_plan)
    day_by_stop = {
        stop_id: stop["day"]
        for stop_id, stop in stops.items()
        if isinstance(stop.get("day"), int) and not isinstance(stop.get("day"), bool)
    }
    touched = {str(row.get("target")) for row in operations or () if isinstance(row, dict)}
    used = {
        str(value)
        for row in operations or ()
        if isinstance(row, dict)
        for value in (row.get("target"), (row.get("parameters") or {}).get("candidate_id"))
        if value
    }
    fixes: list[dict[str, Any]] = []
    for failure in certificate.get("failures") or ():
        if not isinstance(failure, dict) or failure.get("code") != "weather_infeasible":
            continue
        for ref in failure.get("evidence_refs") or ():
            stop_id = str(ref)
            if stop_id not in stops or stop_id not in day_by_stop or stop_id in touched:
                continue
            if any(fix["stop_id"] == stop_id for fix in fixes):
                continue
            candidate = next(
                (
                    item
                    for item in sorted(candidates.values(), key=lambda value: value.candidate_id)
                    if item.replaced_stop_id == stop_id
                    and item.candidate_id not in stops
                    and item.candidate_id not in used
                    and all(fix["candidate_id"] != item.candidate_id for fix in fixes)
                ),
                None,
            )
            if candidate is None:
                continue
            stop = stops[stop_id]
            fixes.append(
                {
                    "stop_id": stop_id,
                    "stop_name": str(stop.get("attraction_name") or stop.get("name") or stop_id),
                    "day": day_by_stop[stop_id],
                    "candidate_id": candidate.candidate_id,
                    "candidate_name": str(candidate.label or candidate.candidate_id),
                }
            )
    return fixes


def _ineligible_message(
    certificate: dict[str, Any],
    parent_plan: dict[str, Any],
    fixes: list[dict[str, Any]] | None = None,
) -> str:
    """Say which check failed, so the user knows what to change next."""

    names = {
        stop_id: str(stop.get("attraction_name") or stop.get("name") or stop_id)
        for stop_id, stop in _parent_stops_by_id(parent_plan).items()
    }
    reasons = []
    for failure in (certificate.get("failures") or ())[:3]:
        if not isinstance(failure, dict):
            continue
        refs = [names.get(str(ref), str(ref).replace("_", " ")) for ref in failure.get("evidence_refs") or ()]
        if failure.get("code") == "weather_infeasible" and refs:
            reasons.append(f"{', '.join(refs)} is still marked unsafe for the forecast weather")
        else:
            reasons.append(str(failure.get("message") or failure.get("code") or "a required check failed").rstrip("."))
    base = "The evaluated child did not pass the required checks. The accepted itinerary remains active."
    if not reasons:
        return base
    hint = (
        " Your change is kept in the draft. Choose "
        + " or ".join(f'"Also replace {fix["stop_name"]} with {fix["candidate_name"]}"' for fix in fixes)
        + " to preview both changes together."
        if fixes
        else " Replace that stop as well (for example, ask to replace it with a registered alternative), then preview again."
        if any(f.get("code") == "weather_infeasible" for f in certificate.get("failures") or () if isinstance(f, dict))
        else ""
    )
    return f"Not eligible: {'; '.join(reasons)}.{hint} The accepted itinerary remains active."


class CopilotServiceError(ValueError):
    """Stable, secret-free orchestration failure returned by the API."""

    def __init__(self, code: str, status_code: int) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


@dataclass
class _StoredSnapPreview:
    preview: SnapPreviewV1
    session_id: str
    session_revision: int
    accepted_plan_id: str
    selected_day: int
    route_leg_id: str
    predecessor_id: str
    successor_id: str
    travel_mode: str
    operation_intent: str
    target_waypoint_id: str | None
    expires_at: datetime
    consumed: bool = False


def _weekly_spend_budget(runtime_config: ProductRuntimeConfig) -> Any:
    """The shared weekly cap on paid model spend, or None when the configuration sets no cap."""
    limit = getattr(runtime_config, "openai_weekly_budget_usd", None)
    if limit is None:
        return None
    from .provider_spend import WeeklySpendBudget

    return WeeklySpendBudget(runtime_config.state_root / "provider_budget" / "openai-spend.json", limit_usd=limit)


def _route_projection(plan: dict[str, Any]) -> dict[str, Any]:
    stops = []
    for stop in plan.get("selected_stops") or ():
        if not isinstance(stop, dict):
            return {}
        stops.append(
            {
                "stop_id": str(stop.get("stop_id") or stop.get("poi_id") or ""),
                "day": stop.get("day"),
                "order": stop.get("order"),
                "latitude": stop.get("latitude"),
                "longitude": stop.get("longitude"),
            }
        )
    return {
        "sequence": list(plan.get("sequence") or ()),
        "selected_stops": stops,
        "lodging_assignments": dict(plan.get("lodging_assignments") or {}),
    }


def _relineage_geography_plan(
    source: dict[str, Any],
    child: dict[str, Any],
) -> dict[str, Any]:
    plan = deepcopy(source)
    source_plan_id = str(plan.get("plan_id") or "")
    child_plan_id = str(child.get("plan_id") or "")
    child_hash = str(child.get("content_hash") or "")
    plan["plan_id"] = child_plan_id
    plan["content_hash"] = child_hash
    role_by_stop: dict[str, tuple[str | None, str]] = {}
    for stop in child.get("selected_stops") or ():
        if not isinstance(stop, dict):
            raise WorkspaceError("draft_geography_evidence_mismatch", 409)
        stop_id = str(stop.get("stop_id") or stop.get("poi_id") or "")
        role = stop.get("itinerary_role")
        source = stop.get("itinerary_role_source")
        if role is None:
            if source not in {None, "unavailable"}:
                raise WorkspaceError("draft_geography_evidence_mismatch", 409)
            source = "unavailable"
        elif role not in ALL_ROLE_VALUES or source != "user_declared_itinerary_role":
            raise WorkspaceError("draft_geography_evidence_mismatch", 409)
        role_by_stop[stop_id] = (role, source)
    for collection_name in ("stops", "route_path", "validated_legs", "gaps"):
        for feature in plan[collection_name]["features"]:
            feature_id = str(feature.get("id") or "")
            if source_plan_id and feature_id.startswith(f"{source_plan_id}:"):
                feature["id"] = f"{child_plan_id}:{feature_id.removeprefix(f'{source_plan_id}:')}"
            feature["properties"]["plan_id"] = child_plan_id
            feature["properties"]["content_hash"] = child_hash
            requirement_id = str(feature["properties"].get("requirement_id") or "")
            if source_plan_id and requirement_id.startswith(f"{source_plan_id}:"):
                feature["properties"]["requirement_id"] = (
                    f"{child_plan_id}:{requirement_id.removeprefix(f'{source_plan_id}:')}"
                )
            if collection_name == "stops":
                stop_id = str(feature["properties"].get("stop_id") or "")
                role, source = role_by_stop.get(stop_id, (None, "unavailable"))
                feature["properties"]["itinerary_role"] = role
                feature["properties"]["itinerary_role_source"] = source
    return plan


def _route_endpoint(value: Any) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise WorkspaceError("selected_route_segment_invalid", 409)
    longitude, latitude = value
    if (
        isinstance(longitude, bool)
        or isinstance(latitude, bool)
        or not isinstance(longitude, (int, float))
        or not isinstance(latitude, (int, float))
        or not math.isfinite(float(longitude))
        or not math.isfinite(float(latitude))
        or not -180 <= float(longitude) <= 180
        or not -90 <= float(latitude) <= 90
    ):
        raise WorkspaceError("selected_route_segment_invalid", 409)
    return float(latitude), float(longitude)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
