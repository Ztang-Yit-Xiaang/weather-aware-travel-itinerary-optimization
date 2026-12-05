"""Stop indexing, ownership-strength lookups and clock helpers used by compute_plan_diff."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any

from ..research_artifacts import PlanArtifactV2
from .models import (
    OwnedConstraint,
    OwnershipPolicy,
    StopChange,
    active_owned_constraints,
    canonical_duration_constraint,
    duration_satisfies,
)


@dataclass(frozen=True)
class _PlanStop:
    stop_id: str
    day: int | None
    order: int | None
    start_time: str | None
    end_time: str | None
    lodging_id: str | None
    route_id: str | None
    duration_constraint: dict[str, Any] | None
    duration_minutes: float | None
    duration_source: str
    time_window_constraint: dict[str, Any] | None
    itinerary_role: str | None
    itinerary_role_source: str


_STOP_ROLES = frozenset(
    {
        "attraction",
        "activity",
        "meal",
        "lodging",
        "transport_hub",
        "rest_stop",
        "scenic_stop",
        "route_waypoint",
        "origin",
        "destination",
    }
)


def _waive_same_day_replacements(added_stops: list[StopChange], deleted_stops: list[StopChange]) -> list[StopChange]:
    """Price a same-day replacement as one change: the deletion keeps its cost, the add is free.

    On each day, as many added stops as there are stops deleted from that (parent) day are
    waived, the most expensive first (ties by stop id), so the result does not depend on
    which deleted stop an add is said to replace.
    """
    deleted_by_day: dict[int | None, int] = {}
    for change in deleted_stops:
        deleted_by_day[change.day] = deleted_by_day.get(change.day, 0) + 1
    waived: set[str] = set()
    for day, count in deleted_by_day.items():
        same_day = sorted(
            (c for c in added_stops if c.day == day and day is not None), key=lambda c: (-c.cost, c.stop_id)
        )
        waived.update(change.stop_id for change in same_day[:count])
    return [replace(change, cost=0.0) if change.stop_id in waived else change for change in added_stops]


def _validate_compatible(parent: PlanArtifactV2, child: PlanArtifactV2) -> None:
    if parent.catalog_snapshot_id != child.catalog_snapshot_id:
        raise ValueError("parent and child plans must share catalog_snapshot_id")
    if parent.context_snapshot_id != child.context_snapshot_id:
        raise ValueError("parent and child plans must share context_snapshot_id")


def _plan_stop_index(plan: PlanArtifactV2) -> dict[str, _PlanStop]:
    day_assignments = {str(stop_id): day for stop_id, day in plan.day_assignments.items()}
    raw_days = {
        _stop_id(stop, index): _coerce_int(stop.get("day")) for index, stop in enumerate(plan.selected_stops, 1)
    }
    sequence_order: dict[str, int] = {}
    day_counts: dict[int | None, int] = {}
    for stop_id in plan.sequence:
        key = str(stop_id)
        day = raw_days.get(key)
        if day is None:
            day = _coerce_int(day_assignments.get(key))
        day_counts[day] = day_counts.get(day, 0) + 1
        sequence_order[key] = day_counts[day]
    stops: dict[str, _PlanStop] = {}
    for index, raw_stop in enumerate(plan.selected_stops, start=1):
        stop = dict(raw_stop)
        duration_constraint, duration_minutes, duration_source = _duration_state(stop)
        itinerary_role, itinerary_role_source = _itinerary_role_state(stop)
        stop_id = _stop_id(stop, index)
        day = _coerce_int(stop.get("day"))
        if day is None and stop_id in day_assignments:
            day = _coerce_int(day_assignments[stop_id])
        order = _coerce_int(
            stop.get("stop_order")
            or stop.get("order")
            or stop.get("route_sequence_index")
            or stop.get("visit_order")
            or sequence_order.get(stop_id)
        )
        stops[stop_id] = _PlanStop(
            stop_id=stop_id,
            day=day,
            order=order,
            start_time=_clean_text(
                _first_nonempty(stop, "start_time", "arrival_time", "window_start", "scheduled_start")
            ),
            end_time=_clean_text(_first_nonempty(stop, "end_time", "departure_time", "window_end", "scheduled_end")),
            lodging_id=_clean_text(
                _first_nonempty(stop, "lodging_id", "hotel_id", "overnight_lodging_id", "overnight_city")
            ),
            route_id=_clean_text(_first_nonempty(stop, "route_id", "road_route_id")),
            duration_constraint=duration_constraint,
            duration_minutes=duration_minutes,
            duration_source=duration_source,
            time_window_constraint=_time_window_constraint(stop.get("time_window_constraint")),
            itinerary_role=itinerary_role,
            itinerary_role_source=itinerary_role_source,
        )
    return stops


def _duration_constraint(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    return canonical_duration_constraint(value)


def _time_window_constraint(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    fields = (
        "schema_version",
        "earliest_arrival",
        "latest_departure",
        "early_arrival_policy",
        "latest_departure_semantics",
    )
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("time_window_constraint must be canonical or null")
    earliest = value.get("earliest_arrival")
    latest = value.get("latest_departure")
    if (
        value.get("schema_version") != "stop-time-window-constraint-v1"
        or value.get("early_arrival_policy") != "wait_until_earliest_arrival"
        or value.get("latest_departure_semantics") != "departure_after_visit"
        or (earliest is None and latest is None)
        or not _valid_clock(earliest)
        or not _valid_clock(latest)
        or (earliest is not None and latest is not None and _clock_minutes(earliest) > _clock_minutes(latest))
    ):
        raise ValueError("time_window_constraint must be canonical or null")
    return {field: value[field] for field in fields}


def _valid_clock(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value) is not None
    )


def _clock_minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def _duration_state(
    stop: dict[str, Any],
) -> tuple[dict[str, Any] | None, float | None, str]:
    constraint = _duration_constraint(stop.get("duration_constraint"))
    values: list[tuple[str, float]] = []
    for key in ("visit_duration_minutes", "duration_minutes", "service_minutes", "dwell_minutes"):
        value = stop.get(key)
        if value is None:
            continue
        if not _valid_duration_number(value):
            raise ValueError(f"{key} must be a finite number from 15 to 480")
        values.append((key, float(value)))
    if len({minutes for _, minutes in values}) > 1:
        raise ValueError("duration scalar aliases disagree")
    if constraint is not None and (not values or not duration_satisfies(values[0][1], constraint)):
        raise ValueError("duration_constraint and scalar duration disagree")
    if not values:
        return constraint, None, "unavailable"
    return constraint, values[0][1], values[0][0]


def _valid_duration_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 15 <= float(value) <= 480
    )


def _accounting_duration(stop: _PlanStop, default_visit_minutes: float | None) -> tuple[float | None, str]:
    if stop.duration_minutes is not None:
        return stop.duration_minutes, stop.duration_source
    if default_visit_minutes is not None:
        return float(default_visit_minutes), "configured_evaluator_default"
    return None, "unavailable"


def _ownership_duration_value(
    constraint: dict[str, Any] | None,
    minutes: float | None,
) -> dict[str, Any] | None:
    if minutes is None:
        return dict(constraint) if constraint is not None else None
    if not float(minutes).is_integer():
        raise ValueError("relation-specific duration ownership requires integer minutes")
    exact_minutes = int(minutes)
    return {
        "mode": "exact",
        "preferred_minutes": exact_minutes,
        "minimum_minutes": exact_minutes,
        "maximum_minutes": exact_minutes,
    }


def _lodging_by_day(plan: PlanArtifactV2, stops: dict[str, _PlanStop]) -> dict[int, str]:
    lodging: dict[int, str] = {}
    for day, lodging_id in plan.lodging_assignments.items():
        coerced_day = _coerce_int(day)
        if coerced_day is not None and str(lodging_id).strip():
            lodging[coerced_day] = str(lodging_id)
    for stop in stops.values():
        if stop.day is not None and stop.lodging_id:
            lodging.setdefault(stop.day, stop.lodging_id)
    return lodging


def _route_by_day(plan: PlanArtifactV2, stops: dict[str, _PlanStop]) -> dict[int, str]:
    routes = {int(day): str(route_id) for day, route_id in plan.route_ids_by_day.items() if str(route_id).strip()}
    for stop in stops.values():
        if stop.day is not None and stop.route_id:
            routes.setdefault(stop.day, stop.route_id)
    return routes


def _legacy_constraint_strength_by_target(plan: PlanArtifactV2) -> dict[str, str]:
    """Preserve pre-v5 lodging/road cost behavior outside migrated relations."""

    strengths: dict[str, str] = {}
    try:
        constraints = active_owned_constraints(tuple(dict(record) for record in plan.owned_constraints))
    except Exception:
        constraints = ()
    for constraint in constraints:
        target = constraint.target_id
        current = strengths.get(target)
        if current is None or _strength_rank(constraint) > _strength_rank(current):
            strengths[target] = constraint.strength.value
    return strengths


def _changed_attribute_keys(
    parent_stops: dict[str, _PlanStop],
    child_stops: dict[str, _PlanStop],
) -> frozenset[tuple[str, str]]:
    keys: set[tuple[str, str]] = {(stop_id, "existence") for stop_id in set(parent_stops) ^ set(child_stops)}
    for stop_id in sorted(set(parent_stops) & set(child_stops)):
        parent = parent_stops[stop_id]
        child = child_stops[stop_id]
        if parent.day != child.day:
            keys.add((stop_id, "day"))
        if parent.start_time != child.start_time:
            keys.add((stop_id, "start_time"))
        if parent.end_time != child.end_time:
            keys.add((stop_id, "end_time"))
        if (
            parent.duration_constraint != child.duration_constraint
            or parent.duration_minutes != child.duration_minutes
            or parent.duration_source != child.duration_source
        ):
            keys.add((stop_id, "duration"))
        if parent.time_window_constraint != child.time_window_constraint:
            keys.add((stop_id, "time_window"))
        if parent.order != child.order:
            keys.add((stop_id, "order"))
        if parent.itinerary_role != child.itinerary_role or parent.itinerary_role_source != child.itinerary_role_source:
            keys.add((stop_id, "role"))
    return frozenset(keys)


def _role_constraint_strength_by_target(plan: PlanArtifactV2) -> dict[str, str]:
    strengths: dict[str, str] = {}
    try:
        constraints = active_owned_constraints(tuple(dict(record) for record in plan.owned_constraints))
    except Exception:
        constraints = ()
    for constraint in constraints:
        if not _is_role_scoped_constraint(constraint):
            continue
        if not isinstance(constraint.value, str) or constraint.value not in _STOP_ROLES:
            raise ValueError("role-scoped constraint value is invalid")
        target = constraint.target_id
        current = strengths.get(target)
        if current is None or _strength_rank(constraint) > _strength_rank(current):
            strengths[target] = constraint.strength.value
    return strengths


def _is_role_scoped_constraint(constraint: OwnedConstraint) -> bool:
    if constraint.scope.value not in {"stop", "poi"}:
        return False
    relation = constraint.relation.strip().lower()
    return relation in {
        "role",
        "itinerary_role",
        "role_equals",
        "set_role",
        "attribute:role",
    }


def _itinerary_role_state(stop: dict[str, Any]) -> tuple[str | None, str]:
    value = stop.get("itinerary_role")
    if value is None:
        if stop.get("itinerary_role_source") not in {None, "unavailable"}:
            raise ValueError("missing itinerary_role cannot claim an explicit role source")
        return None, "unavailable"
    if (
        not isinstance(value, str)
        or value not in _STOP_ROLES
        or stop.get("itinerary_role_source") != "user_declared_itinerary_role"
    ):
        raise ValueError("explicit itinerary_role requires the closed vocabulary and user source")
    return value, "user_declared_itinerary_role"


def _owner_strength(
    target_id: str,
    strengths_by_target: dict[str, str],
    policy: OwnershipPolicy,
    *,
    fallback_targets: tuple[str | None, ...] = (),
) -> str:
    candidates = (target_id, *tuple(target for target in fallback_targets if target))
    best = ""
    best_weight = 0.0
    for target in candidates:
        strength = strengths_by_target.get(str(target), "")
        weight = policy.weight_for_strength(strength)
        if strength and weight >= best_weight:
            best = strength
            best_weight = weight
    return best


def day_owner_strength(
    kind: str,
    day: Any,
    parent_id: str | None,
    strengths_by_target: dict[str, str],
    policy: OwnershipPolicy,
) -> str:
    """Strongest owner of one day's lodging or route change.

    The day target (``lodging:3``), the day itself and the parent's lodging or route ID are
    read. The child's new ID is not read: a change costs what the parent gives up, and moving
    into an owned hotel or road gives up nothing. The repair MILP prices with this function too.
    """
    return _owner_strength(f"{kind}:{day}", strengths_by_target, policy, fallback_targets=(str(day), parent_id))


def _change_cost(change_type: str, owner_strength: str, policy: OwnershipPolicy) -> float:
    return float(policy.weight_for_change(change_type) * policy.weight_for_strength(owner_strength))


def _strength_rank(constraint_or_strength: OwnedConstraint | str) -> float:
    policy = OwnershipPolicy()
    if isinstance(constraint_or_strength, OwnedConstraint):
        return policy.weight_for_strength(constraint_or_strength.strength)
    return policy.weight_for_strength(constraint_or_strength)


def _all_days(
    parent_stops: dict[str, _PlanStop],
    child_stops: dict[str, _PlanStop],
    parent_lodging: dict[int, str],
    child_lodging: dict[int, str],
    parent_routes: dict[int, str],
    child_routes: dict[int, str],
) -> set[int]:
    days = {day for day in parent_lodging | child_lodging | parent_routes | child_routes}
    days.update(stop.day for stop in parent_stops.values() if stop.day is not None)
    days.update(stop.day for stop in child_stops.values() if stop.day is not None)
    return days


def _stop_id(stop: dict[str, Any], index: int) -> str:
    value = _first_nonempty(stop, "stop_id", "poi_id", "attraction_id", "attraction_name", "name", "poi", "stop_name")
    return str(value).strip() if value else f"stop_{index}"


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except Exception:
        return None


def _first_nonempty(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _add_day(days: set[int], day: int | None) -> None:
    if day is not None:
        days.add(day)


def _time_delta_minutes(parent_time: str | None, child_time: str | None) -> float:
    parent_minutes = _parse_minutes(parent_time)
    child_minutes = _parse_minutes(child_time)
    if parent_minutes is None or child_minutes is None:
        return 0.0
    return float(child_minutes - parent_minutes)


def _parse_minutes(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if ":" in text:
            hours, minutes = text.split(":", 1)
            return int(hours) * 60 + int(minutes[:2])
        return int(float(text))
    except Exception:
        return None
