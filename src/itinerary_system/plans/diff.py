"""Typed parent/child plan diff utilities."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..research_artifacts import PlanArtifactV2, stable_content_hash
from .attribute_ownership import (
    AttributeOwnershipResolution,
    attribute_ownership_rows,
    build_attribute_ownership_evidence,
    ownership_change_evidence,
    resolve_attribute_ownership,
)
from .diff_support import (  # noqa: F401  (re-exported: callers import these from here)
    _STOP_ROLES,
    _accounting_duration,
    _add_day,
    _all_days,
    _change_cost,
    _changed_attribute_keys,
    _clean_text,
    _clock_minutes,
    _coerce_int,
    _duration_constraint,
    _duration_state,
    _first_nonempty,
    _is_role_scoped_constraint,
    _itinerary_role_state,
    _legacy_constraint_strength_by_target,
    _lodging_by_day,
    _owner_strength,
    _ownership_duration_value,
    _parse_minutes,
    _plan_stop_index,
    _PlanStop,
    _role_constraint_strength_by_target,
    _route_by_day,
    _stop_id,
    _strength_rank,
    _time_delta_minutes,
    _time_window_constraint,
    _valid_clock,
    _valid_duration_number,
    _validate_compatible,
    _waive_same_day_replacements,
    day_owner_strength,
)
from .models import (
    DayMove,
    DurationChange,
    LodgingChange,
    OrderChange,
    OwnershipPolicy,
    PlanDiff,
    RoadChange,
    RoleChange,
    StopChange,
    TimeShift,
    TimeWindowChange,
)


class PlanDiffBuilder:
    """Compute typed plan changes with deterministic ownership-weighted cost."""

    def __init__(
        self,
        ownership_policy: OwnershipPolicy | None = None,
        *,
        default_visit_minutes: float | None = None,
        allow_snapshot_transition: bool = False,
    ) -> None:
        if default_visit_minutes is not None and not _valid_duration_number(default_visit_minutes):
            raise ValueError("default_visit_minutes must be a finite number from 15 to 480")
        self.allow_snapshot_transition = allow_snapshot_transition
        self.ownership_policy = ownership_policy or OwnershipPolicy()
        self.default_visit_minutes = float(default_visit_minutes) if default_visit_minutes is not None else None

    def diff(self, parent: PlanArtifactV2, child: PlanArtifactV2) -> PlanDiff:
        return compute_plan_diff(
            parent,
            child,
            self.ownership_policy,
            default_visit_minutes=self.default_visit_minutes,
            allow_snapshot_transition=self.allow_snapshot_transition,
        )

    def weighted_cost(self, diff: PlanDiff) -> float:
        return float(diff.weighted_edit_cost)

    def unchanged_days(self, diff: PlanDiff) -> tuple[int, ...]:
        return diff.unchanged_days


def build_attribute_diff_context(
    parent: PlanArtifactV2,
    *,
    default_visit_minutes: float,
) -> dict[str, Any]:
    """Project the accepted artifact through the same normalization as its diff.

    This is renderer validation input, not a second plan or permission verdict.
    """
    policy = OwnershipPolicy()
    stops = _plan_stop_index(parent)
    constraints = attribute_ownership_rows(parent.owned_constraints, include_role=True)
    payload = {
        "schema_version": "accepted-attribute-diff-context-v1",
        "parent_plan_id": parent.plan_id,
        "parent_plan_content_hash": parent.content_hash,
        "owned_constraints": list(parent.owned_constraints),
        "attribute_constraints": sorted(
            (row for rows in constraints.values() for row in rows),
            key=lambda row: row["constraint_id"],
        ),
        "stops": [asdict(stops[key]) for key in sorted(stops)],
        "route_ids_by_day": {str(day): route for day, route in _route_by_day(parent, stops).items()},
        "default_visit_minutes": float(default_visit_minutes),
        "ownership_policy": {
            "change_type_weights": dict(policy.change_type_weights),
            "constraint_strength_weights": dict(policy.constraint_strength_weights),
        },
    }
    return {**payload, "content_hash": stable_content_hash(payload)}


def compute_plan_diff(
    parent: PlanArtifactV2,
    child: PlanArtifactV2,
    policy: OwnershipPolicy | None = None,
    *,
    default_visit_minutes: float | None = None,
    allow_snapshot_transition: bool = False,
) -> PlanDiff:
    """Compute added/deleted stops, moves, ordering, lodging, and road changes."""

    policy = policy or OwnershipPolicy()
    if default_visit_minutes is not None and not _valid_duration_number(default_visit_minutes):
        raise ValueError("default_visit_minutes must be a finite number from 15 to 480")
    if default_visit_minutes is not None:
        default_visit_minutes = float(default_visit_minutes)
    if allow_snapshot_transition:
        if child.parent_plan_id != parent.plan_id or not all(
            (
                parent.catalog_snapshot_id,
                child.catalog_snapshot_id,
                parent.context_snapshot_id,
                child.context_snapshot_id,
            )
        ):
            raise ValueError("snapshot transition requires explicit parent-child lineage")
    else:
        _validate_compatible(parent, child)
    parent_stops = _plan_stop_index(parent)
    child_stops = _plan_stop_index(child)
    changed_attribute_keys = _changed_attribute_keys(parent_stops, child_stops)
    attribute_ownership = resolve_attribute_ownership(
        parent,
        child,
        changed_attribute_keys,
    )
    legacy_parent_strengths = _legacy_constraint_strength_by_target(parent)
    legacy_child_strengths = _legacy_constraint_strength_by_target(child)
    parent_role_strengths = _role_constraint_strength_by_target(parent)
    child_role_strengths = _role_constraint_strength_by_target(child)

    added_stops: list[StopChange] = []
    deleted_stops: list[StopChange] = []
    day_moves: list[DayMove] = []
    time_shifts: list[TimeShift] = []
    duration_changes: list[DurationChange] = []
    time_window_changes: list[TimeWindowChange] = []
    role_changes: list[RoleChange] = []
    reorder_changes: list[OrderChange] = []
    lodging_changes: list[LodgingChange] = []
    road_changes: list[RoadChange] = []
    affected_days: set[int] = set()

    for stop_id in sorted(set(child_stops) - set(parent_stops)):
        stop = child_stops[stop_id]
        owner_strength = attribute_ownership.strength_for(stop_id, ("existence",), policy)
        cost = _change_cost("added_stop", owner_strength, policy)
        added_stops.append(
            StopChange(stop_id=stop.stop_id, day=stop.day, order=stop.order, owner_strength=owner_strength, cost=cost)
        )
        _add_day(affected_days, stop.day)

    for stop_id in sorted(set(parent_stops) - set(child_stops)):
        stop = parent_stops[stop_id]
        owner_strength = attribute_ownership.strength_for(stop_id, ("existence",), policy)
        cost = _change_cost("deleted_stop", owner_strength, policy)
        deleted_stops.append(
            StopChange(stop_id=stop.stop_id, day=stop.day, order=stop.order, owner_strength=owner_strength, cost=cost)
        )
        _add_day(affected_days, stop.day)

    added_stops = _waive_same_day_replacements(added_stops, deleted_stops)

    for stop_id in sorted(set(parent_stops) & set(child_stops)):
        parent_stop = parent_stops[stop_id]
        child_stop = child_stops[stop_id]

        if parent_stop.day != child_stop.day:
            owner_strength = attribute_ownership.strength_for(stop_id, ("day",), policy)
            cost = _change_cost("day_move", owner_strength, policy)
            day_moves.append(
                DayMove(
                    stop_id=stop_id,
                    from_day=parent_stop.day,
                    to_day=child_stop.day,
                    owner_strength=owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

        if parent_stop.start_time != child_stop.start_time or parent_stop.end_time != child_stop.end_time:
            changed_time_attributes = tuple(
                sorted(
                    attribute
                    for attribute, changed in (
                        ("start_time", parent_stop.start_time != child_stop.start_time),
                        ("end_time", parent_stop.end_time != child_stop.end_time),
                    )
                    if changed
                )
            )
            owner_strength = attribute_ownership.strength_for(stop_id, changed_time_attributes, policy)
            delta = _time_delta_minutes(parent_stop.start_time, child_stop.start_time)
            cost = _change_cost("time_shift", owner_strength, policy) * max(1.0, abs(delta) / 60.0)
            time_shifts.append(
                TimeShift(
                    stop_id=stop_id,
                    from_start=parent_stop.start_time,
                    to_start=child_stop.start_time,
                    from_end=parent_stop.end_time,
                    to_end=child_stop.end_time,
                    delta_minutes=delta,
                    owner_strength=owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

        if (
            parent_stop.duration_constraint != child_stop.duration_constraint
            or parent_stop.duration_minutes != child_stop.duration_minutes
            or parent_stop.duration_source != child_stop.duration_source
        ):
            owner_strength = attribute_ownership.strength_for(stop_id, ("duration",), policy)
            accounting_from, accounting_from_source = _accounting_duration(
                parent_stop,
                default_visit_minutes,
            )
            accounting_to, accounting_to_source = _accounting_duration(
                child_stop,
                default_visit_minutes,
            )
            delta = (
                float(accounting_to - accounting_from)
                if accounting_from is not None and accounting_to is not None
                else None
            )
            cost_scale = 1.0 if delta is None else max(1.0, abs(delta) / 60.0)
            cost = _change_cost("duration_change", owner_strength, policy) * cost_scale
            duration_changes.append(
                DurationChange(
                    stop_id=stop_id,
                    day=child_stop.day if child_stop.day is not None else parent_stop.day,
                    from_constraint=parent_stop.duration_constraint,
                    to_constraint=child_stop.duration_constraint,
                    from_minutes=parent_stop.duration_minutes,
                    to_minutes=child_stop.duration_minutes,
                    from_source=parent_stop.duration_source,
                    to_source=child_stop.duration_source,
                    accounting_from_minutes=accounting_from,
                    accounting_to_minutes=accounting_to,
                    accounting_from_source=accounting_from_source,
                    accounting_to_source=accounting_to_source,
                    delta_minutes=delta,
                    owner_strength=owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

        if parent_stop.time_window_constraint != child_stop.time_window_constraint:
            owner_strength = attribute_ownership.strength_for(stop_id, ("time_window",), policy)
            cost = _change_cost("time_window_change", owner_strength, policy)
            time_window_changes.append(
                TimeWindowChange(
                    stop_id=stop_id,
                    day=child_stop.day if child_stop.day is not None else parent_stop.day,
                    from_constraint=parent_stop.time_window_constraint,
                    to_constraint=child_stop.time_window_constraint,
                    from_earliest_arrival=(
                        parent_stop.time_window_constraint.get("earliest_arrival")
                        if parent_stop.time_window_constraint is not None
                        else None
                    ),
                    to_earliest_arrival=(
                        child_stop.time_window_constraint.get("earliest_arrival")
                        if child_stop.time_window_constraint is not None
                        else None
                    ),
                    from_latest_departure=(
                        parent_stop.time_window_constraint.get("latest_departure")
                        if parent_stop.time_window_constraint is not None
                        else None
                    ),
                    to_latest_departure=(
                        child_stop.time_window_constraint.get("latest_departure")
                        if child_stop.time_window_constraint is not None
                        else None
                    ),
                    owner_strength=owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

        if (
            parent_stop.itinerary_role != child_stop.itinerary_role
            or parent_stop.itinerary_role_source != child_stop.itinerary_role_source
        ):
            role_owner_strength = (
                attribute_ownership.strength_for(stop_id, ("role",), policy)
                if attribute_ownership.activated
                else _owner_strength(stop_id, {**parent_role_strengths, **child_role_strengths}, policy)
            )
            cost = _change_cost("role_change", role_owner_strength, policy)
            role_changes.append(
                RoleChange(
                    stop_id=stop_id,
                    day=(child_stop.day if child_stop.day is not None else parent_stop.day),
                    from_role=parent_stop.itinerary_role,
                    to_role=child_stop.itinerary_role,
                    from_source=parent_stop.itinerary_role_source,
                    to_source=child_stop.itinerary_role_source,
                    owner_strength=role_owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

        if parent_stop.order != child_stop.order:
            owner_strength = attribute_ownership.strength_for(stop_id, ("order",), policy)
            cost = _change_cost("order_change", owner_strength, policy)
            reorder_changes.append(
                OrderChange(
                    stop_id=stop_id,
                    day=child_stop.day if child_stop.day is not None else parent_stop.day,
                    from_order=parent_stop.order,
                    to_order=child_stop.order,
                    owner_strength=owner_strength,
                    cost=cost,
                )
            )
            _add_day(affected_days, parent_stop.day)
            _add_day(affected_days, child_stop.day)

    parent_lodging = _lodging_by_day(parent, parent_stops)
    child_lodging = _lodging_by_day(child, child_stops)
    for day in sorted(set(parent_lodging) | set(child_lodging)):
        if parent_lodging.get(day) == child_lodging.get(day):
            continue
        owner_strength = day_owner_strength(
            "lodging",
            day,
            parent_lodging.get(day),
            {**legacy_parent_strengths, **legacy_child_strengths},
            policy,
        )
        cost = _change_cost("lodging_change", owner_strength, policy)
        lodging_changes.append(
            LodgingChange(
                day=day,
                from_lodging_id=parent_lodging.get(day),
                to_lodging_id=child_lodging.get(day),
                owner_strength=owner_strength,
                cost=cost,
            )
        )
        affected_days.add(day)

    parent_routes = _route_by_day(parent, parent_stops)
    child_routes = _route_by_day(child, child_stops)
    for day in sorted(set(parent_routes) | set(child_routes)):
        if parent_routes.get(day) == child_routes.get(day):
            continue
        owner_strength = day_owner_strength(
            "route",
            day,
            parent_routes.get(day),
            {**legacy_parent_strengths, **legacy_child_strengths},
            policy,
        )
        cost = _change_cost("road_change", owner_strength, policy)
        road_changes.append(
            RoadChange(
                day=day,
                from_route_id=parent_routes.get(day),
                to_route_id=child_routes.get(day),
                owner_strength=owner_strength,
                cost=cost,
            )
        )
        affected_days.add(day)

    all_days = _all_days(parent_stops, child_stops, parent_lodging, child_lodging, parent_routes, child_routes)
    unchanged_days = tuple(sorted(day for day in all_days if day not in affected_days))
    weighted_edit_cost = float(
        sum(change.cost for change in added_stops)
        + sum(change.cost for change in deleted_stops)
        + sum(change.cost for change in day_moves)
        + sum(change.cost for change in time_shifts)
        + sum(change.cost for change in duration_changes)
        + sum(change.cost for change in time_window_changes)
        + sum(change.cost for change in role_changes)
        + sum(change.cost for change in reorder_changes)
        + sum(change.cost for change in lodging_changes)
        + sum(change.cost for change in road_changes)
    )
    priced = {
        "added_stops": added_stops,
        "deleted_stops": deleted_stops,
        "day_moves": day_moves,
        "time_shifts": time_shifts,
        "duration_changes": duration_changes,
        "time_window_changes": time_window_changes,
        "reorder_changes": reorder_changes,
        "lodging_changes": lodging_changes,
        "road_changes": road_changes,
        "role_changes": role_changes,
    }
    attribute_cost_changes = _attribute_cost_rows(attribute_ownership, policy, **priced)
    combined_attributes = sum(bool(changes) for changes in (duration_changes, time_window_changes, role_changes)) > 1
    mixed_ownership = attribute_ownership.activated and (combined_attributes or bool(role_changes))
    attribute_ownership_evidence = build_attribute_ownership_evidence(
        parent=parent,
        resolution=attribute_ownership,
        changes=tuple(attribute_cost_changes),
        policy=policy,
        mixed_attributes=mixed_ownership,
    )
    if attribute_ownership_evidence is not None:
        _check_attribute_costs(attribute_cost_changes, **priced)
    diff_payload = {
        "parent_plan_id": parent.plan_id,
        "child_plan_id": child.plan_id,
        "added": [change.to_record() for change in added_stops],
        "deleted": [change.to_record() for change in deleted_stops],
        "day_moves": [change.to_record() for change in day_moves],
        "time_shifts": [change.to_record() for change in time_shifts],
        "reorder": [change.to_record() for change in reorder_changes],
        "lodging": [change.to_record() for change in lodging_changes],
        "road": [change.to_record() for change in road_changes],
        "unchanged_days": unchanged_days,
        "weighted_edit_cost": weighted_edit_cost,
    }
    if duration_changes:
        diff_payload["duration_changes"] = [change.to_record() for change in duration_changes]
    if time_window_changes:
        diff_payload["time_window_changes"] = [change.to_record() for change in time_window_changes]
    if role_changes:
        diff_payload["role_changes"] = [change.to_record() for change in role_changes]
    if attribute_ownership_evidence is not None:
        diff_payload["attribute_ownership_evidence"] = attribute_ownership_evidence
    return PlanDiff(
        diff_id=f"diff_{stable_content_hash(diff_payload)}",
        parent_plan_id=parent.plan_id,
        child_plan_id=child.plan_id,
        added_stops=tuple(added_stops),
        deleted_stops=tuple(deleted_stops),
        day_moves=tuple(day_moves),
        time_shifts=tuple(time_shifts),
        reorder_changes=tuple(reorder_changes),
        lodging_changes=tuple(lodging_changes),
        road_changes=tuple(road_changes),
        unchanged_days=unchanged_days,
        weighted_edit_cost=weighted_edit_cost,
        duration_changes=tuple(duration_changes),
        time_window_changes=tuple(time_window_changes),
        role_changes=tuple(role_changes),
        attribute_ownership_evidence=attribute_ownership_evidence,
        schema_version=_schema_version(
            mixed_ownership=mixed_ownership,
            combined_attributes=combined_attributes,
            has_attribute_evidence=attribute_ownership_evidence is not None,
            has_role_changes=bool(role_changes),
            has_time_window_changes=bool(time_window_changes),
            has_duration_changes=bool(duration_changes),
        ),
    )


def _attribute_cost_rows(
    attribute_ownership: AttributeOwnershipResolution,
    policy: OwnershipPolicy,
    *,
    added_stops: list[StopChange],
    deleted_stops: list[StopChange],
    day_moves: list[DayMove],
    time_shifts: list[TimeShift],
    duration_changes: list[DurationChange],
    time_window_changes: list[TimeWindowChange],
    reorder_changes: list[OrderChange],
    lodging_changes: list[LodgingChange],
    road_changes: list[RoadChange],
    role_changes: list[RoleChange],
) -> list[dict[str, Any]]:
    """One ownership cost row per priced change, sorted by change kind, target and attributes."""
    attribute_cost_changes: list[dict[str, Any]] = []
    for change in added_stops:
        if change.cost == 0.0:
            continue  # a waived same-day replacement carries no cost row
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="added_stop",
                target_stop_id=change.stop_id,
                attributes=("existence",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"existence": False},
                after_value={"existence": True},
            )
        )
    for change in deleted_stops:
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="deleted_stop",
                target_stop_id=change.stop_id,
                attributes=("existence",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"existence": True},
                after_value={"existence": False},
            )
        )
    for change in day_moves:
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="day_move",
                target_stop_id=change.stop_id,
                attributes=("day",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"day": change.from_day},
                after_value={"day": change.to_day},
            )
        )
    for change in time_shifts:
        attributes = tuple(
            sorted(
                attribute
                for attribute, changed in (
                    ("start_time", change.from_start != change.to_start),
                    ("end_time", change.from_end != change.to_end),
                )
                if changed
            )
        )
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="time_shift",
                target_stop_id=change.stop_id,
                attributes=attributes,
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=max(1.0, abs(change.delta_minutes) / 60.0),
                before_value={
                    attribute: (change.from_start if attribute == "start_time" else change.from_end)
                    for attribute in attributes
                },
                after_value={
                    attribute: (change.to_start if attribute == "start_time" else change.to_end)
                    for attribute in attributes
                },
            )
        )
    for change in duration_changes:
        scale = 1.0 if change.delta_minutes is None else max(1.0, abs(change.delta_minutes) / 60.0)
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="duration_change",
                target_stop_id=change.stop_id,
                attributes=("duration",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=scale,
                before_value={
                    "duration": _ownership_duration_value(
                        change.from_constraint,
                        change.from_minutes,
                    )
                },
                after_value={
                    "duration": _ownership_duration_value(
                        change.to_constraint,
                        change.to_minutes,
                    )
                },
            )
        )
    for change in time_window_changes:
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="time_window_change",
                target_stop_id=change.stop_id,
                attributes=("time_window",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"time_window": change.from_constraint},
                after_value={"time_window": change.to_constraint},
            )
        )
    for change in reorder_changes:
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="order_change",
                target_stop_id=change.stop_id,
                attributes=("order",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"order": change.from_order},
                after_value={"order": change.to_order},
            )
        )
    for change in lodging_changes:
        if attribute_ownership.activated and change.owner_strength:
            raise ValueError("relation-specific attribute diff cannot bind legacy lodging ownership")
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="lodging_change",
                target_stop_id=f"lodging:{change.day}",
                attributes=("lodging",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"lodging": change.from_lodging_id},
                after_value={"lodging": change.to_lodging_id},
            )
        )
    for change in road_changes:
        if attribute_ownership.activated and change.owner_strength:
            raise ValueError("relation-specific attribute diff cannot bind legacy road ownership")
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="road_change",
                target_stop_id=f"route:{change.day}",
                attributes=("road",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"road": change.from_route_id},
                after_value={"road": change.to_route_id},
            )
        )
    for change in role_changes:
        attribute_cost_changes.append(
            ownership_change_evidence(
                change_kind="role_change",
                target_stop_id=change.stop_id,
                attributes=("role",),
                resolution=attribute_ownership,
                policy=policy,
                delta_scale=1.0,
                before_value={"role": change.from_role},
                after_value={"role": change.to_role},
            )
        )
    attribute_cost_changes.sort(
        key=lambda row: (
            str(row["change_kind"]),
            str(row["target_stop_id"]),
            tuple(row["attributes"]),
        )
    )
    return attribute_cost_changes


def _check_attribute_costs(
    attribute_cost_changes: list[dict[str, Any]],
    *,
    added_stops: list[StopChange],
    deleted_stops: list[StopChange],
    day_moves: list[DayMove],
    time_shifts: list[TimeShift],
    duration_changes: list[DurationChange],
    time_window_changes: list[TimeWindowChange],
    reorder_changes: list[OrderChange],
    lodging_changes: list[LodgingChange],
    road_changes: list[RoadChange],
    role_changes: list[RoleChange],
) -> None:
    """Refuse a diff whose ownership cost rows do not reproduce every change cost."""
    derived_costs = {
        (
            str(row["change_kind"]),
            str(row["target_stop_id"]),
        ): float(row["cost"])
        for row in attribute_cost_changes
    }
    actual_costs = {
        **{("added_stop", row.stop_id): row.cost for row in added_stops if row.cost != 0.0},
        **{("deleted_stop", row.stop_id): row.cost for row in deleted_stops},
        **{("day_move", row.stop_id): row.cost for row in day_moves},
        **{("time_shift", row.stop_id): row.cost for row in time_shifts},
        **{("duration_change", row.stop_id): row.cost for row in duration_changes},
        **{("time_window_change", row.stop_id): row.cost for row in time_window_changes},
        **{("order_change", row.stop_id): row.cost for row in reorder_changes},
        **{("role_change", row.stop_id): row.cost for row in role_changes},
        **{("lodging_change", f"lodging:{row.day}"): row.cost for row in lodging_changes},
        **{("road_change", f"route:{row.day}"): row.cost for row in road_changes},
    }
    if derived_costs != actual_costs:
        raise ValueError("attribute ownership cost evidence does not match diff")


def _schema_version(
    *,
    mixed_ownership: bool,
    combined_attributes: bool,
    has_attribute_evidence: bool,
    has_role_changes: bool,
    has_time_window_changes: bool,
    has_duration_changes: bool,
) -> str:
    """The oldest plan-diff schema that can carry the changes present."""
    return (
        "plan-diff-v7"
        if mixed_ownership
        else "plan-diff-v6"
        if combined_attributes
        else "plan-diff-v5"
        if has_attribute_evidence
        else "plan-diff-v4"
        if has_role_changes
        else "plan-diff-v3"
        if has_time_window_changes
        else "plan-diff-v2"
        if has_duration_changes
        else "plan-diff-v1"
    )
