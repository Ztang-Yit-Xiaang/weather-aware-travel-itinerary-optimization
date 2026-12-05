"""Operation sets, day anchors and result types of the frozen draft compiler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .draft_compiler_support import (  # noqa: F401  (re-exported: callers import these from here)
    _candidate_parameter,
    _endpoint_roles,
    _finite_unit_interval,
    _operation_record,
    _plan_artifact,
    _plan_stop_ids,
    _record,
    _route_matrix,
    _stop_id,
    _unevaluated_outcome,
    _valid_day,
    _verify_certificate_id,
    _verify_diff,
)
from .interaction_contracts import (
    DraftOperationTypeV2,
)

CANONICAL_OPERATIONS = frozenset(
    {
        "replan_trip",
        "keep_stop",
        "lock_stop",
        "mark_flexible",
        "move_day",
        "route_feedback",
        "replace_nearby",
        "add_candidate",
        "remove_stop",
        DraftOperationTypeV2.SET_STOP_DAY.value,
        DraftOperationTypeV2.SET_STOP_ORDER.value,
        DraftOperationTypeV2.SET_STOP_ROLE.value,
        DraftOperationTypeV2.SET_STOP_DURATION.value,
        DraftOperationTypeV2.SET_STOP_TIME_WINDOW.value,
    }
)


LEGACY_CAPABILITY_OPERATIONS = CANONICAL_OPERATIONS - {
    "replan_trip",
    DraftOperationTypeV2.SET_STOP_DAY.value,
    DraftOperationTypeV2.SET_STOP_ORDER.value,
    DraftOperationTypeV2.SET_STOP_ROLE.value,
    DraftOperationTypeV2.SET_STOP_DURATION.value,
    DraftOperationTypeV2.SET_STOP_TIME_WINDOW.value,
}


_PREFERENCES = frozenset({"reduce_contextual_risk", "reduce_driving", "preserve_experience"})


_DAY_ANCHORS = {
    1: ("los_angeles_international_airport", "the_line_la"),
    2: ("the_line_la", "the_line_la"),
    3: ("the_line_la", "the_line_la"),
    4: ("the_line_la", "hotel_milo_santa_barbara"),
    5: ("hotel_milo_santa_barbara", "hotel_milo_santa_barbara"),
    6: ("hotel_milo_santa_barbara", "hotel_milo_santa_barbara"),
    7: ("hotel_milo_santa_barbara", "san_francisco_international_airport"),
}


@dataclass(frozen=True)
class ExecutableCandidate:
    candidate_id: str
    label: str
    replaced_stop_id: str
    child_plan_id: str
    source_request_id: str
    record: dict[str, Any]
    bundle: Any


@dataclass(frozen=True)
class CompiledDraftPreview:
    """In-memory pipeline result; W5 remains the only acceptance authority."""

    state: str
    reason: str | None
    source_request_id: str
    operations: tuple[dict[str, Any], ...]
    source_bundle: Any
    child_plan: dict[str, Any] | None = None
    diff: dict[str, Any] | None = None
    certificate: dict[str, Any] | None = None
    planner_run: dict[str, Any] | None = None
    parent_route_legs: tuple[dict[str, Any], ...] = ()
    route_legs: tuple[dict[str, Any], ...] = ()
    schedule_impact: dict[str, Any] | None = None
    execution_mode: str = "deterministic_repair_pipeline"
    runtime_execution: dict[str, Any] | None = None
    blocking_findings: tuple[dict[str, Any], ...] = ()
    route_evidence: dict[str, Any] | None = None
