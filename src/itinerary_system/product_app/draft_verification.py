"""Pipeline execution and artifact verification steps of the frozen draft compiler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import load_trip_config
from ..pipeline_runner import (
    PipelineRunContext,
    RefreshPolicy,
    run_deterministic_context_aware_heuristic_executor,
)
from ..repair.day_route_solver import DayRouteSolverConfig
from ..repair_planner import RepairRequest
from ..research_artifacts import stable_content_hash
from ..routing import RouteMatrix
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
from .draft_types import (  # noqa: F401  (re-exported: callers import these from here)
    _DAY_ANCHORS,
    _PREFERENCES,
    CANONICAL_OPERATIONS,
    LEGACY_CAPABILITY_OPERATIONS,
    CompiledDraftPreview,
    ExecutableCandidate,
)
from .interaction_contracts import (
    DraftOperationTypeV2,
)
from .workspace import WorkspaceError


class DraftVerificationMixin:
    def _execute(self, request: RepairRequest) -> Any:
        try:
            route_matrix, day_config, trip_config = self._runtime_inputs()
            context = PipelineRunContext(
                run_id=request.request_id,
                mode="repair",
                config=trip_config,
                catalog_snapshot_id=self._parent_artifact.catalog_snapshot_id,
                context_snapshot_id=self._parent_artifact.context_snapshot_id,
                output_dir=Path("<in-memory-w3-preview>"),
                refresh_policy=RefreshPolicy.NEVER,
                parent_plan_id=self.parent_plan_id,
                repair_request_id=request.request_id,
            )
            return run_deterministic_context_aware_heuristic_executor(
                context,
                parent_plan=self._parent_artifact,
                repair_request=request,
                route_matrix=route_matrix,
                day_route_config=day_config,
                publication_mode=True,
            )
        except TimeoutError as exc:
            raise WorkspaceError("draft_pipeline_execution_timed_out", 409) from exc
        except Exception as exc:
            raise WorkspaceError("draft_pipeline_execution_failed", 409) from exc

    def _runtime_inputs(self) -> tuple[RouteMatrix, DayRouteSolverConfig, Any]:
        with self._runtime_cache_lock:
            if self._runtime_cache is None:
                route_matrix = _route_matrix(self._base_bundle.route_matrix or {})
                run_manifest = self._base_bundle.run_manifest or {}
                scenario_days = (run_manifest.get("scenario") or {}).get("days") or ()
                declared_anchors = {
                    int(row["day"]): (
                        str(row["start_anchor_id"]),
                        str(row["end_anchor_id"]),
                    )
                    for row in scenario_days
                    if isinstance(row, dict)
                    and isinstance(row.get("day"), int)
                    and not isinstance(row.get("day"), bool)
                    and isinstance(row.get("start_anchor_id"), str)
                    and row.get("start_anchor_id")
                    and isinstance(row.get("end_anchor_id"), str)
                    and row.get("end_anchor_id")
                }
                anchors = (
                    declared_anchors
                    if set(declared_anchors) == {row["day"] for row in self.parent_plan["ordered_days"]}
                    else _DAY_ANCHORS
                )
                anchors = dict(anchors)
                for role, target in _endpoint_roles(self.parent_plan).items():
                    day = min(anchors) if role == "origin" else max(anchors)
                    starts, ends = anchors[day]
                    anchors[day] = (target, ends) if role == "origin" else (starts, target)
                day_config = DayRouteSolverConfig(
                    max_day_minutes=720.0,
                    default_visit_minutes=45.0,
                    strict_route_matrix=True,
                    start_anchor_by_day={day: pair[0] for day, pair in anchors.items()},
                    end_anchor_by_day={day: pair[1] for day, pair in anchors.items()},
                )
                trip_config = load_trip_config(self.repository_root / "configs" / "default_trip_config.yaml")
                self._runtime_cache = (route_matrix, day_config, trip_config)
            return self._runtime_cache

    def _verify_pipeline_artifacts(
        self,
        child: dict[str, Any],
        diff: dict[str, Any],
        certificate: dict[str, Any],
    ) -> None:
        child_payload = dict(child)
        child_hash = str(child_payload.pop("content_hash", ""))
        certificate_payload = dict(certificate)
        certificate_hash = str(certificate_payload.pop("content_hash", ""))
        if (
            stable_content_hash(child_payload) != child_hash
            or child.get("parent_plan_id") != self.parent_plan_id
            or diff.get("parent_plan_id") != self.parent_plan_id
            or diff.get("child_plan_id") != child.get("plan_id")
            or certificate.get("plan_id") != child.get("plan_id")
            or certificate.get("plan_content_hash") != child_hash
            or stable_content_hash(certificate_payload) != certificate_hash
        ):
            raise WorkspaceError("draft_pipeline_lineage_mismatch", 409)
        _verify_diff(
            diff,
            parent=self._parent_artifact,
            child=_plan_artifact(child),
            certificate=certificate,
            default_visit_minutes=self._runtime_inputs()[1].default_visit_minutes,
        )
        _verify_certificate_id(certificate)
        route_validation = certificate.get("route_validation") or {}
        matrix = self._base_bundle.route_matrix or {}
        if (
            route_validation.get("publication_ready") is not True
            or route_validation.get("fallback_leg_count") != 0
            or route_validation.get("missing_leg_count") != 0
            or route_validation.get("road_validated_leg_count") != route_validation.get("required_leg_count")
            or route_validation.get("matrix_id") != matrix.get("matrix_id")
            or route_validation.get("context_snapshot_id") != matrix.get("context_snapshot_id")
            or route_validation.get("source_bundle_id") != matrix.get("source_bundle_id")
            or route_validation.get("source_content_sha256") != matrix.get("source_content_sha256")
        ):
            raise WorkspaceError("draft_candidate_route_evidence_missing", 409)

    @staticmethod
    def _cross_check_frozen_candidate(
        candidate: ExecutableCandidate,
        child: dict[str, Any],
        diff: dict[str, Any],
        certificate: dict[str, Any],
    ) -> None:
        fields = (
            "certificate_id",
            "plan_id",
            "plan_content_hash",
            "source_run_id",
            "evaluation_status",
            "comparison_eligibility",
            "failures",
            "warnings",
            "route_validation",
        )
        if (
            child != candidate.bundle.child_plan
            or diff != candidate.bundle.diff
            or any(certificate.get(field) != candidate.bundle.certificate.get(field) for field in fields)
        ):
            raise WorkspaceError("draft_pipeline_artifact_mismatch", 409)

    def _semantic_failures(
        self,
        operations: tuple[dict[str, Any], ...],
        child: dict[str, Any],
    ) -> tuple[str, ...]:
        day_by_stop = {
            str(stop_id): int(day)
            for day, stop_ids in (
                (row.get("day"), row.get("stop_ids") or ()) for row in child.get("ordered_days") or ()
            )
            for stop_id in stop_ids
        }
        failures: list[str] = []
        for row in operations:
            kind = row["type"]
            target = row["target"]
            if kind in {"keep_stop", "lock_stop"} and target not in day_by_stop:
                failures.append("required_stop_not_preserved")
            elif kind in {"move_day", DraftOperationTypeV2.SET_STOP_DAY.value} and (
                day_by_stop.get(target) != row["parameters"]["day"]
            ):
                failures.append("requested_day_move_not_satisfied")
            elif kind == "replace_nearby":
                candidate_id = _candidate_parameter(row["parameters"])
                if target in day_by_stop or candidate_id not in day_by_stop:
                    failures.append("requested_replacement_not_satisfied")
            elif kind == "remove_stop" and target in day_by_stop:
                failures.append("requested_stop_removal_not_satisfied")
            elif kind == "add_candidate":
                if day_by_stop.get(target) != row["parameters"]["day"]:
                    failures.append("requested_candidate_addition_not_satisfied")
        if self._coherent_product:
            expected = self._expected_day_stops(operations)
            actual = {row["day"]: list(row["stop_ids"]) for row in child["ordered_days"]}
            # A stop moved to another day may land anywhere in it (the solver chooses), unless the
            # draft also gives it an explicit position; compare the other stops' order exactly.
            ordered = {row["target"] for row in operations if row["type"] == "set_stop_order"}
            arrivals: dict[int, set[str]] = {}
            for row in operations:
                if row["type"] in {"move_day", "set_stop_day"} and row["target"] not in ordered:
                    arrivals.setdefault(int(row["parameters"]["day"]), set()).add(row["target"])

            def without_arrivals(days: dict[int, list[str]]) -> dict[int, list[str]]:
                trimmed = {day: [s for s in stops if s not in arrivals.get(day, set())] for day, stops in days.items()}
                return {day: stops for day, stops in trimmed.items() if stops or day in arrivals}

            stops_without_arrivals = without_arrivals(actual)
            if stops_without_arrivals != without_arrivals(expected) or any(
                not stops <= set(actual.get(day, [])) for day, stops in arrivals.items()
            ):
                failures.append("unrequested_itinerary_change")
            if child.get("lodging_assignments") != self.parent_plan.get("lodging_assignments"):
                failures.append("unrequested_lodging_change")
        return tuple(dict.fromkeys(failures))
